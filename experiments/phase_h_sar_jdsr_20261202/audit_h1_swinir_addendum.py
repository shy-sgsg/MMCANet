"""独立审计 H1 SwinIR 描述性补充的协议、checkpoint、样本集合与配对统计。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.phase_g_sar_jdsr_20261201.statistics import paired_seed_group_bootstrap
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol
from experiments.phase_h_sar_jdsr_20261202.phase_h_data import (
    GENERATOR_VERSION,
    _array_sha256,
    _mask_sha256,
    make_phase_h_sample,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import high_intensity_pixel_roi
from experiments.phase_h_sar_jdsr_20261202.phase_h_statistics import SUMMARY_METRICS


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = (
    REPO_ROOT
    / "experiments/phase_h_sar_jdsr_20261202/evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1"
)
PROTOCOL_PATH = REPO_ROOT / "protocols/mmcanet_phase_h/phase_h_swinir_descriptive_addendum_v1_cuda.json"
METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale", "SwinIR_joint")
CORE_METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _typed_metric_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    typed: list[dict[str, Any]] = []
    string_fields = {"method", "scene_type", "generator_version"}
    integer_fields = {"seed", "group_id", "looks", "high_intensity_roi_pixels"}
    for row in rows:
        item: dict[str, Any] = {}
        for key, value in row.items():
            if key in string_fields:
                item[key] = str(value)
            elif key in integer_fields:
                item[key] = int(value)
            elif value is None or value == "":
                item[key] = None
            else:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError(f"逐组指标含非有限值：{key}")
                item[key] = number
        typed.append(item)
    return typed


def validate_evaluation_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    methods: Sequence[str],
    seeds: Sequence[int],
    group_ids: Sequence[int],
    looks: Sequence[int],
) -> int:
    """要求方法×seed×group×look 键集合完全、唯一且不含协议外行。"""
    expected = {
        (str(method), int(seed), int(group_id), int(look))
        for method in methods
        for seed in seeds
        for group_id in group_ids
        for look in looks
    }
    observed: set[tuple[str, int, int, int]] = set()
    for row in rows:
        try:
            key = (str(row["method"]), int(row["seed"]), int(row["group_id"]), int(row["looks"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("逐组指标缺少合法 method/seed/group_id/looks") from exc
        if key not in expected:
            raise ValueError(f"逐组指标含协议外条目：{key}")
        if key in observed:
            raise ValueError(f"逐组指标存在重复条目：{key}")
        observed.add(key)
    if observed != expected:
        raise ValueError(
            f"逐组指标集合不完整：missing={len(expected - observed)} extra={len(observed - expected)}"
        )
    return len(observed)


def _expected_manifest_records(sample: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    point_parameters_json = json.dumps(
        sample["point_parameters"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    common = {
        "group_id": int(sample["group_id"]),
        "role": str(sample["role"]),
        "scene_type": str(sample["scene_type"]),
        "looks": int(sample["looks"]),
    }
    input_record = {
        **common,
        "generator_version": GENERATOR_VERSION,
        "scene_seed": int(sample["scene_seed"]),
        "noise_seed": int(sample["noise_seed"]),
        "x_reference_sha256": _array_sha256(sample["reference"]),
        "z_clean_lr_sha256": _array_sha256(sample["clean_lr"]),
        "n_gamma_sha256": _array_sha256(sample["speckle"]),
        "y_noisy_lr_sha256": _array_sha256(sample["observation"]),
        "generator_point_mask_sha256": _mask_sha256(sample["generator_point_mask"]),
        "point_parameters_json": point_parameters_json,
    }
    mask_record = {
        **common,
        "high_intensity_pixel_roi_sha256": _mask_sha256(
            high_intensity_pixel_roi(sample["reference"])
        ),
        "generator_point_mask_sha256": _mask_sha256(sample["generator_point_mask"]),
        "point_parameters_json": point_parameters_json,
    }
    return input_record, mask_record


def _verify_manifest_row(
    row: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    label: str,
) -> None:
    for key, value in expected.items():
        if str(row.get(key, "")) != str(value):
            raise ValueError(f"{label} manifest 与冻结生成器不匹配：{key}")


def _verify_sources(run: Path, run_manifest: Mapping[str, Any]) -> int:
    source_hashes = run_manifest.get("code_source_sha256")
    if not isinstance(source_hashes, dict) or not source_hashes:
        raise ValueError("run manifest 缺少源码 SHA-256")
    for relative, expected in source_hashes.items():
        path = (REPO_ROOT / relative).resolve()
        try:
            path.relative_to(REPO_ROOT)
        except ValueError as exc:
            raise ValueError(f"源码路径逃逸项目：{relative}") from exc
        if not path.is_file() or _sha(path) != expected:
            raise ValueError(f"源码 SHA-256 与运行清单不匹配：{relative}")
    source_manifest = _read_json(run / "source_hashes.json")
    if source_manifest.get("code_source_sha256") != source_hashes:
        raise ValueError("source_hashes.json 与 run manifest 不一致")
    return len(source_hashes)


def _verify_manifests(run: Path, protocol: Mapping[str, Any], run_manifest: Mapping[str, Any]) -> int:
    groups = protocol["groups"]
    group_ids = list(range(*groups["evaluation"]["group_ids_half_open"]))
    looks = [int(value) for value in groups["evaluation"]["looks"]]
    manifest_path = run / "manifests/evaluation_input_manifest.csv"
    mask_path = run / "manifests/evaluation_mask_manifest.csv"
    if _sha(manifest_path) != run_manifest["evaluation_input_manifest_sha256"]:
        raise ValueError("evaluation input manifest SHA-256 不匹配")
    if _sha(mask_path) != run_manifest["evaluation_mask_manifest_sha256"]:
        raise ValueError("evaluation mask manifest SHA-256 不匹配")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        input_rows = list(csv.DictReader(stream))
    with mask_path.open("r", encoding="utf-8-sig", newline="") as stream:
        mask_rows = list(csv.DictReader(stream))
    expected = {(group_id, look) for group_id in group_ids for look in looks}
    indexed_rows: dict[str, dict[tuple[int, int], Mapping[str, Any]]] = {}
    for label, rows in (("input", input_rows), ("mask", mask_rows)):
        observed: set[tuple[int, int]] = set()
        indexed: dict[tuple[int, int], Mapping[str, Any]] = {}
        for row in rows:
            key = (int(row["group_id"]), int(row["looks"]))
            if key not in expected or key in observed:
                raise ValueError(f"{label} manifest 键集合含协议外或重复条目：{key}")
            observed.add(key)
            indexed[key] = row
        if observed != expected:
            raise ValueError(f"{label} manifest 覆盖不完整：missing={len(expected-observed)}")
        indexed_rows[label] = indexed
    for group_id, looks_value in sorted(expected):
        sample = make_phase_h_sample(group_id, looks=looks_value)
        expected_input, expected_mask = _expected_manifest_records(sample)
        _verify_manifest_row(indexed_rows["input"][(group_id, looks_value)], expected_input, label="input")
        _verify_manifest_row(indexed_rows["mask"][(group_id, looks_value)], expected_mask, label="mask")
    if set(group_ids) & set(range(*groups["parent_h1_evaluation_group_ids_half_open"])):
        raise ValueError("addendum 重用了父 H1 已打开的 evaluation groups")
    return len(expected)


def _verify_checkpoints(run: Path, protocol: Mapping[str, Any], run_manifest: Mapping[str, Any]) -> int:
    freeze_path = run / "all_checkpoints_frozen.json"
    if _sha(freeze_path) != run_manifest["checkpoint_freeze_manifest_sha256"]:
        raise ValueError("addendum checkpoint freeze manifest SHA-256 不匹配")
    freeze = _read_json(freeze_path)
    if (
        freeze.get("protocol_sha256") != run_manifest["protocol_sha256"]
        or freeze.get("all_checkpoints_frozen") is not True
        or freeze.get("checkpoint_count") != 12
    ):
        raise ValueError("addendum checkpoint freeze 状态非法")
    expected = {(method, seed) for method in METHODS for seed in protocol["training"]["seeds"]}
    observed: set[tuple[str, int]] = set()
    for record in freeze.get("checkpoints", []):
        key = (str(record["method"]), int(record["seed"]))
        if key not in expected or key in observed:
            raise ValueError(f"checkpoint freeze 键非法或重复：{key}")
        path = (REPO_ROOT / record["path"]).resolve()
        try:
            path.relative_to(REPO_ROOT)
        except ValueError as exc:
            raise ValueError("冻结 checkpoint 路径逃逸项目") from exc
        if not path.is_file() or _sha(path) != record["sha256"]:
            raise ValueError(f"冻结 checkpoint 缺失或 SHA-256 不匹配：{record['path']}")
        observed.add(key)
    if observed != expected:
        raise ValueError(f"checkpoint freeze 覆盖不完整：missing={len(expected-observed)}")
    parent = protocol["parent_h1_checkpoints"]
    parent_freeze_path = REPO_ROOT / parent["freeze_manifest_path"]
    if _sha(parent_freeze_path) != parent["freeze_manifest_sha256"]:
        raise ValueError("父 H1 checkpoint freeze manifest 已变化")
    lock = _read_json(run / "evaluation_open_lock.json")
    if (
        lock.get("open_count") != 1
        or lock.get("checkpoint_freeze_manifest_sha256") != _sha(freeze_path)
        or lock.get("parent_h1_evaluation_reopened") is not False
        or lock.get("test_set_accessed") is not False
    ):
        raise ValueError("addendum evaluation lock 异常")
    return len(observed)


def _verify_pairwise(run: Path, protocol: Mapping[str, Any], evaluation_rows: Sequence[Mapping[str, Any]]) -> int:
    path = run / "pairwise_descriptive_summary.json"
    stored = _read_json(path)
    if stored.get("gate") is not None or stored.get("descriptive_only") is not True:
        raise ValueError("SwinIR addendum pairwise 结果必须明确标为描述性且无 gate")
    comparisons = []
    for looks in protocol["comparisons"]["looks"]:
        for baseline in CORE_METHODS:
            for metric in protocol["comparisons"]["metrics"]:
                record = paired_seed_group_bootstrap(
                    evaluation_rows,
                    method_a="SwinIR_joint",
                    method_b=baseline,
                    metric=str(metric),
                    looks=int(looks),
                    expected_seeds=protocol["training"]["seeds"],
                    expected_group_ids=range(*protocol["groups"]["evaluation"]["group_ids_half_open"]),
                    seed=int(protocol["comparisons"]["statistics"]["seed"]),
                    resamples=int(protocol["comparisons"]["statistics"]["resamples"]),
                )
                record["interpretation"] = "描述性配对比较；不构成 gate 或方法晋级"
                comparisons.append(record)
    if stored.get("comparisons") != comparisons:
        raise ValueError("配对 bootstrap 统计与逐组指标独立复算不一致")
    if len(comparisons) != 72:
        raise ValueError(f"pairwise summary 行数异常：{len(comparisons)}")
    return len(comparisons)


def audit(run_dir: str | Path = DEFAULT_RUN, *, audit_path: str | Path | None = None) -> dict[str, Any]:
    run = Path(run_dir).resolve()
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_sha = verify_frozen_protocol(protocol["protocol_id"], protocol_bytes)
    run_protocol = (run / "protocol.json").read_bytes()
    if run_protocol != protocol_bytes:
        raise ValueError("run 中协议字节与 canonical protocol 不一致")
    run_manifest = _read_json(run / "run_manifest.json")
    if run_manifest.get("protocol_sha256") != protocol_sha:
        raise ValueError("run manifest protocol SHA-256 不匹配")
    if run_manifest.get("parent_h1_status") != "FAIL" or run_manifest.get("parent_h1_evaluation_reopened") is not False:
        raise ValueError("addendum 不得改变父 H1 gate 或重开父评价集")
    protected = (
        "test_set_accessed",
        "test_set_used",
        "historical_confirmation_payload_accessed",
        "historical_confirmation_payload_used",
        "historical_screen_payload_accessed",
        "parent_h1_evaluation_reopened",
    )
    if any(run_manifest.get(flag) is not False for flag in protected):
        raise ValueError("run manifest 受保护 payload flags 异常")
    if run_manifest.get("gate") is not None or run_manifest.get("descriptive_only") is not True:
        raise ValueError("run manifest 必须是无晋级 gate 的描述性研究")

    source_count = _verify_sources(run, run_manifest)
    manifest_rows = _verify_manifests(run, protocol, run_manifest)
    checkpoint_count = _verify_checkpoints(run, protocol, run_manifest)
    if _sha(run / "evaluation_per_group_metrics.csv") != run_manifest["evaluation_metrics_sha256"]:
        raise ValueError("evaluation metrics CSV SHA-256 不匹配")
    with (run / "evaluation_per_group_metrics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        raw_rows = list(csv.DictReader(stream))
    rows = _typed_metric_rows(raw_rows)
    group_ids = list(range(*protocol["groups"]["evaluation"]["group_ids_half_open"]))
    looks = [int(value) for value in protocol["groups"]["evaluation"]["looks"]]
    row_count = validate_evaluation_rows(
        rows,
        methods=METHODS,
        seeds=protocol["training"]["seeds"],
        group_ids=group_ids,
        looks=looks,
    )
    if row_count != 3072 or run_manifest.get("evaluation_rows") != row_count:
        raise ValueError(f"evaluation 逐组结果行数异常：{row_count}")
    pairwise_count = _verify_pairwise(run, protocol, rows)
    output = {
        "schema_version": 1,
        "audit_status": "PASS",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha,
        "parent_h1_gate_preserved": "FAIL",
        "parent_h1_evaluation_reopened": False,
        "source_files_verified": source_count,
        "evaluation_manifest_rows_per_input_and_mask": manifest_rows,
        "checkpoint_count_verified": checkpoint_count,
        "evaluation_rows_verified": row_count,
        "pairwise_bootstrap_rows_recomputed": pairwise_count,
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
    }
    destination = Path(audit_path) if audit_path else run / "h1_swinir_independent_audit_v1.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="独立审计 H1 SwinIR 描述性补充")
    parser.add_argument("--run", default=str(DEFAULT_RUN))
    parser.add_argument("--audit-output", default=None)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.run, audit_path=arguments.audit_output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
