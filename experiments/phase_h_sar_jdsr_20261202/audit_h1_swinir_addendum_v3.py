"""使用独立参考 bootstrap 复核 H1 SwinIR 补充证据，并附访问披露。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math

import numpy as np
from pathlib import Path
from typing import Any, Mapping, Sequence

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


def _metric_value(row: Mapping[str, Any], metric: str) -> float:
    raw = row.get("edge_strength_ratio") if metric == "edge_strength_absolute_ratio_deviation" else row.get(metric)
    if raw is None:
        raise ValueError(f"逐组指标缺少字段：{metric}")
    value = abs(float(raw) - 1.0) if metric == "edge_strength_absolute_ratio_deviation" else float(raw)
    if not math.isfinite(value):
        raise ValueError(f"逐组指标非有限：{metric}")
    return value


def _paired_seed_group_bootstrap_reference(
    rows: Sequence[Mapping[str, Any]],
    *,
    method_a: str,
    method_b: str,
    metric: str,
    looks: int,
    expected_seeds: Sequence[int],
    expected_group_ids: Sequence[int],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    """逐 replicate 构造二维重采样矩阵，不调用 runner 的统计函数。"""
    seed_values = tuple(int(value) for value in expected_seeds)
    group_values = tuple(int(value) for value in expected_group_ids)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("expected_seeds 必须非空且唯一")
    if not group_values or len(set(group_values)) != len(group_values):
        raise ValueError("expected_group_ids 必须非空且唯一")
    if isinstance(resamples, bool) or int(resamples) < 1:
        raise ValueError("resamples 必须为正整数")

    by_method: dict[str, dict[tuple[int, int], float]] = {
        method_a: {},
        method_b: {},
    }
    for row in rows:
        if int(row.get("looks", -1)) != int(looks):
            continue
        method = str(row.get("method", ""))
        if method not in by_method:
            continue
        key = (int(row["seed"]), int(row["group_id"]))
        if key in by_method[method]:
            raise ValueError(f"重复配对键：{method} {key}")
        by_method[method][key] = _metric_value(row, metric)

    expected = {(model_seed, group_id) for model_seed in seed_values for group_id in group_values}
    for method, values in by_method.items():
        if set(values) != expected:
            raise ValueError(
                f"配对键集合不完整：{method}; missing={len(expected-set(values))}, "
                f"extra={len(set(values)-expected)}"
            )

    differences = np.asarray(
        [
            [
                by_method[method_a][(model_seed, group_id)]
                - by_method[method_b][(model_seed, group_id)]
                for group_id in group_values
            ]
            for model_seed in seed_values
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(int(seed))
    sampled_seed_rows = rng.integers(
        0, len(seed_values), size=(int(resamples), len(seed_values))
    )
    sampled_group_columns = rng.integers(
        0, len(group_values), size=(int(resamples), len(group_values))
    )
    draws = np.empty(int(resamples), dtype=np.float64)
    for replicate in range(int(resamples)):
        sampled_grid = differences[
            np.ix_(sampled_seed_rows[replicate], sampled_group_columns[replicate])
        ]
        draws[replicate] = float(sampled_grid.sum(dtype=np.float64) / sampled_grid.size)
    lower, upper = np.percentile(draws, (2.5, 97.5))
    per_seed = []
    for index, model_seed in enumerate(seed_values):
        values = differences[index]
        per_seed.append(
            {
                "seed": model_seed,
                "mean_difference": float(values.mean()),
                "median_difference": float(np.median(values)),
                "positive_fraction": float(np.mean(values > 0.0)),
            }
        )
    seed_means = np.asarray([row["mean_difference"] for row in per_seed], dtype=np.float64)
    return {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "looks": int(looks),
        "seeds": len(seed_values),
        "groups_per_seed": len(group_values),
        "mean_difference": float(differences.sum(dtype=np.float64) / differences.size),
        "seed_mean_std": float(seed_means.std(ddof=1)) if len(seed_values) > 1 else 0.0,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "bootstrap_resamples": int(resamples),
        "bootstrap_seed": int(seed),
        "interval_method": "two_way_percentile_95_percent_seed_and_group_cluster_bootstrap",
        "per_seed": per_seed,
    }


def _deep_numeric_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        return (
            isinstance(actual, Mapping)
            and set(actual) == set(expected)
            and all(_deep_numeric_match(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(_deep_numeric_match(left, right) for left, right in zip(actual, expected))
        )
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-12)
        )
    return actual == expected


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
                record = _paired_seed_group_bootstrap_reference(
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
    stored_comparisons = stored.get("comparisons")
    if not isinstance(stored_comparisons, list) or not _deep_numeric_match(stored_comparisons, comparisons):
        raise ValueError("独立参考 bootstrap 与已存配对统计不一致")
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
    if (
        run_manifest.get("parent_h1_status") != "FAIL"
        or run_manifest.get("formal_addendum_evaluation_group_ids_reused") is not False
        or run_manifest.get("parent_h1_evaluation_reopened") is not True
    ):
        raise ValueError("run manifest 必须区分新组正式评价与已披露的事后旧记录访问")
    amendment_path = run / "postrun_access_amendment_v2.json"
    if (
        not amendment_path.is_file()
        or _sha(amendment_path) != run_manifest.get("post_run_access_amendment_sha256")
    ):
        raise ValueError("缺少有效的 post-run access amendment")
    amendment = _read_json(amendment_path)
    if amendment.get("amendment_id") != "phase_h_h1_swinir_postrun_access_amendment_v2":
        raise ValueError("post-run access amendment v2 ID 不匹配")
    prior = amendment.get("supersedes", {})
    prior_path = run / "postrun_access_amendment_v1.json"
    if prior.get("path") != prior_path.name or not prior_path.is_file() or _sha(prior_path) != prior.get("sha256"):
        raise ValueError("post-run access amendment 链接不匹配")
    search_event = amendment.get("additional_postrun_content_search", {})
    if search_event.get("occurred") is not True or search_event.get("formal_addendum_evaluation_ids_unchanged") is not True:
        raise ValueError("缺少递归搜索访问披露")
    protected = (
        "test_set_accessed",
        "test_set_used",
        "historical_confirmation_payload_accessed",
        "historical_confirmation_payload_used",
        "historical_screen_payload_accessed",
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
        "schema_version": 3,
        "audit_status": "PASS_WITH_ACCESS_DISCLOSURE",
        "artifact_integrity_status": "PASS",
        "access_status": "DISCLOSED_POSTRUN_DEVIATION",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha,
        "parent_h1_gate_preserved": "FAIL",
        "parent_h1_evaluation_reopened": True,
        "formal_addendum_evaluation_uses_new_ids_only": True,
        "postrun_access_amendment": amendment_path.name,
        "recursive_phase_h_search_disclosed": True,
        "legacy_h1_text_scope_exactly_reconstructed": False,
        "postrun_access_amendment_sha256": _sha(amendment_path),
        "source_files_verified": source_count,
        "evaluation_manifest_rows_per_input_and_mask": manifest_rows,
        "checkpoint_count_verified": checkpoint_count,
        "evaluation_rows_verified": row_count,
        "pairwise_bootstrap_rows_recomputed": pairwise_count,
        "pairwise_bootstrap_implementation": "audit-local scalar-loop reference implementation",
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
    }
    output["audit_code_sha256"] = _sha(Path(__file__))
    destination = Path(audit_path) if audit_path else run / "h1_swinir_independent_audit_v3.json"
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="独立审计 H1 SwinIR 描述性补充（含追加访问披露）")
    parser.add_argument("--run", default=str(DEFAULT_RUN))
    parser.add_argument("--audit-output", default=None)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.run, audit_path=arguments.audit_output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
