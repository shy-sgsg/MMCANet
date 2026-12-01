"""独立复核 Phase H H1 逐组结果、bootstrap 与晋级门槛。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
DEFAULT_PROTOCOL = REPO / "protocols/mmcanet_phase_h/phase_h_fresh_seed_replication_v2_cuda.json"
DEFAULT_RUN = PACKAGE / "evidence/h1_fresh_seed_replication_20261202_cuda_v1"
METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale")
SUMMARY_METRICS = (
    "psnr_db", "rmse", "mae", "ssim", "edge_correlation",
    "edge_strength_absolute_ratio_deviation", "flat_region_mae", "background_mae",
    "bright_point_signed_mean_bias", "bright_point_absolute_mean_bias",
    "bright_point_pixel_mae", "prediction_clipped_fraction",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _metric(row: dict[str, str], name: str) -> float:
    if name == "edge_strength_absolute_ratio_deviation":
        value = abs(float(row["edge_strength_ratio"]) - 1.0)
    else:
        value = float(row[name])
    if not np.isfinite(value):
        raise ValueError(f"非有限评价值：{name}")
    return value


def _bootstrap(matrix: np.ndarray, *, seed: int, resamples: int) -> dict[str, float]:
    """从逐组配对矩阵重采样 seed 和场景簇，独立复现预登记估计量。"""
    rng = np.random.default_rng(seed)
    seed_indices = rng.integers(0, matrix.shape[0], size=(resamples, matrix.shape[0]))
    group_indices = rng.integers(0, matrix.shape[1], size=(resamples, matrix.shape[1]))
    draws = matrix[seed_indices[:, :, None], group_indices[:, None, :]].mean(axis=(1, 2))
    lower, upper = np.percentile(draws, (2.5, 97.5))
    return {"mean_difference": float(matrix.mean()), "ci95_lower": float(lower), "ci95_upper": float(upper)}


def _matrix(
    rows: list[dict[str, str]], *, method_a: str, method_b: str, metric: str,
    looks: int, seeds: list[int], groups: list[int],
) -> np.ndarray:
    values: dict[tuple[str, int, int], float] = {}
    for row in rows:
        if int(row["looks"]) != looks or row["method"] not in (method_a, method_b):
            continue
        key = (row["method"], int(row["seed"]), int(row["group_id"]))
        if key in values:
            raise ValueError(f"重复配对值：{key}")
        values[key] = _metric(row, metric)
    expected = {
        (method, seed, group)
        for method in (method_a, method_b)
        for seed in seeds
        for group in groups
    }
    if values.keys() != expected:
        raise ValueError(f"配对集合不完整：missing={len(expected - values.keys())}, extra={len(values.keys() - expected)}")
    return np.asarray(
        [[values[(method_a, seed, group)] - values[(method_b, seed, group)] for group in groups] for seed in seeds],
        dtype=np.float64,
    )


def validate_manifest_keys(path: Path, expected_keys: set[tuple[int, int]]) -> set[tuple[int, int]]:
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"空 manifest：{path}")
    observed: set[tuple[int, int]] = set()
    for row in rows:
        key = (int(row["group_id"]), int(row["looks"]))
        if key in observed:
            raise ValueError(f"manifest 中有重复 group/look key：{path} {key}")
        observed.add(key)
    if observed != expected_keys:
        raise ValueError(
            f"manifest key 集合不完整或含额外项：{path}; "
            f"missing={len(expected_keys - observed)}, extra={len(observed - expected_keys)}"
        )
    return observed


def verify_artifact_hashes(run_dir: Path, run_manifest: dict[str, Any], lock: dict[str, Any]) -> dict[str, str]:
    artifacts = {
        "evaluation_input_manifest_sha256": "manifests/evaluation_input_manifest.csv",
        "evaluation_mask_manifest_sha256": "manifests/evaluation_mask_manifest.csv",
        "evaluation_metrics_sha256": "evaluation_per_group_metrics.csv",
        "checkpoint_freeze_manifest_sha256": "all_checkpoints_frozen.json",
    }
    observed: dict[str, str] = {}
    for field, relative in artifacts.items():
        expected = run_manifest.get(field)
        actual = _sha256(run_dir / relative)
        if not isinstance(expected, str) or actual != expected:
            raise ValueError(f"run manifest {field} 与文件 SHA-256 不匹配")
        observed[field] = actual
    if lock.get("checkpoint_freeze_sha256") != observed["checkpoint_freeze_manifest_sha256"]:
        raise ValueError("evaluation lock 的 checkpoint-freeze SHA-256 不匹配")
    return observed


def verify_source_hashes(
    run_dir: Path,
    source_manifest: dict[str, Any],
    run_manifest: dict[str, Any],
    *,
    repo: Path = REPO,
    protocol_hash: str,
) -> dict[str, str]:
    recorded = source_manifest.get("code_source_sha256")
    if not isinstance(recorded, dict) or recorded != run_manifest.get("code_source_sha256"):
        raise ValueError("run manifest 与 source_hashes.json 的源码 SHA 清单不一致")
    if source_manifest.get("protocol_sha256") != protocol_hash:
        raise ValueError("source_hashes.json 的协议 SHA-256 不匹配")
    if source_manifest.get("metric_contract_sha256") != run_manifest.get("metric_contract_sha256"):
        raise ValueError("source_hashes.json 的 metric contract SHA-256 不匹配")
    aliases = {
        "phase_g_generator_degradation_sha256": "experiments/phase_g_sar_jdsr_20261201/task_a_data.py",
        "phase_h_data_sha256": "experiments/phase_h_sar_jdsr_20261202/phase_h_data.py",
    }
    verified: dict[str, str] = {}
    for name, expected in recorded.items():
        relative = aliases.get(name, name)
        if name in aliases and recorded.get(relative) != expected:
            raise ValueError(f"源码别名 {name} 与 {relative} 的 SHA-256 不一致")
        snapshot_path = run_dir / "source_snapshot" / relative
        source_path = snapshot_path if snapshot_path.is_file() else repo / relative
        if not source_path.is_file() or _sha256(source_path) != expected:
            raise ValueError(f"H1 运行源码 hash 不匹配：{relative}")
        verified[name] = expected
    snapshot_manifest_path = run_dir / "source_snapshot_manifest.json"
    if snapshot_manifest_path.exists():
        snapshot_manifest = _read_json(snapshot_manifest_path)
        snapshot_records = snapshot_manifest.get("files", [])
        for item in snapshot_records:
            relative = item.get("path")
            if relative not in recorded or recorded[relative] != item.get("sha256"):
                raise ValueError(f"H1 源码快照 manifest 与运行 hash 不一致：{relative}")
            if _sha256(run_dir / "source_snapshot" / relative) != item["sha256"]:
                raise ValueError(f"H1 源码快照 hash 不匹配：{relative}")
    return verified


def audit(run_dir: Path, protocol_path: Path) -> dict[str, Any]:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    run_manifest = _read_json(run_dir / "run_manifest.json")
    lock = _read_json(run_dir / "evaluation_open_lock.json")
    freeze = _read_json(run_dir / "all_checkpoints_frozen.json")
    decision = _read_json(run_dir / "h1_machine_decision.json")
    summary = _read_json(run_dir / "statistical_summary.json")
    protocol_hash = verify_frozen_protocol(protocol.get("protocol_id", ""), protocol_bytes)
    seeds = [int(seed) for seed in protocol["training"]["seeds"]]
    group_range = protocol["groups"]["evaluation"]["group_ids_half_open"]
    groups = list(range(int(group_range[0]), int(group_range[1])))
    looks_levels = [int(look) for look in protocol["groups"]["evaluation"]["looks"]]
    expected_rows = len(METHODS) * len(seeds) * len(groups) * len(looks_levels)

    if run_manifest["protocol_sha256"] != protocol_hash or lock["protocol_sha256"] != protocol_hash:
        raise ValueError("protocol SHA-256 与 run/开门记录不一致")
    source_manifest = _read_json(run_dir / "source_hashes.json")
    verified_artifacts = verify_artifact_hashes(run_dir, run_manifest, lock)
    verified_sources = verify_source_hashes(
        run_dir, source_manifest, run_manifest, protocol_hash=protocol_hash
    )
    if not lock["all_checkpoints_frozen"] or lock["open_count"] != 1 or not lock["must_not_be_repeated_or_used_for_tuning"]:
        raise ValueError("evaluation 开门记录不满足一次性冻结条件")
    if sorted(int(value) for value in lock["evaluation_group_ids"]) != groups or sorted(int(value) for value in lock["looks"]) != sorted(looks_levels):
        raise ValueError("evaluation 开门记录与协议组不一致")
    if any(lock[field] for field in ("historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "test_set_accessed", "test_set_used")):
        raise ValueError("发现访问历史 confirmation 或 test 的记录")
    if not freeze["all_checkpoints_frozen"] or freeze["checkpoint_count"] != len(METHODS) * len(seeds):
        raise ValueError("冻结 checkpoint 数量错误")
    checkpoint_audit = []
    for item in freeze["checkpoints"]:
        path = run_dir / item["path"]
        observed = _sha256(path)
        if observed != item["sha256"]:
            raise ValueError(f"checkpoint SHA-256 不一致：{item['path']}")
        checkpoint_audit.append({"method": item["method"], "seed": item["seed"], "sha256": observed})

    input_manifest = run_dir / "manifests/evaluation_input_manifest.csv"
    mask_manifest = run_dir / "manifests/evaluation_mask_manifest.csv"
    expected_manifest_keys = {(group, look) for group in groups for look in looks_levels}
    validate_manifest_keys(input_manifest, expected_manifest_keys)
    validate_manifest_keys(mask_manifest, expected_manifest_keys)

    rows = _read_csv(run_dir / "evaluation_per_group_metrics.csv")
    observed: set[tuple[str, int, int, int]] = set()
    scene_by_group: dict[int, str] = {}
    for row in rows:
        key = (row["method"], int(row["seed"]), int(row["group_id"]), int(row["looks"]))
        if key in observed:
            raise ValueError(f"重复逐组结果：{key}")
        observed.add(key)
        if row["method"] not in METHODS or int(row["seed"]) not in seeds or int(row["group_id"]) not in groups or int(row["looks"]) not in looks_levels:
            raise ValueError(f"出现协议外结果行：{key}")
        group_id = int(row["group_id"])
        prior_scene = scene_by_group.setdefault(group_id, row["scene_type"])
        if prior_scene != row["scene_type"]:
            raise ValueError(f"scene_type 不配对：group={group_id}")
        for name in SUMMARY_METRICS:
            _metric(row, name)
    if len(rows) != expected_rows or len(observed) != expected_rows:
        raise ValueError(f"逐组结果行数错误：expected={expected_rows}, actual={len(rows)}")

    resamples = int(protocol["statistics"]["resamples"])
    bootstrap_seed = int(protocol["statistics"]["seed"])
    comparisons: dict[str, Any] = {}
    for looks in looks_levels:
        comparisons[str(looks)] = {}
        for baseline in ("EDSR_joint", "M2_single_path"):
            metrics = ("psnr_db",) if baseline == "M2_single_path" else ("psnr_db", *protocol["gate"]["guardrails"].keys())
            comparisons[str(looks)][baseline] = {}
            for metric in metrics:
                matrix = _matrix(
                    rows, method_a="M3_multiscale", method_b=baseline, metric=metric,
                    looks=looks, seeds=seeds, groups=groups,
                )
                estimate = _bootstrap(matrix, seed=bootstrap_seed, resamples=resamples)
                comparisons[str(looks)][baseline][metric] = estimate
                if baseline == "EDSR_joint" and looks == int(protocol["gate"]["primary_looks"]):
                    summary_key = f"M3_minus_EDSR_{metric}" if metric == "psnr_db" else metric
                    official = summary["gate_metrics"].get(summary_key)
                    if official is None:
                        raise ValueError(f"汇总缺少指标：{summary_key}")
                    for field in ("mean_difference", "ci95_lower", "ci95_upper"):
                        if not np.isclose(estimate[field], float(official[field]), rtol=0.0, atol=1e-12):
                            raise ValueError(f"独立 bootstrap 与汇总不一致：{summary_key}.{field}")

    primary = comparisons[str(protocol["gate"]["primary_looks"]) ]
    psnr_ed = primary["EDSR_joint"]["psnr_db"]
    psnr_m2 = primary["M2_single_path"]["psnr_db"]
    l4_checks: dict[str, bool] = {
        "M3_minus_EDSR_psnr_mean": psnr_ed["mean_difference"] >= float(protocol["gate"]["M3_minus_EDSR_psnr_db"]["mean_min"]),
        "M3_minus_EDSR_psnr_ci95_lower": psnr_ed["ci95_lower"] > float(protocol["gate"]["M3_minus_EDSR_psnr_db"]["ci95_lower_gt"]),
        "M3_minus_M2_psnr_ci95_lower": psnr_m2["ci95_lower"] > float(protocol["gate"]["M3_minus_M2_psnr_db"]["ci95_lower_gt"]),
    }
    for metric, rule in protocol["gate"]["guardrails"].items():
        observed_ci = primary["EDSR_joint"][metric]
        endpoint = observed_ci[rule["endpoint"]]
        limit = float(rule.get("min", rule.get("max")))
        l4_checks[metric] = endpoint >= limit if "min" in rule else endpoint <= limit
    l1_checks: dict[str, bool] = {}
    pressure_look = int(protocol["gate"]["pressure_looks"][0])
    for metric, rule in protocol["gate"]["guardrails"].items():
        observed_ci = comparisons[str(pressure_look)]["EDSR_joint"][metric]
        endpoint = observed_ci[rule["endpoint"]]
        limit = float(rule.get("min", rule.get("max")))
        l1_checks[metric] = endpoint >= limit if "min" in rule else endpoint <= limit
    computed_l4 = "PASS" if all(l4_checks.values()) else "FAIL"
    computed_l1 = "PASS" if all(l1_checks.values()) else "FAIL"
    if decision["l4_primary_gate"]["status"] != computed_l4 or decision["l1_pressure_guardrails"]["status"] != computed_l1:
        raise ValueError("独立 gate 判定与机器决策不一致")

    return {
        "schema_version": 1,
        "audit_status": "PASS",
        "audit_script_sha256": _sha256(Path(__file__)),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_hash,
        "evaluation_integrity": {
            "expected_rows": expected_rows,
            "observed_rows": len(rows),
            "seeds": seeds,
            "groups": len(groups),
            "looks": looks_levels,
            "unique_keys": len(observed),
            "input_manifest_sha256": _sha256(input_manifest),
            "mask_manifest_sha256": _sha256(mask_manifest),
            "all_recorded_artifact_hashes_match": True,
            "verified_source_hash_count": len(verified_sources),
            "evaluation_open_count": lock["open_count"],
            "historical_confirmation_payload_accessed": False,
            "test_set_accessed": False,
        },
        "run_artifact_integrity": verified_artifacts,
        "checkpoint_integrity": {"count": len(checkpoint_audit), "all_hashes_match": True, "checkpoints": checkpoint_audit},
        "bootstrap": {"resamples": resamples, "seed": bootstrap_seed, "method": protocol["statistics"]["method"]},
        "comparisons": comparisons,
        "independent_gate_decision": {
            "L4": {"status": computed_l4, "checks": l4_checks},
            "L1": {"status": computed_l1, "checks": l1_checks},
            "matches_machine_decision": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir.resolve(), args.protocol.resolve())
    output = args.output.resolve() if args.output else args.run_dir.resolve() / "h1_independent_audit.json"
    if output.exists():
        raise FileExistsError(f"拒绝覆盖既有审计记录：{output}")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"audit_status": result["audit_status"], "output": str(output), "L4": result["independent_gate_decision"]["L4"], "L1": result["independent_gate_decision"]["L1"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
