"""完成 Phase K Screen 的可评分汇总与 Route B gate，并显式保留 Route A 未评分状态。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts import run_phase_k as runner
from scripts.phase_k_screen_integrity import expected_group_metadata, verify_capture_chain


EXPERIMENT_ROOT = runner.EXPERIMENT_ROOT
STARTED_PATH = EXPERIMENT_ROOT / "screen_access_started.json"
COMPLETED_PATH = EXPERIMENT_ROOT / "screen_access_completed.json"
FREEZE_PATH = EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"
CSV_PATH = EXPERIMENT_ROOT / "screen_per_group_metrics.csv"
ANALYSIS_PATH = EXPERIMENT_ROOT / "screen_analysis.json"
ANALYSIS_MARKER_PATH = EXPERIMENT_ROOT / "screen_analysis_completed.json"
FAILURE_PATH = EXPERIMENT_ROOT / "diagnostics/phase_k_screen_analysis_primary_edge_nonfinite_failure_20261215.json"


def _sha256(path: Path) -> str:
    return runner._file_hash(path)


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _edge_pair_coverage(
    rows: list[dict[str, Any]],
    *,
    cohort: str,
    baseline_method: str,
    candidate_method: str,
) -> dict[str, Any]:
    metric = "edge_amplitude_mae"
    pair_values: dict[tuple[int, int], dict[str, Any]] = defaultdict(dict)
    for row in rows:
        if row.get("cohort") != cohort or row.get("method_id") not in {baseline_method, candidate_method}:
            continue
        key = (int(row["seed"]), int(row["group_id"]))
        method = str(row["method_id"])
        if method in pair_values[key]:
            raise ValueError(f"edge coverage 配对键重复：{cohort}/{method}/{key}")
        pair_values[key][method] = row.get(metric, "")
    expected_methods = {baseline_method, candidate_method}
    if not pair_values or any(set(values) != expected_methods for values in pair_values.values()):
        raise ValueError(f"edge coverage 缺少配对方法：{cohort}/{baseline_method}/{candidate_method}")

    categories = {"both_finite": 0, "baseline_only_finite": 0, "candidate_only_finite": 0, "both_undefined": 0}
    by_group: dict[int, list[bool]] = defaultdict(list)
    seed_ids: set[int] = set()
    for (seed, group_id), values in pair_values.items():
        seed_ids.add(seed)
        baseline_finite = _is_finite(values[baseline_method])
        candidate_finite = _is_finite(values[candidate_method])
        if baseline_finite and candidate_finite:
            categories["both_finite"] += 1
        elif baseline_finite:
            categories["baseline_only_finite"] += 1
        elif candidate_finite:
            categories["candidate_only_finite"] += 1
        else:
            categories["both_undefined"] += 1
        by_group[group_id].append(baseline_finite and candidate_finite)
    complete_groups = sum(
        len(statuses) == len(seed_ids) and all(statuses)
        for statuses in by_group.values()
    )
    total_groups = len(by_group)
    return {
        "cohort": cohort,
        "baseline_method": baseline_method,
        "candidate_method": candidate_method,
        "metric": metric,
        "paired_seed_group_rows": len(pair_values),
        **categories,
        "complete_groups_across_all_seeds": int(complete_groups),
        "total_groups": total_groups,
        "complete_group_fraction": float(complete_groups / total_groups) if total_groups else 0.0,
        "seed_count": len(seed_ids),
    }


def _descriptive_summary(rows: list[dict[str, Any]], methods: list[str], cohorts: list[str]) -> dict[str, Any]:
    summary: dict[str, Any] = {"methods": methods, "cohorts": {}}
    for cohort in cohorts:
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        summary["cohorts"][cohort] = {}
        for method in methods:
            subset = [row for row in cohort_rows if row["method_id"] == method]
            if not subset:
                continue
            edge = [float(row["edge_amplitude_mae"]) for row in subset if _is_finite(row.get("edge_amplitude_mae"))]
            summary["cohorts"][cohort][method] = {
                "run_count": len({int(row["seed"]) for row in subset}),
                "group_count": len({int(row["group_id"]) for row in subset}),
                "mean_psnr_db": float(np.mean([float(row["psnr_db"]) for row in subset])),
                "mean_ssim": float(np.mean([float(row["ssim"]) for row in subset])),
                "mean_edge_amplitude_mae": float(np.mean(edge)) if edge else None,
                "edge_amplitude_mae_finite_rows": len(edge),
                "edge_amplitude_mae_total_rows": len(subset),
                "by_scene_type": {
                    scene: float(np.mean([float(row["psnr_db"]) for row in subset if row["scene_type"] == scene]))
                    for scene in sorted({row["scene_type"] for row in subset})
                },
            }
    return summary


def _route_b(rows: list[dict[str, Any]], protocol: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    comparisons = {}
    for cohort in ("screen_a", "screen_b", "screen_c"):
        differences = runner._paired_metric_delta_matrix(
            rows,
            cohort=cohort,
            baseline_method="K-B1",
            candidate_method="K-B3",
            metric="psnr_db",
            transform="difference",
        )
        margin_db = float(protocol["route_b"]["noninferiority"]["margin_db"])
        comparisons[cohort] = runner.route_b_noninferiority(
            differences, margin_db=margin_db, n_boot=10000, seed=2026122999,
        )
    policy = protocol["statistics"]["route_b_guardrails"]
    guardrails = {
        cohort: runner._run_guardrail_suite(
            rows, cohort=cohort, baseline_method="K-B1", candidate_method="K-B3",
            policy=policy, seed=2026122199 + offset * 100,
        )
        for offset, cohort in enumerate(("screen_a", "screen_b"))
    }
    screen_c_delta = summary["cohorts"]["screen_c"]["K-B3"]["mean_psnr_db"] - summary["cohorts"]["screen_c"]["K-B1"]["mean_psnr_db"]
    screen_c_floor = float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"])
    passes = (
        comparisons["screen_a"]["passes_noninferiority"]
        and comparisons["screen_b"]["passes_noninferiority"]
        and all(item["passes_all"] for item in guardrails.values())
        and screen_c_delta >= screen_c_floor
    )
    return {
        "primary_comparison": "K-B3 noisy-MSE vs K-B1 clean-MSE",
        "per_cohort_noninferiority": comparisons,
        "guardrails_screen_a_b": guardrails,
        "screen_c_mean_psnr_delta_db": screen_c_delta,
        "screen_c_minimum_point_delta_db": screen_c_floor,
        "screen_c_stress_guardrail_passes": bool(screen_c_delta >= screen_c_floor),
        "passes_screen_a_and_b": bool(
            comparisons["screen_a"]["passes_noninferiority"]
            and comparisons["screen_b"]["passes_noninferiority"]
            and all(item["passes_all"] for item in guardrails.values())
        ),
        "overall_route_b_gate_passes": bool(passes),
    }


def _record_primary_failure(
    *,
    coverage: dict[str, dict[str, Any]],
    verified_inputs: dict[str, str],
    protocol_sha: str,
) -> None:
    if FAILURE_PATH.exists():
        raise FileExistsError(f"Route A 原分析失败记录已存在，拒绝覆盖：{FAILURE_PATH}")
    started = json.loads(STARTED_PATH.read_text(encoding="utf-8"))
    completed = json.loads(COMPLETED_PATH.read_text(encoding="utf-8"))
    payload = {
        "failure_id": "phase-k-screen-route-a-primary-edge-nonfinite-v1",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_attempt": 1,
        "exception_type": "ValueError",
        "exception_message": "paired_differences 必须为 finite",
        "failure_location": "route_a_primary_tests -> paired_group_bootstrap(edge_amplitude_mae)",
        "cause": "frozen _paired_metric_delta_matrix converts undefined edge metric pairs to NaN; frozen paired_group_bootstrap fails closed on any non-finite value",
        "undefined_metric_contract": "Scharr edge metric returns None when reference or prediction has fewer than 8 nonzero interior gradient pixels or prediction edge amplitude is <= 1e-8",
        "selected_csd_model": json.loads((EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8"))["selected_csd_model"],
        "edge_pair_coverage": coverage,
        "route_a_primary_gate_status": "NOT_EVALUABLE",
        "no_imputation_or_gate_change": True,
        "screen_access_count": 1,
        "screen_access_started_sha256": _sha256(STARTED_PATH),
        "screen_access_completed_sha256": _sha256(COMPLETED_PATH),
        "screen_csv_sha256": _sha256(CSV_PATH),
        "checkpoint_freeze_sha256": _sha256(FREEZE_PATH),
        "protocol_sha256": protocol_sha,
        "verified_capture_chain_sha256": verified_inputs,
        "test_set_accessed": bool(started.get("test_set_accessed", False) or completed.get("test_set_accessed", False)),
        "test_set_used": bool(started.get("test_set_used", False) or completed.get("test_set_used", False)),
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    path_part = FAILURE_PATH.with_suffix(".json.part")
    with path_part.open("xb") as stream:
        stream.write(_json_bytes(payload))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(path_part, FAILURE_PATH)


def analyze_partial_once() -> dict[str, Any]:
    for path in (ANALYSIS_PATH, ANALYSIS_MARKER_PATH, ANALYSIS_PATH.with_suffix(".json.part"), ANALYSIS_MARKER_PATH.with_suffix(".json.part")):
        if path.exists():
            raise FileExistsError(f"Screen 分析输出已存在，拒绝覆盖：{path}")
    started = json.loads(STARTED_PATH.read_text(encoding="utf-8"))
    completed = json.loads(COMPLETED_PATH.read_text(encoding="utf-8"))
    if int(started.get("screen_access_count", 0)) != 1 or int(completed.get("screen_access_count", 0)) != 1:
        raise ValueError("Screen 标记不是单次访问")
    if any(item.get(flag) for item in (started, completed) for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_accessed", "historical_jr6_screen_accessed")):
        raise ValueError("Screen 标记违反 test/confirmation/JR6 隔离合同")
    if completed.get("status") != "complete" or completed.get("completion_kind") != "lossless_postrun_duplicate_recovery":
        raise ValueError("Screen 完成标记不是已验证的无损后处理恢复")
    for name, expected_sha in started.get("evaluator_source_sha256", {}).items():
        if _sha256(runner.ROOT / "scripts" / name) != expected_sha:
            raise ValueError(f"Screen 后评价源码发生变化：{name}")
    verified_csv, capture, verified_inputs = verify_capture_chain(runner.ROOT, completed, completion_path=COMPLETED_PATH)
    if verified_csv.resolve() != CSV_PATH.resolve() or not capture:
        raise ValueError("Screen 完成标记未绑定 canonical CSV 与定性捕获")
    recovery_path = runner.ROOT / str(completed["recovery_manifest"])
    if _sha256(recovery_path) != completed["recovery_manifest_sha256"]:
        raise ValueError("Screen CSV 无损恢复清单 SHA256 不匹配")

    freeze, frozen_runs = runner._load_frozen_runs()
    protocol, protocol_sha = runner._load_protocol()
    with CSV_PATH.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_runs = {
        (runner._variant_id(str(manifest["input_fingerprint"]["method_id"]), runner._robustness_name(manifest)), int(manifest["seed"]))
        for manifest, _ in frozen_runs
    }
    runner._validate_screen_rows(
        rows,
        expected_runs,
        expected_groups_per_cohort=int(protocol["data"]["roles"]["screen_a"]["count"]),
        expected_group_metadata=expected_group_metadata(completed.get("cohort_manifests", {})),
    )
    methods = sorted({str(row["method_id"]) for row in rows})
    cohorts = sorted({str(row["cohort"]) for row in rows})
    summary = _descriptive_summary(rows, methods, cohorts)
    selected_csd = json.loads((EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8"))["selected_csd_model"]
    coverage = {
        cohort: _edge_pair_coverage(rows, cohort=cohort, baseline_method="K-A1", candidate_method=selected_csd)
        for cohort in ("screen_a", "screen_b")
    }
    _record_primary_failure(coverage=coverage, verified_inputs=verified_inputs, protocol_sha=protocol_sha)

    route_a_guardrail_policy = protocol["statistics"]["route_a_guardrails"]
    route_a_guardrails = {
        cohort: runner._run_guardrail_suite(
            rows, cohort=cohort, baseline_method="K-A1", candidate_method=selected_csd,
            policy=route_a_guardrail_policy, seed=2026121999 + offset * 100,
        )
        for offset, cohort in enumerate(("screen_a", "screen_b"))
    }
    screen_c_csd_delta = summary["cohorts"]["screen_c"][selected_csd]["mean_psnr_db"] - summary["cohorts"]["screen_c"]["K-A1"]["mean_psnr_db"]
    screen_c_floor = float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"])
    summary["route_a"] = {
        "selected_csd_model": selected_csd,
        "primary_gate_status": "NOT_EVALUABLE",
        "primary_gate_failure_record": str(FAILURE_PATH.relative_to(runner.ROOT)),
        "primary_edge_pair_coverage": coverage,
        "guardrails_screen_a_b": route_a_guardrails,
        "guardrails_pass_screen_a_b": all(item["passes_all"] for item in route_a_guardrails.values()),
        "screen_b_mean_psnr_delta_db": summary["cohorts"]["screen_b"][selected_csd]["mean_psnr_db"] - summary["cohorts"]["screen_b"]["K-A1"]["mean_psnr_db"],
        "screen_c_mean_psnr_delta_db": screen_c_csd_delta,
        "screen_c_minimum_point_delta_db": screen_c_floor,
        "screen_c_stress_guardrail_passes": bool(screen_c_csd_delta >= screen_c_floor),
        "overall_route_a_gate_passes": None,
    }
    summary["route_b"] = _route_b(rows, protocol, summary)
    summary["analysis_status"] = "COMPLETE_WITH_ROUTE_A_PRIMARY_NOT_EVALUABLE"
    summary["analysis_note"] = (
        "冻结统计器对未定义 edge_amplitude_mae 失败保护；本报告不填补缺失值、不改 gate。"
        "Route B 使用冻结函数和阈值独立完成。"
    )
    summary["provenance"] = {
        "screen_access_started_sha256": _sha256(STARTED_PATH),
        "screen_access_completed_sha256": _sha256(COMPLETED_PATH),
        "screen_csv_sha256": _sha256(CSV_PATH),
        "checkpoint_freeze_sha256": _sha256(FREEZE_PATH),
        "protocol_sha256": protocol_sha,
        "verified_capture_chain_sha256": verified_inputs,
        "partial_analysis_script_sha256": _sha256(Path(__file__)),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    payload_bytes = _json_bytes(summary)
    analysis_part = ANALYSIS_PATH.with_suffix(".json.part")
    with analysis_part.open("xb") as stream:
        stream.write(payload_bytes)
        stream.flush()
        os.fsync(stream.fileno())
    analysis_sha = hashlib.sha256(payload_bytes).hexdigest()
    os.replace(analysis_part, ANALYSIS_PATH)
    marker = {
        "status": "complete",
        "analysis_scope_status": summary["analysis_status"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "screen_access_count": 1,
        "screen_access_started_sha256": _sha256(STARTED_PATH),
        "screen_access_completed_sha256": _sha256(COMPLETED_PATH),
        "screen_csv_sha256": _sha256(CSV_PATH),
        "capture_manifest_sha256": completed["qualitative_capture_manifest_sha256"],
        "checkpoint_freeze_sha256": _sha256(FREEZE_PATH),
        "analysis_sha256": analysis_sha,
        "route_a_primary_gate_status": "NOT_EVALUABLE",
        "route_b_overall_gate_passes": summary["route_b"]["overall_route_b_gate_passes"],
        "test_set_accessed": False,
        "test_set_used": False,
    }
    marker_part = ANALYSIS_MARKER_PATH.with_suffix(".json.part")
    with marker_part.open("xb") as stream:
        stream.write(_json_bytes(marker))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(marker_part, ANALYSIS_MARKER_PATH)
    return marker


def main() -> int:
    marker = analyze_partial_once()
    route_b = json.loads(ANALYSIS_PATH.read_text(encoding="utf-8"))["route_b"]
    result = "通过" if route_b["overall_route_b_gate_passes"] else "未通过"
    print(f"Screen 分层分析已归档；Route A 主检验不可评分；Route B gate={result}；Screen 访问次数=1。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
