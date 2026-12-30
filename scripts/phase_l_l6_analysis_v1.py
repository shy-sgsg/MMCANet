"""Phase L6配对三seed统计、预登记gate和结果汇总。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from scripts.phase_l_l6_formal_v1 import METHOD_IDS, OUTPUT_DIR, PROTOCOL_PATH, validate_protocol


ELIGIBLE_BASELINES = ("edsr_noisy_m1", "dnsr_noisy_m1", "edsr_noisy_m8_fixed")
BOOTSTRAP_REPLICATES = 10_000
ANALYSIS_PATH = Path(__file__).resolve()


def _expected_formal_row_count(method_count: int, seed_count: int,
                               evaluation_group_count: int, stress_group_count: int) -> int:
    """每个正式方法/seed/cohort/group恰有一条逐组记录。"""
    values = (method_count, seed_count, evaluation_group_count, stress_group_count)
    if any(isinstance(value, bool) or int(value) < 1 for value in values):
        raise ValueError("L6正式行数参数必须为正整数")
    if any(int(value) != value for value in values):
        raise ValueError("L6正式行数参数必须为整数")
    return int(method_count) * int(seed_count) * (
        int(evaluation_group_count) + int(stress_group_count)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须是对象：{path}")
    return value


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝写空CSV：{path}")
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _number(row: Mapping[str, Any], field: str) -> float:
    value = row.get(field)
    if value in (None, ""):
        return float("nan")
    number = float(value)
    return number if math.isfinite(number) else float("nan")


def _select_baseline(scores: Mapping[str, Sequence[float]]) -> dict[str, Any]:
    means: dict[str, float] = {}
    for method_id in ELIGIBLE_BASELINES:
        values = np.asarray(scores.get(method_id, ()), dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError(f"development baseline score必须含三个finite seed：{method_id}")
        means[method_id] = float(values.mean(dtype=np.float64))
    selected = max(ELIGIBLE_BASELINES, key=lambda method_id: (means[method_id], -ELIGIBLE_BASELINES.index(method_id)))
    return {
        "selected_method_id": selected,
        "mean_selection_psnr_db_by_method": means,
        "seed_selection_psnr_db_by_method": {key: [float(x) for x in scores[key]] for key in ELIGIBLE_BASELINES},
        "selection_role": "development_l1_formal",
        "evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }


def _paired_matrix(
    rows: Sequence[Mapping[str, Any]], *, cohort: str, method_id: str,
    reference_method_id: str, field: str, seeds: Sequence[int],
    stratum_id: str | None = None,
) -> tuple[np.ndarray, list[int]]:
    selected = [row for row in rows if row.get("cohort") == cohort]
    if stratum_id is not None:
        selected = [row for row in selected if row.get("stratum_id") == stratum_id]
    method_maps: dict[str, dict[int, dict[int, float]]] = {}
    for item in (method_id, reference_method_id):
        method_maps[item] = {}
        for row in selected:
            if row.get("method_id") != item:
                continue
            seed = int(row["seed"])
            group_id = int(row["group_id"])
            by_group = method_maps[item].setdefault(seed, {})
            if group_id in by_group:
                raise ValueError(f"{item}/{seed}/{group_id} duplicated in {cohort}")
            by_group[group_id] = _number(row, field)
    reference, candidate = method_maps[reference_method_id], method_maps[method_id]
    ordered_seeds = [int(seed) for seed in seeds]
    if set(reference) != set(ordered_seeds) or set(candidate) != set(ordered_seeds):
        raise ValueError(f"{cohort}/{method_id} paired seed coverage mismatch")
    group_ids = sorted(reference[ordered_seeds[0]])
    if not group_ids:
        raise ValueError(f"{cohort}/{method_id} has no paired groups")
    delta = np.empty((len(ordered_seeds), len(group_ids)), dtype=np.float64)
    for seed_index, seed in enumerate(ordered_seeds):
        if set(reference[seed]) != set(group_ids) or set(candidate[seed]) != set(group_ids):
            raise ValueError(f"{cohort}/{method_id}/{seed} group IDs differ")
        delta[seed_index] = [candidate[seed][gid] - reference[seed][gid] for gid in group_ids]
    return delta, group_ids


def _paired_delta_matrix(
    rows: Sequence[Mapping[str, Any]], *, cohort: str, method_id: str,
    reference_method_id: str, metric_transform: str, seeds: Sequence[int],
) -> tuple[np.ndarray, list[int]]:
    candidate, ids = _paired_matrix(
        rows, cohort=cohort, method_id=method_id, reference_method_id=reference_method_id,
        field="radiometric_bias" if metric_transform == "absolute_bias_increase" else (
            "edge_amplitude_mae" if metric_transform == "edge_amplitude_mae_increase" else metric_transform
        ), seeds=seeds,
    )
    if metric_transform == "absolute_bias_increase":
        ref, ref_ids = _single_method_matrix(rows, cohort=cohort, method_id=reference_method_id,
                                             field="radiometric_bias", seeds=seeds)
        pred, pred_ids = _single_method_matrix(rows, cohort=cohort, method_id=method_id,
                                               field="radiometric_bias", seeds=seeds)
        if ids != ref_ids or ids != pred_ids:
            raise ValueError("radiometric bias group IDs differ")
        candidate = np.abs(pred) - np.abs(ref)
    if metric_transform == "edge_amplitude_mae_increase":
        valid = np.isfinite(candidate).all(axis=0)
        candidate = candidate[:, valid]
        ids = [group_id for group_id, keep in zip(ids, valid) if keep]
    if not candidate.size or not np.isfinite(candidate).all():
        raise ValueError(f"{metric_transform} paired values missing or non-finite")
    return candidate, ids


def _single_method_matrix(
    rows: Sequence[Mapping[str, Any]], *, cohort: str, method_id: str,
    field: str, seeds: Sequence[int],
) -> tuple[np.ndarray, list[int]]:
    maps: dict[int, dict[int, float]] = {int(seed): {} for seed in seeds}
    for row in rows:
        if row.get("cohort") != cohort or row.get("method_id") != method_id:
            continue
        seed, group_id = int(row["seed"]), int(row["group_id"])
        if seed not in maps or group_id in maps[seed]:
            raise ValueError(f"{method_id}/{seed}/{group_id} duplicated or unexpected")
        maps[seed][group_id] = _number(row, field)
    ids = sorted(maps[int(seeds[0])])
    if not ids or any(sorted(maps[int(seed)]) != ids for seed in seeds):
        raise ValueError(f"{cohort}/{method_id} group coverage mismatch")
    return np.asarray([[maps[int(seed)][gid] for gid in ids] for seed in seeds], dtype=np.float64), ids


def _bootstrap_summary(
    matrix: np.ndarray, *, seed: int, replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if matrix.ndim != 2 or min(matrix.shape) < 2 or not np.isfinite(matrix).all():
        raise ValueError("paired bootstrap要求finite的[seed, group]矩阵")
    seed_count, group_count = matrix.shape
    rng = np.random.default_rng(int(seed))
    group_boot = np.empty(replicates, dtype=np.float64)
    seed_boot = np.empty(replicates, dtype=np.float64)
    hierarchical_boot = np.empty(replicates, dtype=np.float64)
    group_values = matrix.mean(axis=0, dtype=np.float64)
    seed_values = matrix.mean(axis=1, dtype=np.float64)
    for start in range(0, replicates, 128):
        stop = min(start + 128, replicates)
        size = stop - start
        group_indices = rng.integers(0, group_count, size=(size, group_count))
        group_boot[start:stop] = group_values[group_indices].mean(axis=1, dtype=np.float64)
        sampled_seeds = rng.integers(0, seed_count, size=(size, seed_count))
        seed_boot[start:stop] = seed_values[sampled_seeds].mean(axis=1, dtype=np.float64)
        sampled_groups = rng.integers(0, group_count, size=(size, group_count))
        sampled_seeds = rng.integers(0, seed_count, size=(size, seed_count))
        hierarchical = np.zeros(size, dtype=np.float64)
        for position in range(seed_count):
            hierarchical += matrix[sampled_seeds[:, position, None], sampled_groups].mean(axis=1) / seed_count
        hierarchical_boot[start:stop] = hierarchical
    return {
        "point_estimate": float(matrix.mean(dtype=np.float64)),
        "paired_seed_count": int(seed_count),
        "paired_group_count": int(group_count),
        "group_only_one_sided_95_lower": float(np.quantile(group_boot, 0.05)),
        "group_only_one_sided_95_upper": float(np.quantile(group_boot, 0.95)),
        "seed_only_one_sided_95_lower": float(np.quantile(seed_boot, 0.05)),
        "seed_only_one_sided_95_upper": float(np.quantile(seed_boot, 0.95)),
        "hierarchical_one_sided_95_lower": float(np.quantile(hierarchical_boot, 0.05)),
        "hierarchical_one_sided_95_upper": float(np.quantile(hierarchical_boot, 0.95)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
    }


def _summary_tables(rows: Sequence[Mapping[str, Any]], output: Path) -> None:
    metric_fields = (
        "psnr_db", "ssim", "rmse", "mae", "radiometric_bias", "homogeneous_residual_std",
        "edge_position_error_px", "edge_amplitude_mae", "edge_width_abs_error_px",
        "edge_direction_alignment", "edge_missing_fraction", "spurious_edge_fraction",
        "peak_region_mae", "peak_max_abs_error", "bright_integral_abs_error",
        "bright_integral_relative_error", "false_bright_fraction",
    )
    by_seed: dict[tuple[str, str, str, int], list[Mapping[str, Any]]] = {}
    by_stratum: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    by_scene: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    overall: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row["method_id"]), str(row["cohort"]), str(row["stratum_id"]), int(row["seed"]))
        by_seed.setdefault(key, []).append(row)
        by_stratum.setdefault(key[:3], []).append(row)
        by_scene.setdefault((str(row["method_id"]), str(row["cohort"]), str(row["scene_type"])), []).append(row)
        overall.setdefault((str(row["method_id"]), str(row["cohort"])), []).append(row)
    seed_records: list[dict[str, Any]] = []
    for (method, cohort, stratum, seed), selected in sorted(by_seed.items()):
        record: dict[str, Any] = {"method_id": method, "cohort": cohort, "stratum_id": stratum,
                                  "seed": seed, "group_count": len(selected)}
        for field in metric_fields:
            values = np.asarray([_number(row, field) for row in selected], dtype=np.float64)
            finite = values[np.isfinite(values)]
            record[f"{field}_mean"] = float(finite.mean()) if finite.size else None
            if field == "edge_amplitude_mae":
                record[f"{field}_applicable_group_count"] = int(finite.size)
        seed_records.append(record)
    stratum_records: list[dict[str, Any]] = []
    for (method, cohort, stratum), selected in sorted(by_stratum.items()):
        record = {"method_id": method, "cohort": cohort, "stratum_id": stratum,
                  "group_count_per_seed": len(selected) // 3}
        for field in metric_fields:
            values = np.asarray([_number(row, field) for row in selected], dtype=np.float64)
            finite = values[np.isfinite(values)]
            record[f"{field}_mean"] = float(finite.mean()) if finite.size else None
            if field == "edge_amplitude_mae":
                record[f"{field}_applicable_row_count"] = int(finite.size)
        stratum_records.append(record)
    _write_csv(output / "summary_by_seed.csv", seed_records)
    _write_csv(output / "summary_by_stratum.csv", stratum_records)
    scene_records: list[dict[str, Any]] = []
    for (method, cohort, scene_type), selected in sorted(by_scene.items()):
        record = {"method_id": method, "cohort": cohort, "scene_type": scene_type,
                  "group_count_across_seeds": len(selected), "unique_group_count": len({int(row["group_id"]) for row in selected})}
        for field in metric_fields:
            values = np.asarray([_number(row, field) for row in selected], dtype=np.float64)
            finite = values[np.isfinite(values)]
            record[f"{field}_mean"] = float(finite.mean()) if finite.size else None
            if field == "edge_amplitude_mae":
                record[f"{field}_applicable_row_count"] = int(finite.size)
        scene_records.append(record)
    overall_records: list[dict[str, Any]] = []
    for (method, cohort), selected in sorted(overall.items()):
        record = {"method_id": method, "cohort": cohort,
                  "group_count_across_seeds": len(selected), "unique_group_count": len({int(row["group_id"]) for row in selected})}
        for field in metric_fields:
            values = np.asarray([_number(row, field) for row in selected], dtype=np.float64)
            finite = values[np.isfinite(values)]
            record[f"{field}_mean"] = float(finite.mean()) if finite.size else None
            if field == "edge_amplitude_mae":
                record[f"{field}_applicable_row_count"] = int(finite.size)
        overall_records.append(record)
    _write_csv(output / "summary_by_scene_type.csv", scene_records)
    _write_csv(output / "summary_overall.csv", overall_records)


def analyze_l6_formal(*, training_dir: str | Path = OUTPUT_DIR) -> dict[str, Any]:
    root = Path(training_dir)
    protocol = validate_protocol()
    manifest_path = root / "training_manifest.json"
    training_manifest = _read_json(manifest_path)
    if training_manifest.get("status") != "checkpoints_frozen" or training_manifest.get("test_set_used") is not False:
        raise ValueError("L6分析要求冻结矩阵且test未使用")
    evaluation_dir = root / "evaluation_l6_once"
    evaluation_status = _read_json(evaluation_dir / "evaluation_status.json")
    if evaluation_status.get("status") != "evaluation_complete" or evaluation_status.get("test_set_used") is not False:
        raise ValueError("L6 evaluation/stress必须一次完成且test未使用")
    if evaluation_status.get("evaluation_accessed") is not True or evaluation_status.get("stress_accessed") is not True or evaluation_status.get("test_set_accessed") is not False:
        raise ValueError("L6 evaluation status sealed-role flags异常")
    if training_manifest.get("evaluation_accessed") is not True or training_manifest.get("stress_accessed") is not True:
        raise ValueError("L6 checkpoint freeze manifest没有记录正式cohort访问")
    eval_summary = _read_json(evaluation_dir / "evaluation_summary.json")
    if eval_summary.get("per_group_metrics_sha256") != _sha256(evaluation_dir / "per_group_metrics.csv"):
        raise ValueError("L6逐组CSV hash不匹配")
    if eval_summary.get("baseline_per_group_metrics_sha256") != _sha256(evaluation_dir / "baseline_per_group_metrics.csv"):
        raise ValueError("L6 baseline逐组CSV hash不匹配")
    if eval_summary.get("runtime_and_cost_sha256") != _sha256(evaluation_dir / "runtime_and_cost.csv"):
        raise ValueError("L6 runtime/cost CSV hash不匹配")
    if eval_summary.get("qualitative_manifest_sha256") != _sha256(evaluation_dir / "qualitative_manifest.json"):
        raise ValueError("L6 qualitative manifest hash不匹配")
    if eval_summary.get("protocol_sha256") != _sha256(PROTOCOL_PATH):
        raise ValueError("L6 evaluation protocol hash不匹配")
    if training_manifest.get("evaluation_summary_sha256") != _sha256(evaluation_dir / "evaluation_summary.json"):
        raise ValueError("L6 training manifest与evaluation summary hash不匹配")
    selection = _read_json(root / "development_baseline_selection.json")
    selection_path = root / "development_baseline_selection.json"
    if training_manifest.get("development_baseline_selection_sha256") != _sha256(selection_path):
        raise ValueError("发展集baseline选择hash未绑定至freeze manifest")
    if any(selection.get(key) is not False for key in ("evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used")):
        raise ValueError("development baseline selection sealed flags异常")
    rows = _read_rows(evaluation_dir / "per_group_metrics.csv")
    formal = [row for row in rows if row.get("method_id") in METHOD_IDS]
    seeds = [int(x) for x in protocol["training"]["paired_seeds"]]
    expected_formal_rows = _expected_formal_row_count(
        len(METHOD_IDS), len(seeds), int(eval_summary["evaluation_group_count"]),
        int(eval_summary["stress_group_count"]),
    )
    if len(formal) != expected_formal_rows:
        raise ValueError("L6正式逐组记录数量与protocol不一致")

    nominal = _paired_matrix(
        formal, cohort="evaluation", method_id="edsr_noisy_m1", reference_method_id="edsr_clean_m1",
        field="psnr_db", seeds=seeds, stratum_id="nominal",
    )[0]
    l1_ni = _bootstrap_summary(nominal, seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 1)
    l1_ni["pass"] = bool(
        l1_ni["point_estimate"] > -0.15
        and l1_ni["hierarchical_one_sided_95_lower"] > -0.15
    )
    dnsr_secondary = _bootstrap_summary(
        _paired_matrix(formal, cohort="evaluation", method_id="dnsr_noisy_m1",
                       reference_method_id="dnsr_clean_m1", field="psnr_db", seeds=seeds,
                       stratum_id="nominal")[0],
        seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 2,
    )

    selected_baseline = str(selection["selected_method_id"])
    stress_psnr = _bootstrap_summary(
        _paired_matrix(formal, cohort="stress", method_id="edsr_noisy_m8_randomized",
                       reference_method_id=selected_baseline, field="psnr_db", seeds=seeds)[0],
        seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 3,
    )
    stress_ssim = _bootstrap_summary(
        _paired_matrix(formal, cohort="stress", method_id="edsr_noisy_m8_randomized",
                       reference_method_id=selected_baseline, field="ssim", seeds=seeds)[0],
        seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 4,
    )
    stress_abs_bias, bias_ids = _paired_delta_matrix(
        formal, cohort="stress", method_id="edsr_noisy_m8_randomized", reference_method_id=selected_baseline,
        metric_transform="absolute_bias_increase", seeds=seeds,
    )
    stress_bright = _paired_matrix(
        formal, cohort="stress", method_id="edsr_noisy_m8_randomized", reference_method_id=selected_baseline,
        field="bright_integral_relative_error", seeds=seeds,
    )[0]
    stress_edge, edge_ids = _paired_delta_matrix(
        formal, cohort="stress", method_id="edsr_noisy_m8_randomized", reference_method_id=selected_baseline,
        metric_transform="edge_amplitude_mae_increase", seeds=seeds,
    )
    guard_metrics = {
        "ssim_difference": stress_ssim,
        "absolute_radiometric_bias_increase": _bootstrap_summary(
            stress_abs_bias, seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 5),
        "bright_integral_relative_error_increase": _bootstrap_summary(
            stress_bright, seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 6),
        "edge_amplitude_mae_increase": _bootstrap_summary(
            stress_edge, seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 7),
    }
    capacity = _bootstrap_summary(
        _paired_matrix(formal, cohort="stress", method_id="edsr_noisy_m8_randomized",
                       reference_method_id="edsr_noisy_m8_fixed", field="psnr_db", seeds=seeds)[0],
        seed=int(protocol["statistics_and_gate"]["bootstrap"]["seed"]) + 8,
    )
    gates = protocol["statistics_and_gate"]["l4_robust_candidate_gate"]["guards_vs_selected_baseline"]
    guard_pass = {
        "ssim": guard_metrics["ssim_difference"]["hierarchical_one_sided_95_lower"] > float(gates["ssim_difference_one_sided_95_lower_gt"]),
        "absolute_radiometric_bias": guard_metrics["absolute_radiometric_bias_increase"]["hierarchical_one_sided_95_upper"] <= float(gates["absolute_radiometric_bias_increase_one_sided_95_upper_le"]),
        "bright_integral_relative_error": guard_metrics["bright_integral_relative_error_increase"]["hierarchical_one_sided_95_upper"] <= float(gates["bright_integral_relative_error_increase_one_sided_95_upper_le"]),
        "edge_amplitude_mae": guard_metrics["edge_amplitude_mae_increase"]["hierarchical_one_sided_95_upper"] <= float(gates["edge_amplitude_mae_increase_one_sided_95_upper_le"]),
    }
    candidate_gate = bool(
        stress_psnr["point_estimate"] >= 0.05
        and stress_psnr["group_only_one_sided_95_lower"] > 0.0
        and stress_psnr["hierarchical_one_sided_95_lower"] > 0.0
        and all(guard_pass.values())
    )
    capacity_gate = bool(
        capacity["point_estimate"] >= 0.0
        and capacity["hierarchical_one_sided_95_lower"] > -0.05
    )
    report = {
        "status": "complete",
        "analysis_source_sha256": _sha256(ANALYSIS_PATH),
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "evaluation_summary_sha256": _sha256(evaluation_dir / "evaluation_summary.json"),
        "per_group_metrics_sha256": _sha256(evaluation_dir / "per_group_metrics.csv"),
        "development_baseline_selection_sha256": _sha256(selection_path),
        "selected_same_supervision_stress_baseline": selected_baseline,
        "development_selection_scores": selection["mean_selection_psnr_db_by_method"],
        "formal_method_count": len(METHOD_IDS), "paired_seeds": seeds,
        "evaluation_group_count": int(eval_summary["evaluation_group_count"]),
        "stress_group_count": int(eval_summary["stress_group_count"]),
        "statistics": {
            "l1_edsr_noisy_vs_clean_nominal_psnr": l1_ni,
            "l1_dnsr_noisy_vs_clean_nominal_psnr_secondary": dnsr_secondary,
            "randomized_m8_vs_selected_baseline_stress_psnr": stress_psnr,
            "randomized_m8_vs_selected_baseline_stress_guards": guard_metrics,
            "randomized_m8_vs_fixed_m8_capacity_control_stress_psnr": capacity,
            "edge_guard_paired_group_count": len(edge_ids),
            "absolute_bias_paired_group_count": len(bias_ids),
        },
        "gates": {
            "l1_noisy_m1_noninferiority": l1_ni["pass"],
            "l4_randomized_m8_quality_and_psnr": candidate_gate,
            "l4_randomized_m8_capacity_matched_control": capacity_gate,
            "l4_randomized_m8_complete": bool(candidate_gate and capacity_gate),
        },
        "sealed_flags": {"evaluation_accessed": True, "stress_accessed": True,
                          "test_set_accessed": False, "test_set_used": False},
        "interpretation_zh": "结果仅适用于本协议的程序化normalized intensity、固定合成scene groups与退化分布；不构成定标真实SAR或跨地理泛化证据。",
    }
    report_path = evaluation_dir / "analysis_report.json"
    if report_path.exists():
        raise FileExistsError("L6 formal analysis一次性输出已存在")
    _summary_tables(formal, evaluation_dir)
    _write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = analyze_l6_formal(training_dir=args.training_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
