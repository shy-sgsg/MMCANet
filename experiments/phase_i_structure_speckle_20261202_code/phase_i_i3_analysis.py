"""Group-paired I3 analysis for the frozen diagnostic evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap

REPO = Path(__file__).resolve().parents[2]
ANALYSIS_PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i3_diagnostic_analysis_v1.json"
EXPECTED_ANALYSIS_PROTOCOL_SHA256 = "ea6fb3cdac38813a9b28de008f2510a7ee80e3b969b0b9c5e158a09d8ed72968"
EVALUATION_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_diagnostic_eval_v1"
PRIMARY_METRICS = (
    "psnr_db", "ssim", "bright_point_pixel_mae", "edge_amplitude_mae",
    "edge_position_error_px", "bright_peak_abs_error", "false_bright_structure_rate",
    "flat_residual_noise_energy",
)
META_COLUMNS = {
    "condition_looks", "condition_mode", "generator_mode", "group_id", "look",
    "model_id", "scene_type", "seed", "bright_region_count", "flat_region_pixel_count",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _finite(value: str | float | int | None) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _mean(values: Iterable[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    return mean(finite) if finite else None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result: {path}")
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_pair(
    values: dict[tuple[str, str, int, int], dict[str, float | None]],
    candidate_id: str,
    candidate_condition: str,
    baseline_id: str,
    baseline_condition: str,
    look: int,
    metric: str,
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    candidate = values
    ids = sorted({key[3] for key in candidate if key[0] == candidate_id and key[1] == candidate_condition and key[2] == look})
    baseline_ids = {key[3] for key in candidate if key[0] == baseline_id and key[1] == baseline_condition and key[2] == look}
    pairs = [group_id for group_id in ids if group_id in baseline_ids]
    pairs = [group_id for group_id in pairs if candidate[(candidate_id, candidate_condition, look, group_id)].get(metric) is not None and candidate[(baseline_id, baseline_condition, look, group_id)].get(metric) is not None]
    if not pairs:
        return {"candidate_id": candidate_id, "candidate_condition": candidate_condition, "baseline_id": baseline_id, "baseline_condition": baseline_condition, "look": look, "metric": metric, "mean_delta": None, "ci95_low": None, "ci95_high": None, "n_groups": 0, "bootstrap_seed": seed, "bootstrap_resamples": resamples}
    base = [float(candidate[(baseline_id, baseline_condition, look, group_id)][metric]) for group_id in pairs]
    other = [float(candidate[(candidate_id, candidate_condition, look, group_id)][metric]) for group_id in pairs]
    return {
        "candidate_id": candidate_id,
        "candidate_condition": candidate_condition,
        "baseline_id": baseline_id,
        "baseline_condition": baseline_condition,
        "look": look,
        "metric": metric,
        "delta_definition": "candidate_minus_baseline",
        "resampling_unit": "paired_base_group",
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        **paired_group_bootstrap(base, other, seed=seed, resamples=resamples),
        "selection_or_model_choice": True,
        "one_training_seed_per_model": True,
    }


def _aggregate_looks(
    values: dict[tuple[str, str, int, int], dict[str, float | None]],
    model_id: str,
    condition: str,
    looks: list[int],
    metrics: list[str],
) -> dict[str, dict[int, tuple[float, int]]]:
    group_ids = sorted({key[3] for key in values if key[0] == model_id and key[1] == condition})
    aggregated: dict[str, dict[int, tuple[float, int]]] = {metric: {} for metric in metrics}
    for metric in metrics:
        for group_id in group_ids:
            per_look = [values[(model_id, condition, look, group_id)].get(metric) for look in looks if (model_id, condition, look, group_id) in values]
            finite = [float(value) for value in per_look if value is not None]
            if finite:
                aggregated[metric][group_id] = (mean(finite), len(finite))
    return aggregated


def analyze(output_dir: Path) -> dict[str, Any]:
    analysis_protocol = verify_frozen_protocol(ANALYSIS_PROTOCOL)
    if analysis_protocol["protocol_sha256"] != EXPECTED_ANALYSIS_PROTOCOL_SHA256:
        raise ValueError("I3 analysis protocol fingerprint mismatch")
    eval_protocol_path = REPO / analysis_protocol["evaluation_protocol"]
    eval_protocol = verify_frozen_protocol(eval_protocol_path)
    eval_manifest_path = REPO / analysis_protocol["evaluation_manifest"]
    eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    input_path = EVALUATION_ROOT / "per_group_metrics.csv"
    if eval_protocol["protocol_sha256"] != analysis_protocol["evaluation_protocol_sha256"]:
        raise ValueError("I3 evaluation protocol hash mismatch")
    if sha256_file(eval_manifest_path) != analysis_protocol["evaluation_manifest_sha256"] or eval_manifest.get("protocol_sha256") != eval_protocol["protocol_sha256"]:
        raise ValueError("I3 evaluation manifest mismatch")
    if sha256_file(input_path) != analysis_protocol["input_per_group_metrics_sha256"]:
        raise ValueError("I3 group-metric input changed after analysis protocol freeze")
    for record in (analysis_protocol, eval_protocol, eval_manifest):
        if record.get("test_set_accessed") is not False or record.get("test_set_used") is not False:
            raise ValueError("I3 analysis requires explicit false test flags")
    if eval_manifest.get("selection_or_model_choice") is not True:
        raise ValueError("I3 is a development diagnostic and must be marked for model choice")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    rows = _read_csv(input_path)
    fields = set(rows[0]) if rows else set()
    metrics = [name for name in fields if name not in META_COLUMNS]
    if not set(PRIMARY_METRICS).issubset(metrics):
        raise ValueError("I3 primary metric set is incomplete")
    expected_groups = set(int(group_id) for group_id in eval_manifest["group_ids"])
    expected_looks = [1, 2, 3, 4, 6, 8]
    expected_conditions = {"N0": {"not_applicable"}, "N1": {"not_applicable"}, "N2": {"not_applicable"}, "N3": {"correct", "fixed_l4", "wrong"}}
    values: dict[tuple[str, str, int, int], dict[str, float | None]] = {}
    metadata: dict[int, tuple[str, str]] = {}
    for row in rows:
        model = row["model_id"]
        condition = row["condition_mode"]
        look = int(row["look"])
        group_id = int(row["group_id"])
        if model not in expected_conditions or condition not in expected_conditions[model]:
            raise ValueError(f"unexpected I3 model/condition: {model}/{condition}")
        key = (model, condition, look, group_id)
        if key in values:
            raise ValueError(f"duplicate I3 group row: {key}")
        values[key] = {metric: _finite(row.get(metric)) for metric in metrics}
        metadata[group_id] = (row["scene_type"], row["generator_mode"])
    expected_keys = {(model, condition, look, group_id) for model, conditions in expected_conditions.items() for condition in conditions for look in expected_looks for group_id in expected_groups}
    if set(values) != expected_keys:
        missing = len(expected_keys - set(values))
        extra = len(set(values) - expected_keys)
        raise ValueError(f"I3 row matrix mismatch: missing={missing}, extra={extra}")
    if len(rows) != 9216 or len(expected_groups) != 256:
        raise ValueError("I3 diagnostic coverage differs from frozen protocol")

    output_dir.mkdir(parents=True)
    summary_rows: list[dict[str, Any]] = []
    for model, conditions in expected_conditions.items():
        for condition in sorted(conditions):
            for look in expected_looks:
                row: dict[str, Any] = {"model_id": model, "condition_mode": condition, "look": look, "n_groups": len(expected_groups), "seed": 20261205}
                for metric in metrics:
                    observed = [values[(model, condition, look, group_id)].get(metric) for group_id in sorted(expected_groups)]
                    finite = [value for value in observed if value is not None]
                    row[f"mean_{metric}"] = _mean(observed)
                    row[f"median_{metric}"] = median(finite) if finite else None
                    row[f"n_{metric}"] = len(finite)
                summary_rows.append(row)
    _write_csv(output_dir / "i3_candidate_summary.csv", summary_rows)

    comparison_specs = [
        ("N3", "correct", "N2", "not_applicable", expected_looks),
        ("N3", "correct", "N3", "fixed_l4", expected_looks),
        ("N3", "correct", "N3", "wrong", expected_looks),
        ("N2", "not_applicable", "N0", "not_applicable", [1]),
        ("N2", "not_applicable", "N1", "not_applicable", [4]),
        ("N3", "correct", "N0", "not_applicable", [1]),
        ("N3", "correct", "N1", "not_applicable", [4]),
    ]
    paired_rows: list[dict[str, Any]] = []
    seed_base = int(analysis_protocol["bootstrap"]["seed"])
    resamples = int(analysis_protocol["bootstrap"]["resamples"])
    for comparison_index, (model, condition, baseline, baseline_condition, looks) in enumerate(comparison_specs):
        for metric_index, metric in enumerate(PRIMARY_METRICS):
            for look in looks:
                seed = seed_base + comparison_index * 100 + metric_index * 10 + look
                paired_rows.append(_bootstrap_pair(values, model, condition, baseline, baseline_condition, look, metric, seed=seed, resamples=resamples))
    _write_csv(output_dir / "i3_paired_group_bootstrap.csv", paired_rows)

    subgroup_rows: list[dict[str, Any]] = []
    for model, conditions in expected_conditions.items():
        for condition in sorted(conditions):
            for look in expected_looks:
                for axis_index, axis in enumerate(("scene_type", "generator_mode")):
                    strata = sorted({meta[axis_index] for meta in metadata.values()})
                    for stratum in strata:
                        ids = [group_id for group_id in sorted(expected_groups) if metadata[group_id][axis_index] == stratum]
                        record: dict[str, Any] = {"model_id": model, "condition_mode": condition, "look": look, "stratification": axis, "stratum": stratum, "n_groups": len(ids)}
                        for metric in PRIMARY_METRICS:
                            record[f"mean_{metric}"] = _mean(values[(model, condition, look, group_id)].get(metric) for group_id in ids)
                        subgroup_rows.append(record)
    _write_csv(output_dir / "i3_subgroup_summary.csv", subgroup_rows)

    level_rows: list[dict[str, Any]] = []
    level_bootstrap_rows: list[dict[str, Any]] = []
    set_specs = {"seen": [1, 2, 4, 8], "unseen_interpolation": [3, 6]}
    for level_set, looks in set_specs.items():
        aggregate: dict[tuple[str, str], dict[str, dict[int, tuple[float, int]]]] = {}
        for model, conditions in expected_conditions.items():
            for condition in sorted(conditions):
                aggregate[(model, condition)] = _aggregate_looks(values, model, condition, looks, PRIMARY_METRICS)
                for metric in PRIMARY_METRICS:
                    group_values = aggregate[(model, condition)][metric]
                    nums = [value for value, _ in group_values.values()]
                    level_rows.append({"model_id": model, "condition_mode": condition, "level_set": level_set, "looks": ",".join(map(str, looks)), "metric": metric, "mean_group_mean": _mean(nums), "median_group_mean": median(nums) if nums else None, "n_groups": len(nums), "mean_looks_per_group": mean([n for _, n in group_values.values()]) if nums else 0})
        for metric_index, metric in enumerate(PRIMARY_METRICS):
            left = aggregate[("N2", "not_applicable")][metric]
            right = aggregate[("N3", "correct")][metric]
            ids = sorted(set(left) & set(right))
            base = [left[group_id][0] for group_id in ids]
            candidate = [right[group_id][0] for group_id in ids]
            seed = seed_base + 5000 + (0 if level_set == "seen" else 500) + metric_index
            stats = paired_group_bootstrap(base, candidate, seed=seed, resamples=resamples)
            level_bootstrap_rows.append({"model_id": "N3", "condition_mode": "correct", "baseline_id": "N2", "baseline_condition": "not_applicable", "level_set": level_set, "looks": ",".join(map(str, looks)), "metric": metric, "delta_definition": "N3_correct_minus_N2", "resampling_unit": "paired_base_group_after_within_group_equal_look_mean", "bootstrap_seed": seed, "bootstrap_resamples": resamples, **stats, "one_training_seed_per_model": True, "selection_or_model_choice": True})
    _write_csv(output_dir / "i3_level_set_summary.csv", level_rows)
    _write_csv(output_dir / "i3_level_set_bootstrap.csv", level_bootstrap_rows)

    by_key = {(row["candidate_id"], row["candidate_condition"], row["baseline_id"], row["baseline_condition"], int(row["look"]), row["metric"]): row for row in paired_rows}
    psnr_l1 = by_key[("N3", "correct", "N2", "not_applicable", 1, "psnr_db")]
    psnr_l4 = by_key[("N3", "correct", "N2", "not_applicable", 4, "psnr_db")]
    core_improvement = all(float(row["ci95_low"]) > 0 for row in (psnr_l1, psnr_l4))
    guard_rows = [by_key[("N3", "correct", "N2", "not_applicable", look, metric)] for look in (1, 4) for metric in ("edge_amplitude_mae", "bright_point_pixel_mae", "false_bright_structure_rate")]
    guard_no_clear_harm = all(float(row["ci95_low"]) <= 0 for row in guard_rows)
    mode_rows = [by_key[("N3", "correct", "N3", mode, look, "psnr_db")] for mode in ("fixed_l4", "wrong") for look in (1, 4)]
    condition_aligned_better = any(float(row["ci95_low"]) > 0 for row in mode_rows)
    n4_eligible = core_improvement and guard_no_clear_harm and condition_aligned_better
    decision = {
        "decision": "N4_SCREEN_ELIGIBLE" if n4_eligible else "STOP_N4_CONDITION_ESTIMATION_ROUTE",
        "checks": {
            "N3_correct_PSNR_CI_positive_vs_N2_at_L1_and_L4": core_improvement,
            "no_clear_deterioration_in_edge_bright_false_structure_guards_at_L1_L4": guard_no_clear_harm,
            "N3_correct_beats_fixed_or_wrong_PSNR_on_L1_or_L4": condition_aligned_better,
        },
        "protocol_sha256": analysis_protocol["protocol_sha256"],
        "one_training_seed_per_model": True,
        "selection_cohort_used_for_model_choice": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "interpretation": "N4 若满足以上探索性 screen 条件仍需新协议和 seed 复核；本结论不构成独立泛化或正式晋级。",
    }
    (output_dir / "i3_n4_route_decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"N0":"#0072B2","N1":"#D55E00","N2":"#009E73","N3_correct":"#CC79A7","N3_fixed_l4":"#E69F00","N3_wrong":"#56B4E9"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)
    x = expected_looks
    series = [("N0", "not_applicable", "N0 L1 专项"), ("N1", "not_applicable", "N1 L4 专项"), ("N2", "not_applicable", "N2 混合无条件"), ("N3", "correct", "N3 正确 oracle"), ("N3", "fixed_l4", "N3 固定 L4"), ("N3", "wrong", "N3 错误条件")]
    for model, condition, label in series:
        means_psnr=[]; means_bright=[]
        for look in x:
            row=next(r for r in summary_rows if r["model_id"]==model and r["condition_mode"]==condition and r["look"]==look)
            means_psnr.append(row["mean_psnr_db"])
            means_bright.append(row["mean_bright_point_pixel_mae"])
        style = "-" if condition in ("not_applicable", "correct") else ("--" if condition == "fixed_l4" else ":")
        color=colors[f"{model}_{condition}" if model=="N3" else model]
        axes[0].plot(x, means_psnr, marker="o", color=color, linestyle=style, label=label, linewidth=1.7, markersize=4)
        axes[1].plot(x, means_bright, marker="o", color=color, linestyle=style, label=label, linewidth=1.7, markersize=4)
    axes[0].set_xlabel("真实合成噪声水平 L")
    axes[0].set_ylabel("PSNR（dB）")
    axes[0].set_title("分噪声水平恢复精度")
    axes[1].set_xlabel("真实合成噪声水平 L")
    axes[1].set_ylabel("亮点像素 MAE")
    axes[1].set_title("亮结构像素误差")
    for axis in axes:
        axis.set_xticks(x)
        axis.grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.savefig(output_dir / "i3_noise_condition_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    input_paths = [input_path, EVALUATION_ROOT / "summary_by_model_look.csv", eval_manifest_path, eval_protocol_path, ANALYSIS_PROTOCOL]
    manifest = {
        "analysis": "phase_i_i3_group_paired_analysis_v1",
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "analysis_protocol_sha256": analysis_protocol["protocol_sha256"],
        "evaluation_protocol_sha256": eval_protocol["protocol_sha256"],
        "evaluation_manifest_sha256": sha256_file(eval_manifest_path),
        "input_sha256": {path.relative_to(REPO).as_posix(): sha256_file(path) for path in input_paths},
        "outputs": {path.name: sha256_file(path) for path in sorted(output_dir.iterdir()) if path.is_file() and path.name != "analysis_manifest.json"},
        "groups": len(expected_groups),
        "rows": len(rows),
        "looks": expected_looks,
        "one_training_seed_per_model": True,
        "selection_cohort_used_for_model_choice": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "phase_i_i3_analysis.py").write_bytes(Path(__file__).read_bytes())
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.out), ensure_ascii=False, indent=2))
