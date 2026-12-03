"""Selection-only paired analysis for the Phase I2 loss screen."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_i_matplotlib_cache")

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol


CORE_METRICS = (
    "psnr_db",
    "ssim",
    "edge_amplitude_mae",
    "edge_position_error_px",
    "edge_width_abs_error_px",
    "edge_direction_alignment",
    "bright_point_pixel_mae",
    "bright_point_signed_mean_bias",
    "bright_peak_abs_error",
    "bright_local_integral_signed_relative_error",
    "false_bright_structure_rate",
    "flat_residual_noise_energy",
    "residual_high_frequency_energy",
    "high_frequency_structure_correlation",
)

_CJK_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _CJK_FONT.is_file():
    font_manager.fontManager.addfont(str(_CJK_FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(_CJK_FONT)).get_name()


def paired_group_bootstrap(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    seed: int,
    resamples: int = 10_000,
) -> dict[str, float | int]:
    """Bootstrap paired, already group-aggregated values; do not resample looks."""
    base = np.asarray(baseline, dtype=np.float64)
    other = np.asarray(candidate, dtype=np.float64)
    if base.ndim != 1 or other.ndim != 1 or base.shape != other.shape or base.size == 0:
        raise ValueError("paired bootstrap requires equal non-empty one-dimensional vectors")
    if not np.isfinite(base).all() or not np.isfinite(other).all():
        raise ValueError("paired bootstrap values must be finite")
    if isinstance(seed, bool) or not isinstance(seed, int) or isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 100:
        raise ValueError("seed must be an integer and resamples must be >=100")
    delta = other - base
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(resamples, len(delta)))
    means = delta[indices].mean(axis=1)
    return {
        "mean_delta": float(delta.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "n_groups": int(len(delta)),
    }


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _num(value: str) -> float | None:
    if value == "":
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _group_look_means(
    rows: Iterable[Mapping[str, str]],
    metrics: Sequence[str],
) -> tuple[dict[str, dict[int, dict[str, float | None]]], dict[str, set[int]], list[int]]:
    grouped: dict[str, dict[int, dict[int, dict[str, float | None]]]] = defaultdict(lambda: defaultdict(dict))
    observed_models: set[str] = set()
    observed_looks: set[int] = set()
    for row in rows:
        model = row["model_id"]
        group_id = int(row["group_id"])
        look = int(row["look"])
        observed_models.add(model)
        observed_looks.add(look)
        if look in grouped[model][group_id]:
            raise ValueError(f"duplicate model/group/look row: {model}/{group_id}/{look}")
        grouped[model][group_id][look] = {metric: _num(row.get(metric, "")) for metric in metrics}
    looks = sorted(observed_looks)
    result: dict[str, dict[int, dict[str, float | None]]] = {}
    group_sets: dict[str, set[int]] = {}
    for model in sorted(observed_models):
        result[model] = {}
        group_sets[model] = set(grouped[model])
        for group_id, by_look in grouped[model].items():
            if sorted(by_look) != looks:
                raise ValueError(f"model/group look coverage differs for {model}/{group_id}")
            group_metrics: dict[str, float | None] = {}
            for metric in metrics:
                values = [by_look[look][metric] for look in looks]
                finite = [value for value in values if value is not None]
                group_metrics[metric] = float(np.mean(finite, dtype=np.float64)) if finite else None
            result[model][group_id] = group_metrics
    group_sets_values = list(group_sets.values())
    if group_sets_values and any(value != group_sets_values[0] for value in group_sets_values[1:]):
        raise ValueError("I2 candidates do not share an identical group set")
    return result, group_sets, looks


def analyze_i2_selection(
    evaluation_root: str | Path,
    evaluation_protocol_path: str | Path,
    training_protocol_path: str | Path,
    output_dir: str | Path,
    *,
    bootstrap_seed: int = 20261206,
    bootstrap_resamples: int = 10_000,
) -> dict[str, Any]:
    eval_root = Path(evaluation_root)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    evaluation_protocol = verify_frozen_protocol(evaluation_protocol_path)
    training_protocol = verify_frozen_protocol(training_protocol_path)
    eval_manifest_path = eval_root / "manifest.json"
    eval_manifest = json.loads(eval_manifest_path.read_text(encoding="utf-8"))
    if eval_manifest.get("protocol_sha256") != evaluation_protocol["protocol_sha256"]:
        raise ValueError("evaluation manifest protocol hash mismatch")
    observed_training_hashes = {model.get("model_id"): model.get("training_protocol_sha256") for model in eval_manifest.get("models", [])}
    expected_training_hashes = training_protocol.get("training_protocol_sha256_by_candidate")
    if expected_training_hashes is None:
        expected_training_hashes = {model_id: training_protocol["protocol_sha256"] for model_id in observed_training_hashes}
    if observed_training_hashes != expected_training_hashes:
        raise ValueError("evaluation/training protocol hash mismatch")
    if eval_manifest.get("selection_or_model_choice") is not True:
        raise ValueError("I2 evaluation must be declared as selection/model choice")
    for record in (evaluation_protocol, eval_manifest):
        if record.get("test_set_accessed") is not False or record.get("test_set_used") is not False:
            raise ValueError("I2 analysis requires explicit false test flags")
    input_csv = eval_root / "per_group_metrics.csv"
    rows = _read_rows(input_csv)
    models = [item["id"] for item in training_protocol["candidates"]]
    group_means, group_sets, looks = _group_look_means(rows, CORE_METRICS)
    if set(group_means) != set(models) or looks != [1, 2, 4, 8]:
        raise ValueError("I2 evaluation model or look matrix does not match the frozen protocol")
    expected_groups = int(training_protocol["data"]["selection_count"])
    if any(len(groups) != expected_groups for groups in group_sets.values()):
        raise ValueError("I2 evaluation does not cover the complete Selection cohort")
    baseline_id = "T0"
    if baseline_id not in group_means:
        raise ValueError("T0 baseline is required")

    output.mkdir(parents=True, exist_ok=False)
    candidate_lookup = {item["id"]: item for item in training_protocol["candidates"]}
    summary_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []
    ids = sorted(group_means[baseline_id])
    for model in models:
        summary = {"model_id": model, "candidate_name": candidate_lookup[model]["name"], "loss_name": candidate_lookup[model]["loss_name"], "loss_weights": json.dumps(candidate_lookup[model]["loss_weights"], sort_keys=True), "seed": training_protocol["training"]["seed"], "n_groups": len(ids), "looks_averaged_per_group": ",".join(map(str, looks))}
        for metric in CORE_METRICS:
            values = [group_means[model][group_id][metric] for group_id in ids]
            finite = [value for value in values if value is not None]
            summary[f"mean_{metric}"] = float(np.mean(finite, dtype=np.float64)) if finite else None
            summary[f"median_{metric}"] = float(np.median(finite)) if finite else None
        summary_rows.append(summary)

        if model != baseline_id:
            for metric_index, metric in enumerate(CORE_METRICS):
                paired_ids = [group_id for group_id in ids if group_means[baseline_id][group_id][metric] is not None and group_means[model][group_id][metric] is not None]
                base_values = [float(group_means[baseline_id][group_id][metric]) for group_id in paired_ids]
                model_values = [float(group_means[model][group_id][metric]) for group_id in paired_ids]
                result = paired_group_bootstrap(base_values, model_values, seed=bootstrap_seed + metric_index * 100 + models.index(model), resamples=bootstrap_resamples)
                paired_rows.append({"model_id": model, "baseline_id": baseline_id, "metric": metric, "delta_definition": "candidate_minus_T0", "resampling_unit": "base_group_after_equal_look_mean", "bootstrap_seed": bootstrap_seed + metric_index * 100 + models.index(model), "bootstrap_resamples": bootstrap_resamples, **result, "one_training_seed": True, "selection_cohort_used_for_checkpoint_selection": True})

    scene_meta: dict[int, dict[str, str]] = {}
    data_root = Path(evaluation_protocol["dataset"]["scene_manifest"])
    if not data_root.is_absolute():
        data_root = Path(__file__).resolve().parents[2] / data_root
    scene_manifest = json.loads(data_root.read_text(encoding="utf-8"))
    for record in scene_manifest["records"]:
        scene_meta[int(record["group_id"])] = {"scene_type": str(record["scene_type"]), "generator_mode": str(record["generator_mode"])}
    for model in models:
        strata: dict[tuple[str, str], list[int]] = defaultdict(list)
        for group_id in ids:
            meta = scene_meta[group_id]
            strata[("generator_mode", meta["generator_mode"])].append(group_id)
            strata[("scene_type", meta["scene_type"])].append(group_id)
        for (axis, value), group_ids in sorted(strata.items()):
            row: dict[str, Any] = {"model_id": model, "axis": axis, "stratum": value, "n_groups": len(group_ids)}
            for metric in CORE_METRICS:
                values = [group_means[model][group_id][metric] for group_id in group_ids]
                finite = [item for item in values if item is not None]
                row[f"mean_{metric}"] = float(np.mean(finite, dtype=np.float64)) if finite else None
            subgroup_rows.append(row)

    for name, output_rows in (("i2_candidate_summary.csv", summary_rows), ("i2_paired_group_bootstrap.csv", paired_rows), ("i2_subgroup_summary.csv", subgroup_rows)):
        path = output / name
        fields = sorted({key for row in output_rows for key in row})
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(output_rows)

    points = {row["model_id"]: row for row in summary_rows}
    labels = {row["model_id"]: row["model_id"] for row in summary_rows}
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    plot_specs = (
        ("mean_psnr_db", "mean_edge_amplitude_mae", "PSNR (dB)", "边缘幅值误差"),
        ("mean_psnr_db", "mean_bright_point_pixel_mae", "PSNR (dB)", "高强度像素 MAE"),
        ("mean_edge_amplitude_mae", "mean_flat_residual_noise_energy", "边缘幅值误差", "平坦区残余高频能量"),
    )
    colors = {"T0":"#000000","TE1":"#4477AA","TE2":"#66CCEE","TE3":"#228833","TB1":"#CCBB44","TB2":"#EE6677","TB3":"#AA3377","TR1":"#BBBBBB","TR2":"#332288","TR3":"#44AA99","T4":"#FF8C00"}
    for plot_index, (axis, (x_key, y_key, x_label, y_label)) in enumerate(zip(axes, plot_specs)):
        for model in models:
            row = points[model]
            x_value, y_value = row.get(x_key), row.get(y_key)
            if x_value is None or y_value is None:
                continue
            axis.scatter(float(x_value), float(y_value), label=labels[model] if plot_index == 0 else None, color=colors.get(model), s=48 if model == baseline_id else 36, marker="s" if model == baseline_id else "o")
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.grid(True, alpha=0.25)
    axes[0].set_title("精度与边缘幅值")
    axes[1].set_title("精度与高强度像素")
    axes[2].set_title("边缘与平坦区残余")
    figure.suptitle("I2 Selection 探索性 Pareto 图（四个 look 先按场景平均）")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.015))
    figure.subplots_adjust(bottom=0.24, top=0.86, wspace=0.28)
    figure_path = output / "i2_selection_pareto.png"
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)

    outputs = [output / name for name in ("i2_candidate_summary.csv", "i2_paired_group_bootstrap.csv", "i2_subgroup_summary.csv", "i2_selection_pareto.png")]
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "analysis_status": "EXPLORATORY_SELECTION_ONLY",
        "evaluation_protocol_sha256": evaluation_protocol["protocol_sha256"],
        "training_protocol_sha256": training_protocol["protocol_sha256"],
        "input_sha256": {"per_group_metrics.csv": sha256_file(input_csv), "evaluation_manifest.json": sha256_file(eval_manifest_path), "scene_manifest.json": sha256_file(data_root)},
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "bootstrap": {"method": "paired percentile bootstrap resampling base groups after averaging the four look-level metrics within each group", "seed": bootstrap_seed, "resamples": bootstrap_resamples, "independent_training_seeds": 1},
        "output_sha256": {path.name: sha256_file(path) for path in outputs},
        "group_count": expected_groups,
        "looks": looks,
        "candidate_count": len(models),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    with (output / "analysis_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", required=True)
    parser.add_argument("--evaluation-protocol", required=True)
    parser.add_argument("--training-protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20261206)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    result = analyze_i2_selection(args.evaluation_root, args.evaluation_protocol, args.training_protocol, args.output_dir, bootstrap_seed=args.bootstrap_seed, bootstrap_resamples=args.bootstrap_resamples)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
