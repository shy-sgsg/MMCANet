"""按场景组汇总 I4 三个固定噪声副本并比较结构机制。"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap

REPO = Path(__file__).resolve().parents[2]
TRAIN_PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i4_structure_design_v1.json"
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
OUTPUT_DIR = RUN_ROOT / "i4_screen_analysis_v1"
SESSION_DISCLOSURE = REPO / "experiments/phase_i_structure_speckle_20261202_run02/phase_i_session_access_disclosure_20261203.json"
METRICS = (
    "psnr_db", "ssim", "rmse", "mae", "edge_correlation", "edge_amplitude_mae",
    "edge_position_error_px", "edge_width_abs_error_px", "edge_direction_alignment",
    "flat_region_mae", "flat_residual_noise_energy", "bright_point_signed_mean_bias",
    "bright_point_mean_absolute_error", "bright_point_pixel_mae", "bright_peak_abs_error",
    "false_bright_structure_rate", "residual_high_frequency_energy", "high_frequency_structure_correlation",
)
META_COLUMNS = ("model_id", "condition_mode", "condition_looks", "look", "group_id", "seed", "scene_type", "generator_mode")
COMPARISONS = (("C1", "C0", "multiscale_increment"), ("C2", "C0", "dual_branch_increment"), ("C3", "C2", "oracle_condition_increment"))


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def aggregate_i4_replicates(
    rows_by_replicate: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    metrics: tuple[str, ...] = METRICS,
    expected_replicates: int = 3,
) -> list[dict[str, Any]]:
    expected = set(range(1, expected_replicates + 1))
    if set(rows_by_replicate) != expected:
        raise ValueError("I4 Screen replicate coverage must be exactly 1..expected_replicates")
    indexed: dict[int, dict[tuple[str, str, int, int], dict[str, Any]]] = {}
    for replicate, rows in rows_by_replicate.items():
        current: dict[tuple[str, str, int, int], dict[str, Any]] = {}
        for source in rows:
            key = (str(source["model_id"]), str(source["condition_mode"]), int(source["look"]), int(source["group_id"]))
            if key in current:
                raise ValueError(f"duplicate I4 Screen row in replicate {replicate}: {key}")
            current[key] = dict(source)
        indexed[replicate] = current
    reference_keys = set(indexed[1])
    if not reference_keys or any(set(current) != reference_keys for current in indexed.values()):
        raise ValueError("I4 Screen replicate model/group/look coverage mismatch")
    output = []
    for key in sorted(reference_keys):
        sources = [indexed[replicate][key] for replicate in sorted(expected)]
        record: dict[str, Any] = {column: sources[0].get(column, "") for column in META_COLUMNS}
        record["look"] = int(sources[0]["look"])
        record["group_id"] = int(sources[0]["group_id"])
        record["seed"] = int(sources[0]["seed"])
        for column in ("condition_mode", "condition_looks", "scene_type", "generator_mode"):
            if any(source.get(column, "") != record[column] for source in sources[1:]):
                raise ValueError(f"I4 Screen metadata differs across noise replicates for {key}: {column}")
        if any(int(source["seed"]) != record["seed"] for source in sources[1:]):
            raise ValueError(f"I4 Screen seed differs across noise replicates for {key}")
        for metric in metrics:
            values = [_number(source.get(metric)) for source in sources]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"I4 Screen metric applicability differs across noise replicates for {key}: {metric}")
            else:
                record[metric] = mean(float(value) for value in values if value is not None)
        record["noise_replicates_averaged"] = expected_replicates
        record["selection_or_model_choice"] = True
        record["test_set_accessed"] = False
        record["test_set_used"] = False
        output.append(record)
    return output


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty results: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_mean_ci(values: list[float], *, seed: int, resamples: int) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("bootstrap group values must be finite and non-empty")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    return float(array.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _bootstrap_rows(group_rows: list[dict[str, Any]], *, seed: int, resamples: int) -> list[dict[str, Any]]:
    rows = []
    for comparison_index, (candidate, baseline, mechanism) in enumerate(COMPARISONS):
        for look in (1, 2, 3, 4, 6, 8):
            candidate_rows = {(int(row["group_id"])): row for row in group_rows if row["model_id"] == candidate and int(row["look"]) == look}
            baseline_rows = {(int(row["group_id"])): row for row in group_rows if row["model_id"] == baseline and int(row["look"]) == look}
            shared = sorted(set(candidate_rows) & set(baseline_rows))
            for metric_index, metric in enumerate(METRICS):
                pairs = [(baseline_rows[group].get(metric), candidate_rows[group].get(metric)) for group in shared]
                pairs = [(float(base), float(other)) for base, other in pairs if base is not None and other is not None]
                if not pairs:
                    rows.append({"candidate_id": candidate, "baseline_id": baseline, "mechanism": mechanism, "look": look, "metric": metric, "mean_delta": None, "ci95_low": None, "ci95_high": None, "n_groups": 0})
                    continue
                metric_seed = seed + comparison_index * 10000 + look * 100 + metric_index
                stats = paired_group_bootstrap([pair[0] for pair in pairs], [pair[1] for pair in pairs], seed=metric_seed, resamples=resamples)
                rows.append({
                    "candidate_id": candidate, "baseline_id": baseline, "mechanism": mechanism,
                    "look": look, "metric": metric, "delta_definition": "candidate_minus_baseline",
                    "resampling_unit": "paired_base_group_after_three_noise_replicates_averaged",
                    "bootstrap_seed": metric_seed, "bootstrap_resamples": resamples,
                    **stats, "selection_or_model_choice": True, "one_training_seed_per_model": True,
                })
    return rows


def _subgroup_rows(group_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for model_id in sorted({str(row["model_id"]) for row in group_rows}):
        model_rows = [row for row in group_rows if row["model_id"] == model_id]
        for look in (1, 2, 3, 4, 6, 8):
            at_look = [row for row in model_rows if int(row["look"]) == look]
            for axis in ("generator_mode", "scene_type"):
                for stratum in sorted({str(row[axis]) for row in at_look}):
                    subset = [row for row in at_look if str(row[axis]) == stratum]
                    result: dict[str, Any] = {"model_id": model_id, "look": look, "stratification": axis, "stratum": stratum, "n_groups": len(subset)}
                    for metric in METRICS:
                        values = [float(row[metric]) for row in subset if row.get(metric) is not None]
                        result[f"mean_{metric}"] = float(np.mean(values, dtype=np.float64)) if values else None
                    output.append(result)
    return output


def _plot(group_rows: list[dict[str, Any]], path: Path, *, seed: int, resamples: int) -> None:
    colors = {"C0": "#3b5b92", "C1": "#e07a2d", "C2": "#3b8d6e", "C3": "#8f5da6"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, metric, title in ((axes[0], "psnr_db", "PSNR (dB)"), (axes[1], "edge_amplitude_mae", "Edge amplitude MAE")):
        for model_id in ("C0", "C1", "C2", "C3"):
            means, lowers, uppers = [], [], []
            for look_index, look in enumerate((1, 2, 3, 4, 6, 8)):
                values = [float(row[metric]) for row in group_rows if row["model_id"] == model_id and int(row["look"]) == look and row.get(metric) is not None]
                if not values:
                    means.append(float("nan")); lowers.append(float("nan")); uppers.append(float("nan")); continue
                mean_value, low, high = _bootstrap_mean_ci(values, seed=seed + look_index * 10 + ord(model_id[-1]), resamples=resamples)
                means.append(mean_value); lowers.append(low); uppers.append(high)
            x = np.asarray((1, 2, 3, 4, 6, 8), dtype=np.float64)
            axis.plot(x, means, marker="o", label=model_id, color=colors[model_id])
            axis.fill_between(x, lowers, uppers, alpha=0.16, color=colors[model_id])
        axis.set_xlabel("looks L")
        axis.set_ylabel(title)
        axis.set_title(title)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("I4 Screen：三噪声副本组均值及组 bootstrap 95% 区间")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze() -> dict[str, Any]:
    training_protocol = verify_frozen_protocol(TRAIN_PROTOCOL)
    disclosure = json.loads(SESSION_DISCLOSURE.read_text(encoding="utf-8"))
    if disclosure.get("historical_phase_g_or_h_evaluation_text_scanned") is not True or disclosure.get("phase_h_values_used_for_phase_i_model_selection_or_analysis") is not False:
        raise ValueError("session access disclosure must be explicit and consistent")
    protocol_runs = []
    for replicate in (1, 2, 3):
        protocol_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i4_screen_evaluation_rep{replicate:02d}_v1.json"
        protocol = verify_frozen_protocol(protocol_path)
        manifest_path = RUN_ROOT / f"i4_screen_eval_rep{replicate:02d}" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if protocol.get("training_protocol_sha256") != training_protocol["protocol_sha256"] or manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError(f"I4 Screen replicate {replicate} protocol hash mismatch")
        if protocol.get("screen_noise_replicate") != replicate or protocol.get("selection_or_model_choice") is not True:
            raise ValueError(f"I4 Screen replicate {replicate} role disclosure mismatch")
        for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
            if protocol.get(flag) is not False or manifest.get(flag) is not False:
                raise ValueError(f"I4 Screen replicate {replicate} must set {flag}=false for run inputs")
        session_record = protocol.get("session_access_disclosure", {})
        if session_record.get("sha256") != sha256_file(SESSION_DISCLOSURE) or session_record.get("historical_phase_g_or_h_evaluation_text_scanned") is not True:
            raise ValueError("I4 Screen protocol session disclosure mismatch")
        result_path = RUN_ROOT / f"i4_screen_eval_rep{replicate:02d}" / "per_group_metrics.csv"
        if manifest.get("result_sha256", {}).get("per_group_metrics.csv") != sha256_file(result_path):
            raise ValueError(f"I4 Screen replicate {replicate} result hash mismatch")
        protocol_runs.append({"protocol_sha256": protocol["protocol_sha256"], "manifest_sha256": sha256_file(manifest_path), "result_sha256": sha256_file(result_path)})
    rows_by_replicate = {index: _read_csv(RUN_ROOT / f"i4_screen_eval_rep{index:02d}" / "per_group_metrics.csv") for index in (1, 2, 3)}
    group_rows = aggregate_i4_replicates(rows_by_replicate, expected_replicates=3)
    group_ids = sorted({int(row["group_id"]) for row in group_rows})
    if len(group_ids) != 512:
        raise ValueError(f"I4 Screen group count mismatch: {len(group_ids)}")
    bootstrap = training_protocol["comparison_plan"]["bootstrap"]
    paired_rows = _bootstrap_rows(group_rows, seed=int(bootstrap["seed"]), resamples=int(bootstrap["resamples"]))
    subgroups = _subgroup_rows(group_rows)
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    _write_csv(OUTPUT_DIR / "i4_group_metrics_three_replicates.csv", group_rows)
    _write_csv(OUTPUT_DIR / "i4_paired_group_bootstrap.csv", paired_rows)
    _write_csv(OUTPUT_DIR / "i4_subgroup_summary.csv", subgroups)
    _plot(group_rows, OUTPUT_DIR / "i4_psnr_edge_screen.png", seed=int(bootstrap["seed"]), resamples=int(bootstrap["resamples"]))
    manifest = {
        "training_protocol_sha256": training_protocol["protocol_sha256"],
        "evaluation_runs": protocol_runs,
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "session_access_disclosure": {"path": SESSION_DISCLOSURE.relative_to(REPO).as_posix(), "sha256": sha256_file(SESSION_DISCLOSURE), "historical_phase_g_or_h_evaluation_text_scanned": True, "phase_h_values_used_for_phase_i_model_selection": False},
        "screen_group_count": len(group_ids), "noise_replicates_per_group_look": 3,
        "group_metric_rows": len(group_rows), "paired_comparison_rows": len(paired_rows),
        "bootstrap_seed": int(bootstrap["seed"]), "bootstrap_resamples": int(bootstrap["resamples"]),
        "selection_or_model_choice": True, "one_training_seed_per_candidate": True,
        "test_set_accessed": False, "test_set_used": False,
        "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "outputs_sha256": {name: sha256_file(OUTPUT_DIR / name) for name in ("i4_group_metrics_three_replicates.csv", "i4_paired_group_bootstrap.csv", "i4_subgroup_summary.csv", "i4_psnr_edge_screen.png")},
    }
    (OUTPUT_DIR / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(analyze(), ensure_ascii=False, sort_keys=True))
