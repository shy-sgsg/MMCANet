"""Deterministic Phase J temporal-change simulations."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import shift as image_shift

from phase_j_statistics import (
    calibration_cutoff,
    clopper_pearson_interval,
    cross_reference_error,
    gamma_speckle,
    m3_robust_region_trend,
    parse_day_numbers,
    scene_statistics,
)


def latent_intensity(shape: tuple[int, int], kind: str, rng: np.random.Generator) -> np.ndarray:
    """Create a known positive intensity map with controlled spatial structure."""
    height, width = shape
    if height < 16 or width < 16:
        raise ValueError("simulation images must be at least 16x16")
    if kind == "uniform":
        result = np.ones(shape, dtype=np.float32)
    elif kind == "heterogeneous":
        result = np.empty(shape, dtype=np.float32)
        result[: height // 2, : width // 2] = 0.05
        result[: height // 2, width // 2 :] = 0.25
        result[height // 2 :, : width // 2] = 0.8
        result[height // 2 :, width // 2 :] = 2.0
        row = int(rng.integers(height // 4, 3 * height // 4))
        result[max(0, row - 1) : min(height, row + 1), :] *= 1.2
    elif kind == "low_intensity":
        result = np.full(shape, 0.02, dtype=np.float32)
        result[:, width // 2 :] = 0.05
    elif kind == "bright_structures":
        result = np.full(shape, 0.2, dtype=np.float32)
        result[height // 2, :] = 2.0
        for _ in range(8):
            row = int(rng.integers(2, height - 2))
            col = int(rng.integers(2, width - 2))
            result[row - 1 : row + 2, col - 1 : col + 2] = 8.0
    else:
        raise ValueError(f"unknown latent scene kind: {kind}")
    return result


def _apply_registration_drift(
    image: np.ndarray,
    offset_pixels: float,
    frame_fraction: float,
    sign: float,
) -> tuple[np.ndarray, np.ndarray]:
    offset = sign * offset_pixels * frame_fraction
    shifted = image_shift(image, shift=(offset, offset), order=1, mode="constant", cval=np.nan, prefilter=False)
    height, width = image.shape
    rows, cols = np.indices(image.shape, dtype=np.float32)
    source_rows = rows - offset
    source_cols = cols - offset
    valid = (source_rows >= 0) & (source_rows <= height - 1) & (source_cols >= 0) & (source_cols <= width - 1)
    return shifted.astype(np.float32), valid


def simulate_group(
    *,
    dates: Sequence[str] | Sequence[float],
    n_looks: int,
    seed: int,
    scene_kind: str = "uniform",
    change_form: str = "none",
    change_percent: float = 0.0,
    affected_area_fraction: float = 0.25,
    registration_drift_pixels: float = 0.0,
    spatial_sigma: float = 0.0,
    temporal_power_correlation: float = 0.0,
    image_shape: tuple[int, int] = (256, 256),
) -> dict[str, Any]:
    """Generate one independent latent scene and its 12-date speckled observation group."""
    if change_form not in {"none", "step", "linear", "periodic"}:
        raise ValueError("change_form must be none, step, linear, or periodic")
    if not 0.0 <= affected_area_fraction <= 1.0 or change_percent < 0 or registration_drift_pixels < 0:
        raise ValueError("invalid change or registration magnitude")
    rng = np.random.default_rng(seed)
    latent = latent_intensity(image_shape, scene_kind, rng)
    date_numbers = parse_day_numbers(dates)
    if date_numbers.ndim != 1 or len(date_numbers) < 6 or not np.isfinite(date_numbers).all() or np.any(np.diff(date_numbers) <= 0):
        raise ValueError("dates must be at least six increasing numeric day values")
    normalized_time = (date_numbers - date_numbers[0]) / (date_numbers[-1] - date_numbers[0])
    time_count, height, width = len(date_numbers), *image_shape
    clean = np.broadcast_to(latent, (time_count, height, width)).copy()
    change_mask = np.zeros(image_shape, dtype=bool)
    if affected_area_fraction > 0 and change_form != "none" and change_percent > 0:
        side_fraction = np.sqrt(affected_area_fraction)
        patch_height = max(1, min(height, int(round(height * side_fraction))))
        patch_width = max(1, min(width, int(round(width * side_fraction))))
        row_start = (height - patch_height) // 2
        col_start = (width - patch_width) // 2
        change_mask[row_start : row_start + patch_height, col_start : col_start + patch_width] = True
        if change_form == "step":
            factors = np.where(np.arange(time_count) >= 6, 1.0 + change_percent / 100.0, 1.0)
        elif change_form == "linear":
            factors = 1.0 + (change_percent / 100.0) * normalized_time
        else:
            factors = 1.0 + 0.5 * (change_percent / 100.0) * np.sin(4.0 * np.pi * normalized_time)
        clean[:, change_mask] *= factors[:, None]

    valid = np.ones(image_shape, dtype=bool)
    if registration_drift_pixels:
        sign = -1.0 if rng.integers(0, 2) == 0 else 1.0
        shifted_frames = []
        for index, fraction in enumerate(normalized_time):
            shifted, frame_valid = _apply_registration_drift(clean[index], registration_drift_pixels, float(fraction), sign)
            shifted_frames.append(shifted)
            valid &= frame_valid
        clean = np.stack(shifted_frames, axis=0)
        clean[:, ~valid] = np.nan

    speckle = gamma_speckle(
        n_looks=n_looks,
        shape=(time_count, height, width),
        rng=rng,
        spatial_sigma=spatial_sigma,
        temporal_power_correlation=temporal_power_correlation,
        day_numbers=date_numbers,
    )
    observations = clean * speckle
    return {
        "seed": int(seed),
        "dates": date_numbers,
        "latent": latent,
        "clean": clean,
        "speckle": speckle,
        "observations": observations.astype(np.float32),
        "valid_mask": valid,
        "change_mask": change_mask,
        "scene_kind": scene_kind,
        "change_form": change_form,
        "change_percent": float(change_percent),
        "registration_drift_pixels": float(registration_drift_pixels),
    }


def _scene_row(
    condition: str,
    subset: str,
    looks: int,
    seed: int,
    scene: dict[str, Any],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    m0 = metrics["m0"]
    return {
        "condition": condition,
        "subset": subset,
        "looks": looks,
        "seed": seed,
        "scene_kind": scene["scene_kind"],
        "change_form": scene["change_form"],
        "change_percent": scene["change_percent"],
        "registration_drift_pixels": scene["registration_drift_pixels"],
        "m0_median": m0["median"],
        "m0_p95": m0["p95"],
        "m0_maximum": m0["maximum"],
        "m0_legacy_gate_passed": m0["legacy_gate_passed"],
        "m1_statistic": metrics["m1_statistic"],
        "m1_maximum_absolute_effect": metrics["m1_maximum_absolute_effect"],
        "m2_statistic": metrics["m2_statistic"],
        "m3_statistic": metrics["m3_statistic"],
    }


def _evaluate_case(
    condition: str,
    subset: str,
    looks: int,
    seed: int,
    dates: np.ndarray,
    *,
    scene_kind: str = "uniform",
    change_form: str = "none",
    change_percent: float = 0.0,
    affected_area_fraction: float = 0.25,
    registration_drift_pixels: float = 0.0,
    spatial_sigma: float = 0.0,
    temporal_power_correlation: float = 0.0,
    m3_bootstrap_replicates: int = 0,
) -> dict[str, Any]:
    scene = simulate_group(
        dates=dates,
        n_looks=looks,
        seed=seed,
        scene_kind=scene_kind,
        change_form=change_form,
        change_percent=change_percent,
        affected_area_fraction=affected_area_fraction,
        registration_drift_pixels=registration_drift_pixels,
        spatial_sigma=spatial_sigma,
        temporal_power_correlation=temporal_power_correlation,
    )
    metrics = scene_statistics(
        scene["observations"], dates, looks, common_valid=scene["valid_mask"],
        m3_bootstrap_replicates=m3_bootstrap_replicates, m3_seed=seed,
    )
    return {"scene": scene, "metrics": metrics, "row": _scene_row(condition, subset, looks, seed, scene, metrics)}


def _cross_reference_validation(seed: int = 2026120351, trials: int = 500) -> list[dict[str, Any]]:
    """Check when independent cross-reference error estimates known prediction MSE."""
    rng = np.random.default_rng(seed)
    shape = (128, 128)
    truth = rng.uniform(1.0, 2.0, size=shape)
    results: list[dict[str, Any]] = []
    scenarios = {
        "independent_unbiased": {"prediction_bias": 0.05, "reference_bias": 0.0, "shared_sd": 0.0},
        "shared_reference_error": {"prediction_bias": 0.05, "reference_bias": 0.0, "shared_sd": 0.15},
        "both_references_biased": {"prediction_bias": 0.1, "reference_bias": 0.1, "shared_sd": 0.0},
    }
    for name, params in scenarios.items():
        cross_values = []
        mse_values = []
        for _ in range(trials):
            prediction = truth + params["prediction_bias"] + rng.normal(0.0, 0.1, size=shape)
            shared = rng.normal(0.0, params["shared_sd"]) if params["shared_sd"] else 0.0
            reference_a = truth + params["reference_bias"] + shared + rng.normal(0.0, 0.1, size=shape)
            reference_b = truth + params["reference_bias"] + shared + rng.normal(0.0, 0.1, size=shape)
            cross_values.append(cross_reference_error(prediction, reference_a, reference_b))
            mse_values.append(float(np.mean((prediction - truth) ** 2)))
        differences = np.asarray(cross_values) - np.asarray(mse_values)
        standard_error = float(differences.std(ddof=1) / np.sqrt(trials))
        results.append({
            "scenario": name,
            "trials": trials,
            "mean_cross_reference_estimate": float(np.mean(cross_values)),
            "mean_true_mse": float(np.mean(mse_values)),
            "mean_estimator_bias": float(np.mean(differences)),
            "bias_ci95_low": float(np.mean(differences) - 1.96 * standard_error),
            "bias_ci95_high": float(np.mean(differences) + 1.96 * standard_error),
            "estimator_variance": float(np.var(cross_values, ddof=1)),
            "shared_reference_error_sd": params["shared_sd"],
            "reference_bias": params["reference_bias"],
        })
    return results


def render_metric_plot(summary: dict[str, Any], output_path: str | Path) -> None:
    """Render the frozen J0 summary as a Chinese-labeled, publication-readable figure."""
    import matplotlib as mpl
    import matplotlib.font_manager as font_manager
    import matplotlib.pyplot as plt

    cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if cjk_font.exists():
        font_manager.fontManager.addfont(str(cjk_font))
        mpl.rcParams["font.family"] = font_manager.FontProperties(fname=str(cjk_font)).get_name()
    else:
        mpl.rcParams["font.family"] = "DejaVu Sans"
    mpl.rcParams["axes.unicode_minus"] = False
    looks_values = [int(value) for value in summary["primary_by_looks"]]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for method in ("m1", "m2", "m3"):
        fpr_values = [summary["primary_by_looks"][str(looks)]["methods"][method]["false_rejection"]["rate"] for looks in looks_values]
        power_values = [summary["primary_by_looks"][str(looks)]["methods"][method]["step20_detection"]["rate"] for looks in looks_values]
        axes[0].plot(looks_values, fpr_values, marker="o", label=method.upper())
        axes[1].plot(looks_values, power_values, marker="o", label=method.upper())
    axes[0].axhline(0.05, color="black", linestyle="--", linewidth=1)
    axes[0].set_xscale("log", base=2)
    axes[0].set_title("稳定场景误拒绝率（独立留出）")
    axes[0].set_xlabel("等效 looks L")
    axes[0].set_ylabel("场景级误拒绝率")
    axes[1].axhline(0.8, color="black", linestyle="--", linewidth=1)
    axes[1].set_xscale("log", base=2)
    axes[1].set_title("20% 持续变化检出率（独立留出）")
    axes[1].set_xlabel("等效 looks L")
    axes[1].set_ylabel("场景级检出率")
    for axis in axes:
        axis.set_xticks(looks_values, labels=[str(value) for value in looks_values])
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _m3_bootstrap_coverage(dates: np.ndarray, n_per_condition: int = 30) -> list[dict[str, Any]]:
    """Assess preselected-ROI M3 interval coverage on known-stable and known-step series."""
    look_count = 4
    records = []
    for condition, change_form, change_percent in (("stable", "none", 0.0), ("step20", "step", 20.0)):
        covered = 0
        effects = []
        for index in range(n_per_condition):
            seed = 2026120361 + (0 if condition == "stable" else 10000) + index
            scene = simulate_group(
                dates=dates,
                n_looks=look_count,
                seed=seed,
                scene_kind="uniform",
                change_form=change_form,
                change_percent=change_percent,
            )
            crop = (slice(None), slice(112, 144), slice(112, 144))
            estimate = m3_robust_region_trend(
                scene["observations"][crop], dates, roi_size=32, bootstrap_replicates=1000, seed=seed + 1
            )
            truth = m3_robust_region_trend(
                scene["clean"][crop], dates, roi_size=32, bootstrap_replicates=0
            )["signed_effect_at_maximum"]
            covered += int(estimate["interval_low"] <= truth <= estimate["interval_high"])
            effects.append(estimate["signed_effect_at_maximum"])
        low, high = clopper_pearson_interval(covered, n_per_condition)
        records.append({
            "condition": condition,
            "looks": look_count,
            "n_independent_scenes": n_per_condition,
            "coverage": covered / n_per_condition,
            "coverage_one_sided_95_low": low,
            "coverage_one_sided_95_high": high,
            "mean_estimated_effect": float(np.mean(effects)),
            "purpose": "探索性；单一 ROI、单 looks 设置，不作正式 95%覆盖率承诺",
        })
    return records


def _rate_record(successes: int, trials: int) -> dict[str, Any]:
    lower, upper = clopper_pearson_interval(successes, trials)
    return {
        "successes": successes,
        "trials": trials,
        "rate": successes / trials if trials else None,
        "one_sided_95_lower": lower,
        "one_sided_95_upper": upper,
    }


def validate_metric_seed_streams(sampling: dict[str, Any], looks_values: Sequence[int]) -> bool:
    """Fail closed if any J0 calibration, holdout, or stress scene reuses a seed."""
    seeds: dict[str, set[int]] = {"calibration": set(), "null_holdout": set(), "step20_holdout": set(), "stress": set()}
    for looks in looks_values:
        seeds["calibration"].update(
            int(sampling["calibration_seed_base"]) + int(looks) * 1_000_000 + index
            for index in range(int(sampling["primary_null_n_calibration"]))
        )
        seeds["null_holdout"].update(
            int(sampling["holdout_seed_base"]) + int(looks) * 1_000_000 + index
            for index in range(int(sampling["primary_null_n_holdout_per_look"]))
        )
        seeds["step20_holdout"].update(
            int(sampling["holdout_seed_base"]) + 10_000_000 + int(looks) * 1_000_000 + index
            for index in range(int(sampling["primary_20_percent_step_n_holdout_per_look"]))
        )
        for case_index in range(15):
            seeds["stress"].update(
                int(sampling["holdout_seed_base"]) + 500_000_000 + int(looks) * 1_000_000 + case_index * 100 + index
                for index in range(int(sampling["stress_n_holdout_per_stratum_per_look"]))
            )
    names = list(seeds)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            overlap = seeds[left] & seeds[right]
            if overlap:
                raise ValueError(f"J0 seed streams overlap: {left} and {right} reuse {len(overlap)} seeds")
    return True


def run_metric_validation(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Run frozen J0 calibration, held-out, stress, and cross-reference simulations."""
    protocol_path = Path(protocol_path)
    output_dir = Path(output_dir)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    run_manifest_path = output_dir / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    started_at = dt.datetime.fromisoformat(run_manifest["started_at_utc"].replace("Z", "+00:00"))
    deadline = started_at + dt.timedelta(seconds=protocol["resources"]["cpu_network_deadline_seconds"])
    if dt.datetime.now(dt.timezone.utc) >= deadline:
        raise TimeoutError("Phase J CPU+network 墙钟预算已耗尽")

    final_csv = output_dir / "simulation_metrics.csv"
    partial_csv = output_dir / "simulation_metrics.csv.part"
    if final_csv.exists() or partial_csv.exists():
        raise FileExistsError("simulation output already exists; refusing to overwrite")
    fields = [
        "condition", "subset", "looks", "seed", "scene_kind", "change_form", "change_percent",
        "registration_drift_pixels", "m0_median", "m0_p95", "m0_maximum", "m0_legacy_gate_passed",
        "m1_statistic", "m1_maximum_absolute_effect", "m2_statistic", "m3_statistic",
        "threshold_m1", "threshold_m2", "threshold_m3", "m1_rejected", "m2_rejected", "m3_rejected",
        "familywise_rejected", "threshold_source",
    ]
    date_numbers = parse_day_numbers(protocol["historical_boundary"]["dates_utc"])
    looks_values = protocol["data_contract"]["looks"]
    sampling = protocol["sampling"]
    validate_metric_seed_streams(sampling, looks_values)
    m3_bootstrap_replicates = int(protocol["statistics"]["m3"]["bootstrap_replicates"])
    if m3_bootstrap_replicates < 2:
        raise ValueError("J0 M3 studentization requires at least two frozen bootstrap replicates")
    alpha = 0.05 / 3.0
    thresholds: dict[int, dict[str, float]] = {}
    calibration_values: dict[int, dict[str, list[float]]] = {}
    all_rows: list[dict[str, Any]] = []
    total = len(looks_values) * (
        sampling["primary_null_n_calibration"]
        + sampling["primary_null_n_holdout_per_look"]
        + sampling["primary_20_percent_step_n_holdout_per_look"]
        + sampling["stress_n_holdout_per_stratum_per_look"] * 15
    )
    completed = 0
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_j_mplconfig")

    with partial_csv.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        last_flushed = 0

        def flush_pending() -> None:
            nonlocal last_flushed
            if last_flushed < len(all_rows):
                writer.writerows(all_rows[last_flushed:])
                handle.flush()
                last_flushed = len(all_rows)

        def run_case(condition: str, subset: str, looks: int, seed: int, **kwargs: Any) -> dict[str, Any]:
            nonlocal completed
            if dt.datetime.now(dt.timezone.utc) >= deadline:
                raise TimeoutError("Phase J CPU+network 墙钟预算已耗尽；已保留未完成 CSV.part")
            result = _evaluate_case(
                condition, subset, looks, seed, date_numbers,
                m3_bootstrap_replicates=m3_bootstrap_replicates, **kwargs,
            )
            row = result["row"]
            row.update({"threshold_m1": "", "threshold_m2": "", "threshold_m3": "", "m1_rejected": "", "m2_rejected": "", "m3_rejected": "", "familywise_rejected": "", "threshold_source": ""})
            all_rows.append(row)
            completed += 1
            if completed % 25 == 0:
                print(f"J0 已处理 {completed}/{total} 个独立场景", flush=True)
            return result

        # 独立校准流：仅均匀稳定场景，用每个 looks 的场景最大统计量设阈值。
        for looks in looks_values:
            calibration_values[looks] = {"m1": [], "m2": [], "m3": []}
            for index in range(sampling["primary_null_n_calibration"]):
                seed = sampling["calibration_seed_base"] + looks * 1_000_000 + index
                result = run_case("primary_null_calibration", "calibration", looks, seed)
                stats = result["metrics"]
                for method in calibration_values[looks]:
                    calibration_values[looks][method].append(float(stats[f"{method}_statistic"]))
                if completed % 25 == 0:
                    flush_pending()
            thresholds[looks] = {
                method: calibration_cutoff(values, alpha)
                for method, values in calibration_values[looks].items()
            }

        def run_evaluation_case(condition: str, subset: str, looks: int, seed: int, **kwargs: Any) -> dict[str, Any]:
            result = run_case(condition, subset, looks, seed, **kwargs)
            stats = result["metrics"]
            rejected = {method: float(stats[f"{method}_statistic"]) > thresholds[looks][method] for method in thresholds[looks]}
            row = result["row"]
            row.update({
                "threshold_m1": thresholds[looks]["m1"],
                "threshold_m2": thresholds[looks]["m2"],
                "threshold_m3": thresholds[looks]["m3"],
                "m1_rejected": rejected["m1"],
                "m2_rejected": rejected["m2"],
                "m3_rejected": rejected["m3"],
                "familywise_rejected": any(rejected.values()),
                "threshold_source": "independent iid-Gamma null calibration; same looks",
            })
            # Rewrite the just-added row in memory; CSV emission is deferred until the next 25 rows.
            all_rows[-1] = row
            if completed % 25 == 0:
                flush_pending()
            return result

        for looks in looks_values:
            for index in range(sampling["primary_null_n_holdout_per_look"]):
                seed = sampling["holdout_seed_base"] + looks * 1_000_000 + index
                run_evaluation_case("primary_null_holdout", "holdout", looks, seed)
            for index in range(sampling["primary_20_percent_step_n_holdout_per_look"]):
                seed = sampling["holdout_seed_base"] + 10_000_000 + looks * 1_000_000 + index
                run_evaluation_case("primary_step20_holdout", "holdout", looks, seed, change_form="step", change_percent=20)

        stress_cases = [
            ("step10", {"change_form": "step", "change_percent": 10}),
            ("step50", {"change_form": "step", "change_percent": 50}),
            ("linear20", {"change_form": "linear", "change_percent": 20}),
            ("periodic20", {"change_form": "periodic", "change_percent": 20}),
            ("spatial_sigma_0_5", {"spatial_sigma": 0.5}),
            ("spatial_sigma_1", {"spatial_sigma": 1.0}),
            ("spatial_sigma_2", {"spatial_sigma": 2.0}),
            ("temporal_rho_0_3", {"temporal_power_correlation": 0.3}),
            ("temporal_rho_0_6", {"temporal_power_correlation": 0.6}),
            ("spatial_temporal_rho_0_3", {"spatial_sigma": 1.0, "temporal_power_correlation": 0.3}),
            ("heterogeneous_null", {"scene_kind": "heterogeneous"}),
            ("low_intensity_null", {"scene_kind": "low_intensity"}),
            ("registration_0_25", {"scene_kind": "heterogeneous", "registration_drift_pixels": 0.25}),
            ("registration_0_5", {"scene_kind": "heterogeneous", "registration_drift_pixels": 0.5}),
            ("registration_1", {"scene_kind": "heterogeneous", "registration_drift_pixels": 1.0}),
        ]
        for looks in looks_values:
            for case_index, (name, params) in enumerate(stress_cases):
                for index in range(sampling["stress_n_holdout_per_stratum_per_look"]):
                    seed = sampling["holdout_seed_base"] + 500_000_000 + looks * 1_000_000 + case_index * 100 + index
                    run_evaluation_case(name, "stress", looks, seed, **params)

        # Flush remaining rows and promote the complete CSV atomically.
        flush_pending()
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(partial_csv, final_csv)

    # Aggregate only independent holdout scenes; stress rows remain separately identified.
    summary: dict[str, Any] = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": __import__("hashlib").sha256(protocol_path.read_bytes()).hexdigest(),
        "historical_i6r_status_unchanged": "NOT_QUALIFIED_FOR_CPU_PILOT",
        "dates_used": protocol["historical_boundary"]["dates_utc"],
        "independent_scene_count": completed,
        "thresholds_by_looks": {str(k): v for k, v in thresholds.items()},
        "primary_by_looks": {},
        "m0_by_looks": {},
        "stress_by_condition": {},
    }
    for looks in looks_values:
        null_rows = [r for r in all_rows if r["looks"] == looks and r["condition"] == "primary_null_holdout"]
        step_rows = [r for r in all_rows if r["looks"] == looks and r["condition"] == "primary_step20_holdout"]
        false_family = sum(bool(r["familywise_rejected"]) for r in null_rows)
        power_family = sum(bool(r["familywise_rejected"]) for r in step_rows)
        per_method = {}
        for method in ("m1", "m2", "m3"):
            false_count = sum(bool(r[f"{method}_rejected"]) for r in null_rows)
            power_count = sum(bool(r[f"{method}_rejected"]) for r in step_rows)
            fpr = _rate_record(false_count, len(null_rows))
            power = _rate_record(power_count, len(step_rows))
            per_method[method] = {"false_rejection": fpr, "step20_detection": power}
        summary["primary_by_looks"][str(looks)] = {
            "familywise_false_rejection": _rate_record(false_family, len(null_rows)),
            "familywise_step20_detection": _rate_record(power_family, len(step_rows)),
            "methods": per_method,
            "status": "PASS" if _rate_record(false_family, len(null_rows))["one_sided_95_upper"] <= 0.05 and power_family / len(step_rows) >= 0.8 else "UNCERTAIN",
        }
        summary["m0_by_looks"][str(looks)] = {}
        for condition, rows in (("primary_null_holdout", null_rows), ("primary_step20_holdout", step_rows)):
            maxima = np.asarray([r["m0_maximum"] for r in rows], dtype=float)
            summary["m0_by_looks"][str(looks)][condition] = {
                "median_of_scene_maxima": float(np.median(maxima)),
                "p95_of_scene_maxima": float(np.quantile(maxima, 0.95)),
                "maximum_of_scene_maxima": float(np.max(maxima)),
                "legacy_0_1_gate_pass_rate": float(np.mean([r["m0_legacy_gate_passed"] for r in rows])),
            }
    for condition in sorted({r["condition"] for r in all_rows if r["subset"] == "stress"}):
        rows = [r for r in all_rows if r["condition"] == condition]
        summary["stress_by_condition"][condition] = {
            "n_scene_groups": len(rows),
            "m0_legacy_gate_pass_rate": float(np.mean([r["m0_legacy_gate_passed"] for r in rows])),
            "familywise_rejection_rate_using_iid_calibration": float(np.mean([r["familywise_rejected"] for r in rows])),
            "interpretation": "30 groups per looks are exploratory; no stress-stratum threshold claim",
        }
    method_scores = {}
    for method in ("m1", "m2", "m3"):
        fpr_upper = max(summary["primary_by_looks"][str(looks)]["methods"][method]["false_rejection"]["one_sided_95_upper"] for looks in looks_values)
        power_mean = float(np.mean([summary["primary_by_looks"][str(looks)]["methods"][method]["step20_detection"]["rate"] for looks in looks_values]))
        method_scores[method] = {"maximum_fpr_upper95_across_looks": fpr_upper, "mean_step20_power_across_looks": power_mean}
    eligible = [name for name, result in method_scores.items() if result["maximum_fpr_upper95_across_looks"] <= 0.05 and result["mean_step20_power_across_looks"] >= 0.8]
    summary["method_scores"] = method_scores
    summary["best_method"] = max(eligible or list(method_scores), key=lambda name: method_scores[name]["mean_step20_power_across_looks"])
    summary["best_method_status"] = "PASS" if eligible else "UNCERTAIN"
    summary["m3_bootstrap_coverage"] = _m3_bootstrap_coverage(date_numbers, n_per_condition=30)
    cross_reference_rows = _cross_reference_validation()
    summary["cross_reference_validation"] = cross_reference_rows

    summary_path = output_dir / "metric_validation_summary.json"
    tmp_summary = summary_path.with_suffix(".json.part")
    tmp_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_summary, summary_path)
    with (output_dir / "cross_reference_simulation.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cross_reference_rows[0]))
        writer.writeheader()
        writer.writerows(cross_reference_rows)

    render_metric_plot(summary, output_dir / "metric_validation_curves.png")

    run_manifest["j0_status"] = "complete"
    run_manifest["j0_completed_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    run_manifest["j0_primary_best_method"] = summary["best_method"]
    run_manifest["j0_primary_method_status"] = summary["best_method_status"]
    tmp_manifest = run_manifest_path.with_suffix(".json.part")
    tmp_manifest.write_text(json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, run_manifest_path)
    print(f"J0 完成：场景组={completed}，候选方法={summary['best_method']}，状态={summary['best_method_status']}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Phase J 预注册 SAR 时序资格模拟")
    parser.add_argument("--protocol", help="冻结的 J0 JSON 协议路径")
    parser.add_argument("--output-dir", help="本次唯一实验输出目录")
    parser.add_argument("--plot-summary", help="只根据已有 summary JSON 重绘图表")
    parser.add_argument("--plot-output", help="重绘图表输出路径")
    args = parser.parse_args(argv)
    if args.plot_summary:
        if not args.plot_output:
            parser.error("--plot-summary 需要同时提供 --plot-output")
        os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_j_mplconfig")
        render_metric_plot(json.loads(Path(args.plot_summary).read_text(encoding="utf-8")), args.plot_output)
        return 0
    if not args.protocol or not args.output_dir:
        parser.error("完整模拟需要提供 --protocol 和 --output-dir")
    run_metric_validation(args.protocol, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
