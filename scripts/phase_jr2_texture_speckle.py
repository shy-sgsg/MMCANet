"""JR2：地物纹理与乘性散斑方差分离的受控模拟。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from phase_j_statistics import gamma_speckle


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr2_texture_speckle_decomposition_v1_20261204.json"
DEFAULT_OUTPUT = ROOT / "experiments/phase_jr2_texture_speckle_20261204_v1"
EPS = 1e-12


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def theoretical_noise_variance(looks: int, periods: int, temporal_rho: float) -> float:
    if isinstance(looks, bool) or looks < 1 or isinstance(periods, bool) or periods < 1:
        raise ValueError("looks 与 periods 必须为正整数")
    if not np.isfinite(temporal_rho) or not 0 <= temporal_rho < 1:
        raise ValueError("temporal_rho 必须属于 [0,1)")
    covariance_sum = sum((periods - lag) * temporal_rho**lag for lag in range(1, periods))
    return float((periods + 2.0 * covariance_sum) / (looks * periods**2))


def theoretical_spatial_enl(texture_cv: float, noise_variance: float) -> float:
    if not np.isfinite(texture_cv) or texture_cv < 0 or not np.isfinite(noise_variance) or noise_variance < 0:
        raise ValueError("CV 与噪声方差必须为非负有限数")
    return float(1.0 / max(EPS, texture_cv**2 + (1.0 + texture_cv**2) * noise_variance))


def texture_field(
    shape: tuple[int, int],
    cv: float,
    rng: np.random.Generator,
    *,
    smooth_sigma: float = 2.0,
) -> np.ndarray:
    if len(shape) != 2 or min(shape) < 8:
        raise ValueError("texture shape 必須至少為 8x8")
    if not np.isfinite(cv) or cv < 0 or not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError("texture CV/smooth_sigma 無效")
    if cv == 0:
        return np.ones(shape, dtype=np.float64)
    latent = rng.standard_normal(shape, dtype=np.float64)
    if smooth_sigma:
        latent = gaussian_filter(latent, sigma=smooth_sigma, mode="reflect")
    latent = (latent - float(latent.mean())) / max(float(latent.std()), EPS)
    log_variance = math.log1p(cv * cv)
    field = np.exp(math.sqrt(log_variance) * latent - 0.5 * log_variance)
    field /= float(field.mean())
    return field.astype(np.float64, copy=False)


def estimate_s0(single_image: np.ndarray) -> float:
    image = np.asarray(single_image, dtype=np.float64)
    if image.ndim != 2 or not np.isfinite(image).all() or float(image.mean()) <= 0:
        raise ValueError("S0 需要正均值、有限二维图像")
    return float(image.var() / image.mean() ** 2)


def estimate_s1(date_pair: np.ndarray, truth: np.ndarray) -> float:
    pair = np.asarray(date_pair, dtype=np.float64)
    target = np.asarray(truth, dtype=np.float64)
    if pair.shape != (2, *target.shape) or target.ndim != 2 or np.any(target <= 0):
        raise ValueError("S1 需要 [2,H,W] 日期对和同形正真值")
    normalized_difference = (pair[0] - pair[1]) / target
    return float(0.5 * np.mean(normalized_difference**2))


def estimate_s2(reference_a: np.ndarray, reference_b: np.ndarray, truth: np.ndarray) -> float:
    left, right, target = map(lambda value: np.asarray(value, dtype=np.float64), (reference_a, reference_b, truth))
    if left.shape != target.shape or right.shape != target.shape or target.ndim != 2 or np.any(target <= 0):
        raise ValueError("S2 需要同形二维参考和正真值")
    return float(0.5 * np.mean(((left - right) / target) ** 2))


def estimate_s3(observations: np.ndarray, truth: np.ndarray) -> float:
    series, target = np.asarray(observations, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if series.ndim != 3 or series.shape[1:] != target.shape or series.shape[0] < 2 or np.any(target <= 0):
        raise ValueError("S3 需要至少两期 [T,H,W] 观测与同形正真值")
    normalized = series / target[None]
    return float(np.var(normalized, axis=0, ddof=1).mean())


def _spatial_enl(image: np.ndarray) -> float:
    image = np.asarray(image, dtype=np.float64)
    variance = float(image.var())
    return float(image.mean() ** 2 / max(variance, EPS))


def _highpass(image: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    value = np.asarray(image, dtype=np.float64)
    return value - gaussian_filter(value, sigma=sigma, mode="reflect")


def _high_frequency_slope(estimate: np.ndarray, truth: np.ndarray) -> tuple[float | None, float | None]:
    high_est, high_truth = _highpass(estimate), _highpass(truth)
    denominator = float(np.mean(high_truth**2))
    if denominator <= EPS:
        return None, None
    slope = float(np.mean(high_est * high_truth) / denominator)
    error_energy = float(np.mean((high_est - high_truth) ** 2))
    return slope, error_energy


def _edge_width(image: np.ndarray) -> float | None:
    value = np.asarray(image, dtype=np.float64)
    profile = value.mean(axis=0)
    edge_index = profile.size // 2
    left = float(np.median(profile[: max(2, edge_index // 2)]))
    right = float(np.median(profile[min(profile.size - 1, edge_index + edge_index // 2) :]))
    if right <= left + EPS:
        return None
    crossings: list[float] = []
    for fraction in (0.1, 0.9):
        threshold = left + fraction * (right - left)
        candidates = np.flatnonzero(profile >= threshold)
        candidates = candidates[candidates >= edge_index - profile.size // 4]
        candidates = candidates[candidates <= edge_index + profile.size // 4]
        if candidates.size == 0:
            return None
        index = int(candidates[0])
        if index == 0 or profile[index] == profile[index - 1]:
            crossings.append(float(index))
        else:
            ratio = (threshold - profile[index - 1]) / (profile[index] - profile[index - 1])
            crossings.append(float(index - 1 + ratio))
    return float(max(0.0, crossings[1] - crossings[0]))


def _s2_bias_stress(reference_a: np.ndarray, reference_b: np.ndarray, truth: np.ndarray) -> tuple[float, float, float, float]:
    common_bias = 0.02 * truth
    common_estimate = estimate_s2(reference_a + common_bias, reference_b + common_bias, truth)
    time_changed_b = reference_b * 1.10
    time_change_estimate = estimate_s2(reference_a, time_changed_b, truth)
    common_true_mse = float(np.mean(((reference_a + common_bias) / truth - 1.0) ** 2))
    time_change_true_mse = float(np.mean(((time_changed_b / truth) - 1.0) ** 2))
    return common_estimate, common_true_mse, time_change_estimate, time_change_true_mse


def simulate_condition(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    config = protocol["simulation"]
    height, width = map(int, config["image_shape"])
    replicates = int(config["replicates_per_condition"])
    cv_values = [float(value) for value in config["texture_cv"]]
    look_values = [int(value) for value in config["looks"]]
    period_values = [int(value) for value in config["reference_periods"]]
    max_period = max(period_values)
    time_count = 2 * max_period
    base = int(config["seed_base"])
    rows: list[dict[str, Any]] = []
    edge_truth = np.full((height, width), 0.2, dtype=np.float64)
    edge_truth[:, width // 2 :] = 1.0
    for condition_index, condition in enumerate(config["speckle_conditions"]):
        rho = float(condition["temporal_power_correlation"])
        spatial_sigma = float(condition["spatial_sigma_pixels"])
        for looks in look_values:
            marginal_noise_var = 1.0 / looks
            for replicate in range(replicates):
                seed = base + condition_index * 10_000_000 + looks * 100_000 + replicate
                rng = np.random.default_rng(seed)
                noise = gamma_speckle(
                    looks,
                    (time_count, height, width),
                    rng,
                    spatial_sigma=spatial_sigma,
                    temporal_power_correlation=rho,
                    day_numbers=np.arange(time_count, dtype=np.float64),
                )
                independent_a = gamma_speckle(
                    looks,
                    (max_period, height, width),
                    rng,
                    spatial_sigma=spatial_sigma,
                )
                independent_b = gamma_speckle(
                    looks,
                    (max_period, height, width),
                    rng,
                    spatial_sigma=spatial_sigma,
                )
                edge_series = edge_truth[None] * noise
                for cv_index, configured_cv in enumerate(cv_values):
                    texture_rng = np.random.default_rng(seed + (cv_index + 1) * 1_000_003)
                    truth = texture_field((height, width), configured_cv, texture_rng, smooth_sigma=2.0)
                    observed = truth[None] * noise
                    s0 = estimate_s0(observed[0])
                    s1 = estimate_s1(observed[:2], truth)
                    s3 = estimate_s3(observed, truth)
                    realized_cv = float(truth.std() / truth.mean())
                    single_noise_var = float(np.var(noise[0]))
                    single_enl = _spatial_enl(observed[0])
                    for periods in period_values:
                        reference_noise = noise[:periods].mean(axis=0, dtype=np.float64)
                        reference = truth * reference_noise
                        ref_a_noise = independent_a[:periods].mean(axis=0, dtype=np.float64)
                        ref_b_noise = independent_b[:periods].mean(axis=0, dtype=np.float64)
                        reference_a = truth * ref_a_noise
                        reference_b = truth * ref_b_noise
                        correlated_a = truth * noise[:periods].mean(axis=0, dtype=np.float64)
                        correlated_b = truth * noise[periods : 2 * periods].mean(axis=0, dtype=np.float64)
                        s2_independent = estimate_s2(reference_a, reference_b, truth)
                        s2_correlated = estimate_s2(correlated_a, correlated_b, truth)
                        s2_common_bias, common_bias_true_mse, s2_time_change, time_change_true_mse = _s2_bias_stress(
                            correlated_a, correlated_b, truth
                        )
                        theoretical_vn = theoretical_noise_variance(looks, periods, rho)
                        independent_reference_vn = marginal_noise_var / periods
                        theoretical_enl_one = theoretical_spatial_enl(configured_cv, marginal_noise_var)
                        theoretical_enl_n = theoretical_spatial_enl(configured_cv, theoretical_vn)
                        measured_enl = _spatial_enl(reference)
                        edge_reference = edge_series[:periods].mean(axis=0, dtype=np.float64)
                        hf_slope, hf_error = _high_frequency_slope(reference, truth)
                        rows.append({
                            "condition": str(condition["name"]),
                            "temporal_power_correlation": rho,
                            "spatial_sigma_pixels": spatial_sigma,
                            "replicate": replicate,
                            "seed": seed,
                            "texture_cv_configured": configured_cv,
                            "texture_cv_realized": realized_cv,
                            "looks": looks,
                            "reference_periods": periods,
                            "marginal_speckle_variance_theory": marginal_noise_var,
                            "reference_noise_variance_theory": theoretical_vn,
                            "reference_noise_variance_measured": float(np.var(reference_noise)),
                            "speckle_variance_reduction": float(np.var(reference_noise) / max(single_noise_var, EPS)),
                            "reference_noise_mse_measured": float(np.mean((reference_noise - 1.0) ** 2)),
                            "theoretical_enl_one_period": theoretical_enl_one,
                            "theoretical_enl_reference": theoretical_enl_n,
                            "theoretical_enl_gain": theoretical_enl_n / theoretical_enl_one,
                            "measured_enl_one_period": single_enl,
                            "measured_enl_reference": measured_enl,
                            "measured_enl_gain": measured_enl / max(single_enl, EPS),
                            "S0_single_image_spatial_cv2": s0,
                            "S1_pair_difference": s1,
                            "S1_bias_vs_marginal_variance": s1 - marginal_noise_var,
                            "S2_independent_double_reference": s2_independent,
                            "S2_independent_reference_variance_theory": independent_reference_vn,
                            "S2_independent_bias_vs_reference_variance": s2_independent - independent_reference_vn,
                            "S2_correlated_double_reference": s2_correlated,
                            "S2_correlated_bias_vs_reference_variance": s2_correlated - theoretical_vn,
                            "S2_common_bias_estimate": s2_common_bias,
                            "S2_common_bias_true_reference_mse": common_bias_true_mse,
                            "S2_common_bias_underestimate_vs_reference_mse": s2_common_bias - common_bias_true_mse,
                            "S2_time_change_estimate": s2_time_change,
                            "S2_time_change_reference_mse": time_change_true_mse,
                            "S2_time_change_bias_vs_reference_mse": s2_time_change - time_change_true_mse,
                            "S3_truth_normalized_temporal_variance": s3,
                            "S3_bias_vs_marginal_variance": s3 - marginal_noise_var,
                            "edge_width_10_90_pixels": _edge_width(edge_reference),
                            "high_frequency_texture_retention_slope": hf_slope,
                            "high_frequency_error_energy": hf_error,
                            "radiometric_bias_reference": float(reference.mean() / truth.mean() - 1.0),
                            "radiometric_bias_edge_reference": float(edge_reference.mean() / edge_truth.mean() - 1.0),
                        })
    return rows


def _write_heatmaps(rows: list[dict[str, Any]], output_root: Path, protocol: dict[str, Any]) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    cv_values = [float(value) for value in protocol["simulation"]["texture_cv"]]
    period_values = [int(value) for value in protocol["simulation"]["reference_periods"]]
    conditions = [str(value["name"]) for value in protocol["simulation"]["speckle_conditions"]]
    looks_values = [int(value) for value in protocol["simulation"]["looks"]]
    definitions = [
        ("theoretical_enl_gain", "理论空间 ENL 增益", "jr2_theoretical_enl_gain_heatmap.png"),
        ("measured_enl_gain", "实测空间 ENL 增益", "jr2_measured_enl_gain_heatmap.png"),
        ("speckle_variance_reduction", "真实 speckle 方差比例", "jr2_true_speckle_variance_heatmap.png"),
    ]
    output_names: list[str] = []
    for metric, title, filename in definitions:
        fig, axes = plt.subplots(len(conditions), len(looks_values), figsize=(18, 13), constrained_layout=True)
        values_by_key: dict[tuple[str, int, float, int], list[float]] = {}
        for row in rows:
            key = (row["condition"], int(row["looks"]), float(row["texture_cv_configured"]), int(row["reference_periods"]))
            value = float(row[metric])
            if math.isfinite(value):
                values_by_key.setdefault(key, []).append(value)
        max_value = max((float(np.mean(values)) for values in values_by_key.values()), default=1.0)
        for row_index, condition in enumerate(conditions):
            for col_index, looks in enumerate(looks_values):
                matrix = np.full((len(cv_values), len(period_values)), np.nan, dtype=np.float64)
                for i, cv in enumerate(cv_values):
                    for j, periods in enumerate(period_values):
                        observations = values_by_key.get((condition, looks, cv, periods), [])
                        if observations:
                            matrix[i, j] = float(np.mean(observations))
                axis = axes[row_index, col_index]
                image = axis.imshow(matrix, aspect="auto", origin="lower", vmin=0.0, vmax=max_value, cmap="viridis")
                axis.set_title(f"{condition}; L={looks}", fontsize=8)
                if row_index == len(conditions) - 1:
                    axis.set_xticks(range(len(period_values)), period_values, fontsize=7)
                    axis.set_xlabel("参考期数 n", fontsize=7)
                else:
                    axis.set_xticks([])
                if col_index == 0:
                    axis.set_yticks(range(len(cv_values)), [f"{value:g}" for value in cv_values], fontsize=7)
                    axis.set_ylabel("纹理 CV c", fontsize=7)
                else:
                    axis.set_yticks([])
        fig.suptitle(title)
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.7, label=metric)
        destination = output_root / filename
        fig.savefig(destination, dpi=180)
        plt.close(fig)
        output_names.append(filename)
    return output_names


def run(output_root: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "PHASE-JR2-TEXTURE-SPECKLE-DECOMPOSITION-V1":
        raise ValueError("JR2 protocol ID mismatch")
    output_root = Path(output_root)
    if not output_root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JR2 结果必须保存在 JDSR 工作区内")
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows = simulate_condition(protocol)
    csv_path = output_root / "jr2_texture_speckle_metrics.csv"
    fieldnames = list(rows[0]) if rows else []
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    figures = _write_heatmaps(rows, output_root, protocol)
    elapsed = time.perf_counter() - started
    grouped: dict[str, dict[str, Any]] = {}
    for condition in protocol["simulation"]["speckle_conditions"]:
        selected = [row for row in rows if row["condition"] == condition["name"]]
        grouped[condition["name"]] = {
            "rows": len(selected),
            "mean_abs_S2_independent_bias": float(np.mean([abs(row["S2_independent_bias_vs_reference_variance"]) for row in selected])),
            "mean_abs_S2_correlated_bias": float(np.mean([abs(row["S2_correlated_bias_vs_reference_variance"]) for row in selected])),
            "mean_abs_S1_bias": float(np.mean([abs(row["S1_bias_vs_marginal_variance"]) for row in selected])),
            "mean_abs_S3_bias": float(np.mean([abs(row["S3_bias_vs_marginal_variance"]) for row in selected])),
        }
    summary = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "source_sha256": _sha256(Path(__file__)),
        "rows": len(rows),
        "condition_summary": grouped,
        "outputs": [csv_path.name, *figures],
        "elapsed_seconds": elapsed,
        "real_data_accessed": False,
        "S23E015_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    summary_path = output_root / "jr2_texture_speckle_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": summary["protocol_sha256"],
        "source_sha256": summary["source_sha256"],
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "output_files": {path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)} for path in sorted(output_root.iterdir()) if path.is_file()},
        "row_count": len(rows),
        "elapsed_seconds": elapsed,
        "real_data_accessed": False,
        "S23E015_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    (output_root / "jr2_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JR2 地物纹理与散斑方差分解模拟")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    summary = run(args.output_root)
    print(f"JR2 模拟完成：{summary['rows']} 条记录，耗时 {summary['elapsed_seconds']:.1f} 秒。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
