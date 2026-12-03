"""Phase J synthetic SAR statistics and reference diagnostics."""

from __future__ import annotations

import datetime as dt
from itertools import combinations
from typing import Any, Sequence

import numpy as np
from scipy.stats import beta

EPS = 1e-12


def parse_day_numbers(dates: Sequence[str] | Sequence[float]) -> np.ndarray:
    """Convert ISO timestamps or numeric dates to increasing days from the first date."""
    if len(dates) < 2:
        raise ValueError("at least two dates are required")
    if isinstance(dates[0], (int, float, np.integer, np.floating)):
        values = np.asarray(dates, dtype=np.float64)
    else:
        parsed = []
        for value in dates:
            stamp = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=dt.timezone.utc)
            parsed.append(stamp.astimezone(dt.timezone.utc).timestamp() / 86400.0)
        values = np.asarray(parsed, dtype=np.float64)
    values = values - values[0]
    if values.ndim != 1 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError("dates must be finite and strictly increasing")
    return values


def _validate_series(values: np.ndarray, day_numbers: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    series = np.asarray(values, dtype=np.float64)
    days = np.asarray(day_numbers, dtype=np.float64)
    if series.ndim != 3 or days.shape != (series.shape[0],):
        raise ValueError("values must have shape [time, height, width] and match dates")
    if series.shape[0] < 6 or not np.isfinite(days).all() or np.any(np.diff(days) <= 0):
        raise ValueError("at least six increasing finite dates are required")
    if np.any(series[np.isfinite(series)] < 0):
        raise ValueError("linear intensity cannot be negative")
    return series, days


def gamma_speckle(
    n_looks: int,
    shape: tuple[int, int, int],
    rng: np.random.Generator,
    *,
    spatial_sigma: float = 0.0,
    temporal_power_correlation: float = 0.0,
    day_numbers: Sequence[float] | None = None,
) -> np.ndarray:
    """Generate unit-mean Gamma speckle, optionally correlated through complex looks."""
    if not isinstance(n_looks, int) or n_looks < 1:
        raise ValueError("n_looks must be a positive integer")
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("shape must be [time, height, width]")
    if spatial_sigma < 0 or not 0 <= temporal_power_correlation < 1:
        raise ValueError("invalid spatial or temporal correlation setting")
    time_count, height, width = shape
    if spatial_sigma == 0.0 and temporal_power_correlation == 0.0:
        return rng.gamma(shape=n_looks, scale=1.0 / n_looks, size=shape).astype(np.float32)

    days = np.arange(time_count, dtype=np.float64) if day_numbers is None else parse_day_numbers(day_numbers)
    if days.shape != (time_count,):
        raise ValueError("day_numbers must match the time dimension")
    gaps = np.diff(days) / float(np.median(np.diff(days)))
    temporal_phi = np.sqrt(temporal_power_correlation) ** gaps
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    if spatial_sigma:
        filt = np.exp(-2.0 * np.pi**2 * spatial_sigma**2 * (fy**2 + fx**2))
        norm = float(np.sqrt(np.mean(filt**2)))
    else:
        filt = np.ones((height, width), dtype=np.float64)
        norm = 1.0

    power = np.zeros(shape, dtype=np.float32)
    for _ in range(n_looks):
        real = rng.standard_normal(shape, dtype=np.float32)
        imag = rng.standard_normal(shape, dtype=np.float32)
        look = (real + 1j * imag) * np.float32(1.0 / np.sqrt(2.0))
        if spatial_sigma:
            look = np.fft.ifft2(np.fft.fft2(look, axes=(-2, -1)) * filt, axes=(-2, -1)).astype(np.complex64) / norm
        if temporal_power_correlation:
            for time_index, phi in enumerate(temporal_phi, start=1):
                look[time_index] = np.complex64(phi) * look[time_index - 1] + np.complex64(np.sqrt(1.0 - phi**2)) * look[time_index]
        power += (look.real**2 + look.imag**2).astype(np.float32)
    return power / np.float32(n_looks)


def m0_pixel_trend_summary(
    values: np.ndarray,
    day_numbers: Sequence[float],
    common_valid: np.ndarray | None = None,
    *,
    threshold: float = 0.1,
) -> dict[str, Any]:
    """Reproduce the historical maximum absolute pixelwise linear trend statistic."""
    series, days = _validate_series(values, day_numbers)
    valid = np.isfinite(series).all(axis=0)
    if common_valid is not None:
        mask = np.asarray(common_valid, dtype=bool)
        if mask.shape != series.shape[1:]:
            raise ValueError("common_valid shape must match the image grid")
        valid &= mask
    if not valid.any():
        raise ValueError("no common-valid pixels")
    centered = days - days.mean()
    slope = np.tensordot(centered, np.where(np.isfinite(series), series, 0.0), axes=(0, 0)) / np.dot(centered, centered)
    temporal_mean = np.zeros(series.shape[1:], dtype=np.float64)
    temporal_mean[valid] = np.mean(series[:, valid], axis=0)
    fraction = np.abs(slope * (days[-1] - days[0])) / np.maximum(np.abs(temporal_mean), EPS)
    data = fraction[valid]
    maximum = float(np.max(data))
    return {
        "median": float(np.median(data)),
        "p95": float(np.quantile(data, 0.95)),
        "maximum": maximum,
        "fraction_pixels_le_threshold": float(np.mean(data <= threshold)),
        "legacy_gate_passed": bool(maximum <= threshold),
        "fraction_maximum_le_threshold": float(maximum <= threshold),
        "valid_pixel_count": int(data.size),
    }


def _roi_time_means(values: np.ndarray, roi_size: int, common_valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    series = np.asarray(values, dtype=np.float64)
    time_count, height, width = series.shape
    if roi_size <= 0 or height % roi_size or width % roi_size:
        raise ValueError("image dimensions must be divisible by roi_size")
    valid = np.isfinite(series).all(axis=0)
    if common_valid is not None:
        mask = np.asarray(common_valid, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError("common_valid shape must match the image grid")
        valid &= mask
    rows, cols = height // roi_size, width // roi_size
    block_values = np.where(valid[None, :, :], series, np.nan).reshape(
        time_count, rows, roi_size, cols, roi_size
    )
    means = np.nanmean(block_values, axis=(2, 4)).reshape(time_count, -1)
    support = valid.reshape(rows, roi_size, cols, roi_size).mean(axis=(1, 3)).ravel()
    return means, support


def _relative_linear_effect(series: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = days - days.mean()
    denom = float(np.dot(centered, centered))
    slopes = centered @ series / denom
    means = np.mean(series, axis=0)
    effects = slopes * (days[-1] - days[0]) / np.maximum(np.abs(means), EPS)
    residuals = series - (means[None, :] + centered[:, None] * slopes[None, :])
    return effects, slopes, residuals


def _hac_slope_se(residuals: np.ndarray, centered_days: np.ndarray, lag: int = 2) -> np.ndarray:
    time_count = residuals.shape[0]
    denom = float(np.dot(centered_days, centered_days))
    score = centered_days[:, None] * residuals
    meat = np.sum(score**2, axis=0)
    for lag_index in range(1, min(lag, time_count - 1) + 1):
        weight = 1.0 - lag_index / (lag + 1.0)
        cross = np.sum(score[lag_index:] * score[:-lag_index], axis=0)
        meat += 2.0 * weight * cross
    correction = time_count / (time_count - 2.0)
    return np.sqrt(np.maximum(meat * correction, 0.0)) / denom


def m1_region_trend(
    values: np.ndarray,
    day_numbers: Sequence[float],
    roi_size: int,
    common_valid: np.ndarray | None = None,
    *,
    minimum_valid_fraction: float = 0.9,
) -> dict[str, Any]:
    """Estimate region-mean full-span relative trend with a lag-2 HAC interval."""
    series, days = _validate_series(values, day_numbers)
    means, support = _roi_time_means(series, roi_size, common_valid)
    included = (support >= minimum_valid_fraction) & np.isfinite(means).all(axis=0)
    means = means[:, included]
    if means.shape[1] == 0:
        raise ValueError("no ROI meets the minimum valid-pixel fraction")
    effects, slopes, residuals = _relative_linear_effect(means, days)
    se_slopes = _hac_slope_se(residuals, days - days.mean(), lag=2)
    se_effects = se_slopes * (days[-1] - days[0]) / np.maximum(np.abs(means.mean(axis=0)), EPS)
    lower, upper = effects - 1.96 * se_effects, effects + 1.96 * se_effects
    index = int(np.argmax(np.abs(effects)))
    return {
        "maximum_absolute_effect": float(abs(effects[index])),
        "maximum_studentized_statistic": float(np.max(np.abs(effects) / np.maximum(np.abs(se_effects), EPS))),
        "signed_effect_at_maximum": float(effects[index]),
        "interval_low_at_maximum": float(lower[index]),
        "interval_high_at_maximum": float(upper[index]),
        "n_rois": int(means.shape[1]),
        "effects": effects,
        "intervals": np.column_stack((lower, upper)),
    }


def m2_gamma_lrt(
    values: np.ndarray,
    n_looks: int,
    roi_size: int,
    common_valid: np.ndarray | None = None,
    *,
    minimum_valid_fraction: float = 0.9,
) -> dict[str, Any]:
    """Compute the maximum Gamma intensity likelihood ratio over one-change alternatives."""
    series = np.asarray(values, dtype=np.float64)
    if series.ndim != 3 or series.shape[0] < 6 or n_looks < 1:
        raise ValueError("expected [time,height,width] and at least six dates")
    means, support = _roi_time_means(series, roi_size, common_valid)
    included = (support >= minimum_valid_fraction) & np.isfinite(means).all(axis=0)
    means = np.maximum(means[:, included], EPS)
    if means.shape[1] == 0:
        raise ValueError("no ROI meets the minimum valid-pixel fraction")
    time_count = means.shape[0]
    pixel_count = roi_size**2
    null_mean = means.mean(axis=0)
    best_value = -np.inf
    best_change = None
    best_roi = None
    for change in range(3, time_count - 2):
        left_mean = means[:change].mean(axis=0)
        right_mean = means[change:].mean(axis=0)
        lrt = n_looks * pixel_count * (
            time_count * np.log(null_mean)
            - change * np.log(left_mean)
            - (time_count - change) * np.log(right_mean)
        )
        index = int(np.argmax(lrt))
        if float(lrt[index]) > best_value:
            best_value = float(lrt[index])
            best_change = change
            best_roi = index
    return {
        "maximum_likelihood_ratio": max(0.0, float(best_value)),
        "change_point_index": int(best_change),
        "roi_index": int(best_roi),
        "n_rois": int(means.shape[1]),
    }


def _theil_sen_slope(series: np.ndarray, days: np.ndarray) -> float:
    slopes = [(series[j] - series[i]) / (days[j] - days[i]) for i, j in combinations(range(len(days)), 2)]
    return float(np.median(slopes))


def _spatial_bootstrap_series(cells: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    time_count, height, width = cells.shape
    starts = [(row, col) for row in range(max(1, height - 1)) for col in range(max(1, width - 1))]
    target_clusters = max(1, int(np.ceil(height / 2) * np.ceil(width / 2)))
    chosen = rng.integers(0, len(starts), size=target_clusters)
    samples = []
    for index in chosen:
        row, col = starts[int(index)]
        block = cells[:, row : min(row + 2, height), col : min(col + 2, width)]
        samples.append(block.reshape(time_count, -1))
    return np.median(np.concatenate(samples, axis=1), axis=1)


def _circular_residual_resample(residuals: np.ndarray, block_length: int, rng: np.random.Generator) -> np.ndarray:
    count = residuals.size
    output: list[float] = []
    while len(output) < count:
        start = int(rng.integers(0, count))
        output.extend(float(residuals[(start + offset) % count]) for offset in range(block_length))
    return np.asarray(output[:count], dtype=np.float64)


def m3_robust_region_trend(
    values: np.ndarray,
    day_numbers: Sequence[float],
    roi_size: int,
    common_valid: np.ndarray | None = None,
    *,
    bootstrap_replicates: int = 1000,
    seed: int = 0,
    minimum_valid_fraction: float = 0.9,
) -> dict[str, Any]:
    """Scan non-overlap ROIs using median 2x2-cell series and Theil-Sen trend."""
    series, days = _validate_series(values, day_numbers)
    if roi_size % 2:
        raise ValueError("roi_size must be divisible by two")
    time_count, height, width = series.shape
    if height % roi_size or width % roi_size:
        raise ValueError("image dimensions must be divisible by roi_size")
    valid = np.isfinite(series).all(axis=0)
    if common_valid is not None:
        mask = np.asarray(common_valid, dtype=bool)
        if mask.shape != (height, width):
            raise ValueError("common_valid shape must match the image grid")
        valid &= mask
    roi_rows, roi_cols = height // roi_size, width // roi_size
    region = np.where(valid[None, :, :], series, np.nan).reshape(time_count, roi_rows, roi_size, roi_cols, roi_size)
    cells = np.nanmean(
        region.reshape(time_count, roi_rows, roi_size // 2, 2, roi_cols, roi_size // 2, 2), axis=(3, 6)
    ).reshape(time_count, roi_rows * roi_cols, (roi_size // 2) ** 2)
    support = valid.reshape(roi_rows, roi_size, roi_cols, roi_size).mean(axis=(1, 3)).ravel()
    robust_series = np.nanmedian(cells, axis=2)
    pair_i, pair_j = np.triu_indices(time_count, k=1)
    pairwise_slopes = (robust_series[pair_j] - robust_series[pair_i]) / (days[pair_j] - days[pair_i])[:, None]
    slopes = np.nanmedian(pairwise_slopes, axis=0)
    denominators = np.maximum(np.abs(np.nanmedian(robust_series, axis=0)), EPS)
    all_effects = slopes * (days[-1] - days[0]) / denominators
    included = (support >= minimum_valid_fraction) & np.isfinite(all_effects)
    if not included.any():
        raise ValueError("no ROI meets the minimum valid-pixel fraction")
    effects = all_effects[included]
    included_indices = np.flatnonzero(included)
    best_index = int(np.argmax(np.abs(effects)))
    best_flat_index = int(included_indices[best_index])
    best_effect = float(effects[best_index])
    bootstrap_effects: list[float] = []
    rng = np.random.default_rng(seed)
    if bootstrap_replicates > 0:
        studentized: list[float] = []
        for flat_index, effect in zip(included_indices, effects):
            region_cells = cells[:, int(flat_index), :].reshape(time_count, roi_size // 2, roi_size // 2)
            region_bootstrap: list[float] = []
            for _ in range(bootstrap_replicates):
                spatial_series = _spatial_bootstrap_series(region_cells, rng)
                centered_days = days - days.mean()
                slope = float(np.dot(centered_days, spatial_series) / np.dot(centered_days, centered_days))
                fitted = spatial_series.mean() + slope * centered_days
                residual = spatial_series - fitted
                sampled_residual = _circular_residual_resample(residual, 3, rng)
                sampled_series = fitted + sampled_residual
                sampled_slope = _theil_sen_slope(sampled_series, days)
                region_bootstrap.append(sampled_slope * (days[-1] - days[0]) / max(abs(float(np.median(sampled_series))), EPS))
            values_boot = np.asarray(region_bootstrap, dtype=np.float64)
            standard_error = float(values_boot.std(ddof=1)) if values_boot.size > 1 else float("nan")
            if np.isfinite(standard_error) and standard_error > EPS:
                studentized.append(abs(float(effect)) / standard_error)
            else:
                studentized.append(0.0 if abs(float(effect)) <= EPS else float("inf"))
            if int(flat_index) == best_flat_index:
                bootstrap_effects = region_bootstrap
        maximum_studentized = float(max(studentized, default=float("nan")))
    else:
        maximum_studentized = float("nan")
    if bootstrap_effects:
        interval_low, interval_high = np.quantile(bootstrap_effects, [0.025, 0.975])
    else:
        interval_low = interval_high = float("nan")
    return {
        "maximum_absolute_effect": abs(best_effect),
        "maximum_studentized_statistic": maximum_studentized,
        "signed_effect_at_maximum": best_effect,
        "interval_low": float(interval_low),
        "interval_high": float(interval_high),
        "n_rois": int(included.sum()),
        "effects": effects,
    }


def scene_statistics(
    values: np.ndarray,
    day_numbers: Sequence[float],
    n_looks: int,
    *,
    roi_sizes: Sequence[int] = (8, 16, 32),
    common_valid: np.ndarray | None = None,
    m3_bootstrap_replicates: int = 0,
    m3_seed: int = 0,
) -> dict[str, Any]:
    """Compute one scene-level maximum per predeclared method and all ROI sizes."""
    m0 = m0_pixel_trend_summary(values, day_numbers, common_valid)
    by_size: dict[int, dict[str, Any]] = {}
    for size in roi_sizes:
        by_size[int(size)] = {
            "m1": m1_region_trend(values, day_numbers, size, common_valid),
            "m2": m2_gamma_lrt(values, n_looks, size, common_valid),
            "m3": m3_robust_region_trend(
                values, day_numbers, size, common_valid,
                bootstrap_replicates=m3_bootstrap_replicates,
                seed=m3_seed + int(size),
            ),
        }
    return {
        "m0": m0,
        "m1_statistic": max(item["m1"]["maximum_studentized_statistic"] for item in by_size.values()),
        "m1_maximum_absolute_effect": max(item["m1"]["maximum_absolute_effect"] for item in by_size.values()),
        "m2_statistic": max(item["m2"]["maximum_likelihood_ratio"] for item in by_size.values()),
        "m3_statistic": max(item["m3"]["maximum_studentized_statistic"] for item in by_size.values()),
        "per_roi_size": by_size,
    }


def calibration_cutoff(statistics: Sequence[float], alpha: float) -> float:
    """Return the conservative empirical upper critical value from calibration scenes."""
    values = np.asarray(statistics, dtype=np.float64)
    if values.ndim != 1 or values.size < 30 or not np.isfinite(values).all() or not 0 < alpha < 0.5:
        raise ValueError("need at least 30 finite calibration scene statistics and alpha in (0,0.5)")
    return float(np.quantile(values, 1.0 - alpha, method="higher"))


def cross_reference_error(
    prediction: np.ndarray,
    reference_a: np.ndarray,
    reference_b: np.ndarray,
    common_valid: np.ndarray | None = None,
) -> float:
    """Return the signed cross-reference MSE estimate without clipping."""
    prediction = np.asarray(prediction, dtype=np.float64)
    reference_a = np.asarray(reference_a, dtype=np.float64)
    reference_b = np.asarray(reference_b, dtype=np.float64)
    if prediction.shape != reference_a.shape or prediction.shape != reference_b.shape:
        raise ValueError("prediction and both references must have identical shapes")
    valid = np.isfinite(prediction) & np.isfinite(reference_a) & np.isfinite(reference_b)
    if common_valid is not None:
        mask = np.asarray(common_valid, dtype=bool)
        if mask.shape != prediction.shape:
            raise ValueError("common_valid shape must match the arrays")
        valid &= mask
    if not valid.any():
        raise ValueError("no common-valid values")
    return float(np.mean((prediction[valid] - reference_a[valid]) * (prediction[valid] - reference_b[valid])))


def clopper_pearson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Return exact one-sided lower and upper binomial confidence bounds."""
    if trials <= 0 or successes < 0 or successes > trials or not 0 < confidence < 1:
        raise ValueError("invalid binomial interval arguments")
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(confidence, successes + 1, trials - successes))
    return lower, upper
