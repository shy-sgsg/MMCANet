"""Phase I point, edge, flat-region and high-frequency diagnostics."""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np
from scipy import ndimage

from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction, gradient_magnitude, reference_masks
from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import bright_point_metrics, high_intensity_pixel_roi


_SCHARR_X = np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float32) / 16.0
_SCHARR_Y = _SCHARR_X.T.copy()


def _finite_image(values: Any, name: str) -> np.ndarray:
    image = np.asarray(values, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 9 or not np.isfinite(image).all():
        raise ValueError(f"{name} must be a finite 2D image of at least 9x9")
    return image


def _gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = ndimage.convolve(image, _SCHARR_X, mode="reflect")
    gy = ndimage.convolve(image, _SCHARR_Y, mode="reflect")
    return gx, gy, np.hypot(gx, gy)


def _edge_profile_width(magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray, points: np.ndarray) -> float | None:
    if points.size == 0:
        return None
    if points.shape[0] > 512:
        points = points[np.linspace(0, points.shape[0] - 1, 512, dtype=int)]
    offsets = np.arange(-4.0, 4.01, 0.5)
    height, width = magnitude.shape
    y = points[:, 0].astype(np.float64)
    x = points[:, 1].astype(np.float64)
    norm = np.hypot(gx[points[:, 0], points[:, 1]], gy[points[:, 0], points[:, 1]]).astype(np.float64)
    valid = norm > 1e-8
    if not np.any(valid):
        return None
    y, x, norm = y[valid], x[valid], norm[valid]
    nx = gx[points[valid, 0], points[valid, 1]].astype(np.float64) / norm
    ny = gy[points[valid, 0], points[valid, 1]].astype(np.float64) / norm
    sample_x = np.clip(x[:, None] + offsets[None, :] * nx[:, None], 0, width - 1)
    sample_y = np.clip(y[:, None] + offsets[None, :] * ny[:, None], 0, height - 1)
    profiles = ndimage.map_coordinates(
        magnitude,
        np.stack((sample_y.ravel(), sample_x.ravel())),
        order=1,
        mode="nearest",
    ).reshape(len(y), len(offsets))
    peak = np.max(profiles, axis=1)
    above = profiles >= 0.5 * peak[:, None]
    center = int(np.argmin(np.abs(offsets)))
    eligible = (peak > 1e-8) & above[:, center]
    if not np.any(eligible):
        return None
    left = np.full(len(y), center, dtype=np.int64)
    right = np.full(len(y), center, dtype=np.int64)
    active = eligible.copy()
    for position in range(center - 1, -1, -1):
        active &= above[:, position]
        left[active] = position
    active = eligible.copy()
    for position in range(center + 1, above.shape[1]):
        active &= above[:, position]
        right[active] = position
    widths = offsets[right[eligible]] - offsets[left[eligible]] + 0.5
    return float(np.mean(widths, dtype=np.float64)) if widths.size else None


def _edge_diagnostics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    pgx, pgy, pmag = _gradient(prediction)
    rgx, rgy, rmag = _gradient(reference)
    interior = np.zeros(reference.shape, dtype=bool)
    interior[2:-2, 2:-2] = True
    reference_values = rmag[interior & (rmag > 0)]
    prediction_values = pmag[interior & (pmag > 0)]
    if reference_values.size < 8 or prediction_values.size < 8 or float(np.max(prediction_values)) <= 1e-8:
        return {
            "edge_position_error_px": None,
            "edge_amplitude_mae": None,
            "edge_width_abs_error_px": None,
            "edge_direction_alignment": None,
        }
    # Use the same edge fraction in each image. Sharing the reference's
    # absolute threshold would make weaker, correctly placed edges disappear
    # from the prediction map and mislabel amplitude loss as position error.
    ref_threshold = float(np.quantile(reference_values, 0.90))
    pred_threshold = float(np.quantile(prediction_values, 0.90))
    ref_edge = interior & (rmag >= ref_threshold)
    pred_edge = interior & (pmag >= pred_threshold)
    coords = np.argwhere(ref_edge)
    if coords.size == 0 or not pred_edge.any():
        return {
            "edge_position_error_px": None,
            "edge_amplitude_mae": None,
            "edge_width_abs_error_px": None,
            "edge_direction_alignment": None,
        }
    distance_to_prediction, nearest = ndimage.distance_transform_edt(~pred_edge, return_indices=True)
    distance_to_reference = ndimage.distance_transform_edt(~ref_edge)
    matched_distance = distance_to_prediction[ref_edge]
    symmetric_distance = 0.5 * (float(np.mean(matched_distance, dtype=np.float64)) + float(np.mean(distance_to_reference[pred_edge], dtype=np.float64)))
    nearest_y = nearest[0][ref_edge]
    nearest_x = nearest[1][ref_edge]
    ref_amplitude = rmag[ref_edge].astype(np.float64)
    pred_amplitude = pmag[nearest_y, nearest_x].astype(np.float64)
    ref_dx, ref_dy = rgx[ref_edge], rgy[ref_edge]
    pred_dx, pred_dy = pgx[nearest_y, nearest_x], pgy[nearest_y, nearest_x]
    denominator = np.hypot(ref_dx, ref_dy) * np.hypot(pred_dx, pred_dy)
    direction = np.abs(ref_dx * pred_dx + ref_dy * pred_dy) / np.maximum(denominator, 1e-12)
    ref_width = _edge_profile_width(rmag, rgx, rgy, coords)
    pred_width = _edge_profile_width(pmag, pgx, pgy, np.argwhere(pred_edge))
    width_error = None if ref_width is None or pred_width is None else abs(pred_width - ref_width)
    return {
        "edge_position_error_px": symmetric_distance,
        "edge_amplitude_mae": float(np.mean(np.abs(pred_amplitude - ref_amplitude), dtype=np.float64)),
        "edge_width_abs_error_px": width_error,
        "edge_direction_alignment": float(np.mean(direction, dtype=np.float64)),
    }


def _bright_diagnostics(
    prediction: np.ndarray,
    reference: np.ndarray,
    bright_regions: Iterable[Mapping[str, float]],
) -> dict[str, float | None]:
    regions = list(bright_regions)
    support = np.zeros(reference.shape, dtype=bool)
    peak_errors: list[float] = []
    location_errors: list[float] = []
    integral_errors: list[float] = []
    for region in regions:
        x, y, sigma = float(region["x"]), float(region["y"]), float(region["sigma"])
        radius = max(1, int(math.ceil(2.0 * sigma)))
        x0, x1 = max(0, int(math.floor(x)) - radius), min(reference.shape[1], int(math.floor(x)) + radius + 1)
        y0, y1 = max(0, int(math.floor(y)) - radius), min(reference.shape[0], int(math.floor(y)) + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= (2.0 * sigma) ** 2
        support[y0:y1, x0:x1] |= disk
        ref_patch = np.where(disk, reference[y0:y1, x0:x1], -np.inf)
        pred_patch = np.where(disk, prediction[y0:y1, x0:x1], -np.inf)
        ref_flat, pred_flat = int(np.argmax(ref_patch)), int(np.argmax(pred_patch))
        ref_y, ref_x = np.unravel_index(ref_flat, ref_patch.shape)
        pred_y, pred_x = np.unravel_index(pred_flat, pred_patch.shape)
        peak_errors.append(abs(float(pred_patch[pred_y, pred_x]) - float(ref_patch[ref_y, ref_x])))
        location_errors.append(float(np.hypot(pred_x - ref_x, pred_y - ref_y)))
        reference_sum = float(np.sum(reference[y0:y1, x0:x1][disk], dtype=np.float64))
        prediction_sum = float(np.sum(prediction[y0:y1, x0:x1][disk], dtype=np.float64))
        integral_errors.append((prediction_sum - reference_sum) / max(abs(reference_sum), 1e-8))
    threshold = max(0.8, float(np.quantile(reference, 0.995)))
    outside = ~support
    false_rate = float(np.mean(prediction[outside] > threshold)) if outside.any() else None
    return {
        "bright_region_count": float(len(regions)),
        "bright_peak_abs_error": float(np.mean(peak_errors)) if peak_errors else None,
        "bright_peak_location_error_px": float(np.mean(location_errors)) if location_errors else None,
        "bright_local_integral_signed_relative_error": float(np.mean(integral_errors)) if integral_errors else None,
        "false_bright_structure_rate": false_rate,
    }


def _high_frequency_diagnostics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    ref_hp = reference - ndimage.gaussian_filter(reference, sigma=1.25, mode="reflect")
    pred_hp = prediction - ndimage.gaussian_filter(prediction, sigma=1.25, mode="reflect")
    target = ref_hp.astype(np.float64)
    estimate = pred_hp.astype(np.float64)
    denom = float(np.sqrt(np.sum(target * target) * np.sum(estimate * estimate)))
    corr = None if denom <= 1e-15 else float(np.sum(target * estimate) / denom)
    target_energy = float(np.mean(target * target))
    if target_energy <= 1e-15:
        residual_energy = float(np.mean(estimate * estimate))
    else:
        alpha = float(np.sum(target * estimate) / (np.sum(target * target) + 1e-15))
        residual_energy = float(np.mean((estimate - alpha * target) ** 2))
    return {
        "high_frequency_structure_correlation": corr,
        "high_frequency_reference_energy": target_energy,
        "high_frequency_prediction_energy": float(np.mean(estimate * estimate)),
        "residual_high_frequency_energy": residual_energy,
    }


def evaluate_recovery(
    prediction: Any,
    reference: Any,
    *,
    bright_regions: Iterable[Mapping[str, float]] = (),
) -> dict[str, float | None]:
    pred = _finite_image(prediction, "prediction")
    ref = _finite_image(reference, "reference")
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference sizes must match")
    if float(ref.min()) < 0.0 or float(ref.max()) > 1.0:
        raise ValueError("reference must lie in the globally frozen [0,1] range")
    base = evaluate_prediction(pred, ref)
    high_roi = high_intensity_pixel_roi(ref)
    bright = bright_point_metrics(pred, ref, high_roi)
    masks = reference_masks(ref)
    clipped = np.clip(pred, 0.0, 1.0)
    flat = masks["flat"]
    flat_residual = (clipped - ndimage.gaussian_filter(clipped, sigma=1.0, mode="reflect"))[flat]
    metrics: dict[str, float | None] = {k: (None if v is None else float(v)) for k, v in base.items()}
    metrics.update({k: float(v) for k, v in bright.items()})
    metrics.update(_edge_diagnostics(clipped, ref))
    metrics.update(_bright_diagnostics(clipped, ref, bright_regions))
    metrics.update(_high_frequency_diagnostics(clipped, ref))
    metrics["flat_residual_noise_energy"] = float(np.mean(flat_residual.astype(np.float64) ** 2)) if flat_residual.size else None
    metrics["flat_region_pixel_count"] = float(np.count_nonzero(flat))
    return metrics


def summarize_repeat_predictions(predictions: Any, reference: Any) -> dict[str, float | None]:
    draws = np.asarray(predictions, dtype=np.float32)
    target = _finite_image(reference, "reference")
    if draws.ndim != 3 or draws.shape[1:] != target.shape or not np.isfinite(draws).all():
        raise ValueError("predictions must be finite [replicate,H,W] matching reference")
    mean_prediction = np.mean(draws, axis=0, dtype=np.float64).astype(np.float32)
    variance = np.var(draws, axis=0, ddof=1 if draws.shape[0] > 1 else 0, dtype=np.float64)
    result = evaluate_recovery(mean_prediction, target)
    result["output_draw_mean_pixel_variance"] = float(np.mean(variance, dtype=np.float64))
    result["output_draw_p95_pixel_variance"] = float(np.quantile(variance, 0.95))
    result["output_draw_mean_image_sd"] = float(np.mean(np.sqrt(variance), dtype=np.float64))
    return result
