"""Reference-derived ROI and common Task A evaluation metrics."""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from scipy import ndimage


MASK_NAMES = ("edge", "flat", "bright_point", "background")
_SCHARR_X = np.array(
    [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
    dtype=np.float32,
) / 16.0
_SCHARR_Y = _SCHARR_X.T.copy()


def _image(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or min(array.shape) < 9:
        raise ValueError(f"{name} must be a 2D image of at least 9x9")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array.astype(np.float32, copy=False)


def gradient_magnitude(image: np.ndarray) -> np.ndarray:
    source = _image(image, "gradient input")
    gx = ndimage.convolve(source, _SCHARR_X, mode="reflect")
    gy = ndimage.convolve(source, _SCHARR_Y, mode="reflect")
    return np.hypot(gx, gy).astype(np.float32)


def reference_masks(reference: np.ndarray) -> dict[str, np.ndarray]:
    """Create fixed masks from HR reference only; no prediction is accepted."""
    target = _image(reference, "reference")
    height, width = target.shape
    interior = np.zeros((height, width), dtype=bool)
    interior[2:-2, 2:-2] = True

    grad = gradient_magnitude(target)
    nonzero_grad = grad[interior & (grad > 0.0)]
    edge = np.zeros_like(interior)
    if nonzero_grad.size:
        threshold = float(np.quantile(nonzero_grad, 0.75))
        edge = interior & (grad > 0.0) & (grad >= threshold)

    local_mean = ndimage.uniform_filter(target, size=7, mode="reflect")
    local_square_mean = ndimage.uniform_filter(target * target, size=7, mode="reflect")
    local_variance = np.maximum(local_square_mean - local_mean * local_mean, 0.0)
    flat_threshold = float(np.quantile(local_variance[interior], 0.25))
    flat = interior & (local_variance <= flat_threshold) & ~edge

    count = max(1, int(math.ceil(target.size * 0.01)))
    bright_indices = np.argsort(target.reshape(-1), kind="stable")[-count:]
    bright_point = np.zeros(target.size, dtype=bool)
    bright_point[bright_indices] = True
    bright_point = bright_point.reshape(target.shape)

    background_threshold = float(np.median(target[interior]))
    background = interior & (target <= background_threshold)
    return {
        "edge": edge,
        "flat": flat,
        "bright_point": bright_point,
        "background": background,
    }


def _ssim(prediction: np.ndarray, reference: np.ndarray, window: int = 7) -> float:
    mu_p = ndimage.uniform_filter(prediction, size=window, mode="reflect")
    mu_x = ndimage.uniform_filter(reference, size=window, mode="reflect")
    var_p = np.maximum(ndimage.uniform_filter(prediction * prediction, size=window, mode="reflect") - mu_p**2, 0.0)
    var_x = np.maximum(ndimage.uniform_filter(reference * reference, size=window, mode="reflect") - mu_x**2, 0.0)
    cov = ndimage.uniform_filter(prediction * reference, size=window, mode="reflect") - mu_p * mu_x
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_p * mu_x + c1) * (2 * cov + c2)) / ((mu_p**2 + mu_x**2 + c1) * (var_p + var_x + c2))
    return float(np.mean(score, dtype=np.float64))


def _masked_mae(errors: np.ndarray, mask: np.ndarray) -> float | None:
    return float(np.mean(errors[mask], dtype=np.float64)) if bool(mask.any()) else None


def evaluate_prediction(
    prediction: np.ndarray,
    reference: np.ndarray,
    masks: Mapping[str, np.ndarray] | None = None,
) -> dict[str, float | None]:
    """Evaluate equal-sized images using one range clamp and fixed data_range=1."""
    pred = _image(prediction, "prediction")
    target = _image(reference, "reference")
    if pred.shape != target.shape:
        raise ValueError(f"prediction shape {pred.shape} does not match reference {target.shape}")
    out_of_range = (pred < 0.0) | (pred > 1.0)
    clipped = np.clip(pred, 0.0, 1.0)
    if masks is None:
        roi = reference_masks(target)
    else:
        if set(masks) != set(MASK_NAMES):
            raise ValueError(f"masks must contain exactly {MASK_NAMES}")
        roi = {}
        for name in MASK_NAMES:
            mask = np.asarray(masks[name])
            if mask.shape != target.shape or mask.dtype != np.bool_:
                raise ValueError(f"mask {name} must be bool with the reference shape")
            roi[name] = mask

    error = clipped.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(error**2))
    rmse = math.sqrt(mse)
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / mse)
    pred_edge = gradient_magnitude(clipped)
    ref_edge = gradient_magnitude(target)
    edge_mask = roi["edge"]
    edge_corr: float | None = None
    edge_ratio: float | None = None
    if int(edge_mask.sum()) >= 2:
        edge_values = pred_edge[edge_mask].astype(np.float64)
        ref_values = ref_edge[edge_mask].astype(np.float64)
        centered_p = edge_values - edge_values.mean()
        centered_x = ref_values - ref_values.mean()
        denominator = float(np.sqrt(np.sum(centered_p**2) * np.sum(centered_x**2)))
        if denominator > 1e-12:
            edge_corr = float(np.sum(centered_p * centered_x) / denominator)
        ref_mean = float(ref_values.mean())
        if ref_mean > 1e-12:
            edge_ratio = float(edge_values.mean() / ref_mean)

    bright = roi["bright_point"]
    bright_bias = float(np.mean(clipped[bright] - target[bright], dtype=np.float64))
    return {
        "psnr_db": psnr,
        "rmse": rmse,
        "mae": float(np.mean(np.abs(error))),
        "ssim": _ssim(clipped, target),
        "edge_correlation": edge_corr,
        "edge_strength_ratio": edge_ratio,
        "flat_region_mae": _masked_mae(np.abs(error), roi["flat"]),
        "bright_point_mean_bias": bright_bias,
        "bright_point_mean_absolute_error": abs(bright_bias),
        "background_mae": _masked_mae(np.abs(error), roi["background"]),
        "prediction_clipped_fraction": float(np.mean(out_of_range)),
    }
