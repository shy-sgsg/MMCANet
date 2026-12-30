"""Phase L 表示域评价指标。"""
from __future__ import annotations

from typing import Any
import math

import numpy as np
from scipy import ndimage


_SCHARR_X = np.array(
    [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]],
    dtype=np.float32,
) / 16.0
_SCHARR_Y = _SCHARR_X.T.copy()


def _image(value: Any, name: str, *, require_unit_range: bool = False) -> np.ndarray:
    image = np.asarray(value, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 9:
        raise ValueError(f"{name} 必须是至少 9×9 的二维图像")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} 必须为 finite")
    if require_unit_range and (float(image.min()) < 0.0 or float(image.max()) > 1.0):
        raise ValueError(f"{name} 必须位于固定 [0,1] 表示域")
    return image


def _gradient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = ndimage.convolve(image, _SCHARR_X, mode="reflect")
    gy = ndimage.convolve(image, _SCHARR_Y, mode="reflect")
    return gx, gy, np.hypot(gx, gy)


def _edge_profile_width(
    magnitude: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    points: np.ndarray,
) -> float | None:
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


def evaluate_edge_metrics(
    prediction: Any,
    reference: Any,
    *,
    edge_threshold: float = 0.05,
) -> dict[str, float | str | None]:
    """按固定强度梯度阈值评价边缘；适用性只由 reference 决定。

    参考边缘至少有 8 个内部 Scharr 梯度像素达到阈值时，三个边缘误差、
    方向对齐和漏检率均适用。参考边缘存在但预测边缘完全消失时，
    位置误差取图像对角线，宽度误差取 8 px，方向对齐取 0；
    幅值误差仍按参考边缘位置逐像素计算。无参考边缘时这些指标为
    NOT_APPLICABLE，但预测的虚假边缘面积比例仍然计算。
    """
    pred = _image(prediction, "prediction")
    target = _image(reference, "reference", require_unit_range=True)
    if pred.shape != target.shape:
        raise ValueError("prediction 与 reference shape 必须一致")
    if not np.isfinite(edge_threshold) or edge_threshold <= 0.0:
        raise ValueError("edge_threshold 必须为正的 finite 值")

    pgx, pgy, pmag = _gradient(pred)
    rgx, rgy, rmag = _gradient(target)
    interior = np.zeros(target.shape, dtype=bool)
    interior[2:-2, 2:-2] = True
    reference_edges = interior & (rmag >= edge_threshold)
    prediction_edges = interior & (pmag >= edge_threshold)
    reference_count = int(reference_edges.sum())

    dilated_reference = ndimage.binary_dilation(
        reference_edges,
        structure=np.ones((3, 3), dtype=bool),
    )
    spurious_edge_fraction = float(
        np.count_nonzero(prediction_edges & ~dilated_reference) / np.count_nonzero(interior)
    )

    result: dict[str, float | str | None] = {
        "edge_status": "NOT_APPLICABLE",
        "edge_position_error_px": None,
        "edge_amplitude_mae": None,
        "edge_width_abs_error_px": None,
        "edge_direction_alignment": None,
        "edge_missing_fraction": None,
        "spurious_edge_fraction": spurious_edge_fraction,
    }
    if reference_count < 8:
        return result

    result["edge_status"] = "APPLICABLE"
    reference_amplitudes = rmag[reference_edges].astype(np.float64)
    predicted_amplitudes_at_reference = pmag[reference_edges].astype(np.float64)
    result["edge_amplitude_mae"] = float(
        np.mean(np.abs(predicted_amplitudes_at_reference - reference_amplitudes), dtype=np.float64)
    )
    result["edge_missing_fraction"] = float(
        np.mean(predicted_amplitudes_at_reference < edge_threshold, dtype=np.float64)
    )

    height, width = target.shape
    maximum_position_error = float(np.hypot(height - 1, width - 1))
    maximum_width_error = 8.0
    reference_points = np.argwhere(reference_edges)
    if not np.any(prediction_edges):
        result["edge_position_error_px"] = maximum_position_error
        result["edge_width_abs_error_px"] = maximum_width_error
        result["edge_direction_alignment"] = 0.0
        return result

    distance_to_prediction = ndimage.distance_transform_edt(~prediction_edges)
    distance_to_reference = ndimage.distance_transform_edt(~reference_edges)
    position_error = 0.5 * (
        float(np.mean(distance_to_prediction[reference_edges], dtype=np.float64))
        + float(np.mean(distance_to_reference[prediction_edges], dtype=np.float64))
    )
    result["edge_position_error_px"] = position_error

    nearest_indices = ndimage.distance_transform_edt(
        ~prediction_edges,
        return_distances=False,
        return_indices=True,
    )
    nearest_y = nearest_indices[0][reference_edges]
    nearest_x = nearest_indices[1][reference_edges]
    ref_dx = rgx[reference_edges].astype(np.float64)
    ref_dy = rgy[reference_edges].astype(np.float64)
    pred_dx = pgx[nearest_y, nearest_x].astype(np.float64)
    pred_dy = pgy[nearest_y, nearest_x].astype(np.float64)
    denominator = np.hypot(ref_dx, ref_dy) * np.hypot(pred_dx, pred_dy)
    direction = np.abs(ref_dx * pred_dx + ref_dy * pred_dy) / np.maximum(denominator, 1e-12)
    result["edge_direction_alignment"] = float(np.mean(direction, dtype=np.float64))

    reference_width = _edge_profile_width(rmag, rgx, rgy, reference_points)
    prediction_width = _edge_profile_width(pmag, pgx, pgy, np.argwhere(prediction_edges))
    if reference_width is None or prediction_width is None:
        result["edge_width_abs_error_px"] = maximum_width_error
    else:
        result["edge_width_abs_error_px"] = abs(prediction_width - reference_width)
    return result


def make_homogeneous_mask(
    reference: Any,
    *,
    window_size: int = 15,
    max_local_std: float = 0.02,
    border: int = 8,
) -> np.ndarray:
    """只由 clean reference 生成固定局部方差 ROI，不依赖 prediction。"""
    image = _image(reference, "reference", require_unit_range=True)
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size 必须为不小于 3 的奇数")
    if not np.isfinite(max_local_std) or max_local_std <= 0.0:
        raise ValueError("max_local_std 必须为正 finite")
    if isinstance(border, bool) or not isinstance(border, int) or border < 0 or border * 2 >= min(image.shape):
        raise ValueError("border 必须为 non-negative 且小于半幅图像")
    mean = ndimage.uniform_filter(image.astype(np.float64), size=window_size, mode="reflect")
    mean_square = ndimage.uniform_filter(image.astype(np.float64) ** 2, size=window_size, mode="reflect")
    local_std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))
    mask = local_std <= max_local_std
    if border:
        mask[:border] = False
        mask[-border:] = False
        mask[:, :border] = False
        mask[:, -border:] = False
    return mask


def _ssim_gray(first: np.ndarray, second: np.ndarray) -> float:
    sigma = 1.5
    mu_first = ndimage.gaussian_filter(first, sigma=sigma, mode="reflect", truncate=3.5)
    mu_second = ndimage.gaussian_filter(second, sigma=sigma, mode="reflect", truncate=3.5)
    first_variance = ndimage.gaussian_filter(first * first, sigma=sigma, mode="reflect", truncate=3.5) - mu_first**2
    second_variance = ndimage.gaussian_filter(second * second, sigma=sigma, mode="reflect", truncate=3.5) - mu_second**2
    covariance = ndimage.gaussian_filter(first * second, sigma=sigma, mode="reflect", truncate=3.5) - mu_first * mu_second
    first_variance = np.maximum(first_variance, 0.0)
    second_variance = np.maximum(second_variance, 0.0)
    c1 = (0.01 * 1.0) ** 2
    c2 = (0.03 * 1.0) ** 2
    numerator = (2.0 * mu_first * mu_second + c1) * (2.0 * covariance + c2)
    denominator = (mu_first**2 + mu_second**2 + c1) * (first_variance + second_variance + c2)
    return float(np.mean(numerator / denominator, dtype=np.float64))


def evaluate_restoration_metrics(
    prediction: Any,
    clean_reference: Any,
    *,
    homogeneous_mask: Any | None = None,
    bright_quantile: float = 0.99,
    edge_threshold: float = 0.05,
) -> dict[str, float | str | None]:
    """评价 normalized synthetic intensity 的 clean-reference 恢复指标。"""
    pred = _image(prediction, "prediction")
    target = _image(clean_reference, "clean_reference", require_unit_range=True)
    if pred.shape != target.shape:
        raise ValueError("prediction 与 clean_reference shape 必须一致")
    if not np.isfinite(bright_quantile) or not 0.5 < bright_quantile < 1.0:
        raise ValueError("bright_quantile 必须位于 (0.5,1)")
    difference = pred.astype(np.float64) - target.astype(np.float64)
    mse = float(np.mean(difference**2, dtype=np.float64))
    rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(difference), dtype=np.float64))
    psnr_db = 10.0 * math.log10(1.0 / max(mse, 1e-20))
    bias = float(np.mean(difference, dtype=np.float64))

    if homogeneous_mask is None:
        mask = make_homogeneous_mask(target)
    else:
        mask = np.asarray(homogeneous_mask, dtype=bool)
        if mask.shape != target.shape:
            raise ValueError("homogeneous_mask 必须与图像尺寸相同")
    if np.any(mask):
        uniform_residual_std: float | None = float(np.std(difference[mask], ddof=0, dtype=np.float64))
        homogeneous_pixels: int = int(mask.sum())
    else:
        uniform_residual_std = None
        homogeneous_pixels = 0

    bright_threshold = float(np.quantile(target, bright_quantile))
    bright_mask = target >= bright_threshold
    predicted_bright = pred >= bright_threshold
    nearby_true_bright = ndimage.binary_dilation(bright_mask, structure=np.ones((3, 3), dtype=bool))
    false_bright_fraction = float(
        np.count_nonzero(predicted_bright & ~nearby_true_bright) / target.size
    )
    bright_target_sum = float(np.sum(target[bright_mask], dtype=np.float64))
    bright_prediction_sum = float(np.sum(pred[bright_mask], dtype=np.float64))
    bright_integral_abs_error = abs(bright_prediction_sum - bright_target_sum)
    bright_integral_relative_error = bright_integral_abs_error / max(abs(bright_target_sum), 1e-12)
    peak_region_mae = float(np.mean(np.abs(difference[bright_mask]), dtype=np.float64))
    peak_max_abs_error = abs(float(np.max(pred[bright_mask])) - float(np.max(target[bright_mask])))

    result: dict[str, float | str | None] = {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "psnr_db": psnr_db,
        "ssim": _ssim_gray(pred, target),
        "radiometric_bias": bias,
        "homogeneous_residual_std": uniform_residual_std,
        "homogeneous_pixel_count": homogeneous_pixels,
        "bright_quantile": float(bright_quantile),
        "bright_threshold": bright_threshold,
        "peak_region_mae": peak_region_mae,
        "peak_max_abs_error": peak_max_abs_error,
        "bright_integral_abs_error": bright_integral_abs_error,
        "bright_integral_relative_error": bright_integral_relative_error,
        "false_bright_fraction": false_bright_fraction,
    }
    result.update(evaluate_edge_metrics(pred, target, edge_threshold=edge_threshold))
    return result
