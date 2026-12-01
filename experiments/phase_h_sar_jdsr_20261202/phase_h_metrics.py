"""Phase H 亮点/高强度 ROI 指标合同。"""
from __future__ import annotations

from typing import Any

import numpy as np


METRIC_CONTRACT_VERSION = "phase_h_bright_point_metrics_v1"


def _image(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    display_name = {"prediction": "预测图", "reference": "参考图"}.get(name, name)
    if array.ndim != 2 or array.dtype.kind not in "fiu":
        raise ValueError(f"{display_name} 必须是二维数值图像")
    if not np.isfinite(array).all():
        raise ValueError(f"{display_name} 必须全部为有限数值")
    return array.astype(np.float64, copy=False)


def bright_point_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """计算统一裁剪主指标及裁剪前诊断。

    主指标均以 prediction clip 到 [0, 1] 后的共同评价域计算：
    signed mean bias = mean(pred - ref)，absolute mean bias =
    abs(mean(pred - ref))，pixel MAE = mean(abs(pred - ref))。
    后缀为 _preclip 的值保留未经裁剪的同一组三个公式。
    """
    pred = _image(prediction, "prediction")
    target = _image(reference, "reference")
    if pred.shape != target.shape:
        raise ValueError(f"预测图尺寸 {pred.shape} 与参考图尺寸 {target.shape} 不一致")
    if np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("参考图必须位于归一化 [0, 1] 范围")

    roi = np.asarray(mask)
    if roi.dtype != np.bool_:
        raise ValueError("高强度像素 ROI 掩膜必须为布尔类型")
    if roi.shape != target.shape:
        raise ValueError(f"高强度像素 ROI 掩膜尺寸 {roi.shape} 与参考图尺寸 {target.shape} 不一致")
    if not bool(roi.any()):
        raise ValueError("高强度像素 ROI 掩膜不可为空")

    clipped = np.clip(pred, 0.0, 1.0)
    raw_error = pred[roi] - target[roi]
    clipped_error = clipped[roi] - target[roi]
    raw_signed = float(np.mean(raw_error, dtype=np.float64))
    clipped_signed = float(np.mean(clipped_error, dtype=np.float64))
    out_of_range = (pred < 0.0) | (pred > 1.0)
    return {
        "bright_point_signed_mean_bias": clipped_signed,
        "bright_point_absolute_mean_bias": abs(clipped_signed),
        "bright_point_pixel_mae": float(np.mean(np.abs(clipped_error), dtype=np.float64)),
        "bright_point_signed_mean_bias_preclip": raw_signed,
        "bright_point_absolute_mean_bias_preclip": abs(raw_signed),
        "bright_point_pixel_mae_preclip": float(np.mean(np.abs(raw_error), dtype=np.float64)),
        "prediction_out_of_range_fraction": float(np.mean(out_of_range, dtype=np.float64)),
        "bright_roi_out_of_range_fraction": float(np.mean(out_of_range[roi], dtype=np.float64)),
    }


def high_intensity_pixel_roi(reference: np.ndarray, fraction: float = 0.01) -> np.ndarray:
    """按 reference 排名生成固定 top-fraction 高强度像素 ROI。"""
    target = _image(reference, "reference")
    if np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("reference 必须位于归一化 [0, 1] 范围")
    if not np.isfinite(fraction) or not 0.0 < float(fraction) <= 1.0:
        raise ValueError("fraction 必须位于 (0, 1]")
    count = max(1, int(np.ceil(target.size * float(fraction))))
    indices = np.argsort(target.reshape(-1), kind="stable")[-count:]
    mask = np.zeros(target.size, dtype=bool)
    mask[indices] = True
    return mask.reshape(target.shape)


def generator_point_diagnostics(
    prediction: np.ndarray,
    reference: np.ndarray,
    point_parameters: list[dict[str, float]],
) -> dict[str, float | int | None]:
    """汇总已知合成点的支撑区误差、中心峰值误差和局部 7x7 RMSE。"""
    pred = _image(prediction, "prediction")
    target = _image(reference, "reference")
    if pred.shape != target.shape:
        raise ValueError(f"预测图尺寸 {pred.shape} 与参考图尺寸 {target.shape} 不一致")
    if np.any((target < 0.0) | (target > 1.0)):
        raise ValueError("参考图必须位于归一化 [0, 1] 范围")
    if not point_parameters:
        return {
            "generator_point_count": 0,
            "generator_point_support_signed_mean_bias": None,
            "generator_point_support_absolute_mean_bias": None,
            "generator_point_support_pixel_mae": None,
            "generator_point_peak_abs_error_mean": None,
            "generator_point_peak_abs_error_max": None,
            "generator_point_local_7x7_rmse": None,
        }
    height, width = target.shape
    yy, xx = np.mgrid[0:height, 0:width]
    support = np.zeros(target.shape, dtype=bool)
    centers: list[tuple[int, int]] = []
    for point in point_parameters:
        cx = float(point["cx"])
        cy = float(point["cy"])
        sigma = float(point["sigma"])
        if not np.isfinite([cx, cy, sigma]).all() or sigma <= 0.0:
            raise ValueError("generator point parameters must be finite and sigma positive")
        radius = 2.0 * sigma
        support |= (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2
        centers.append((int(np.clip(np.rint(cy), 0, height - 1)), int(np.clip(np.rint(cx), 0, width - 1))))
    clipped = np.clip(pred, 0.0, 1.0)
    if support.any():
        support_error = clipped[support] - target[support]
        support_bias = float(np.mean(support_error, dtype=np.float64))
        support_mae = float(np.mean(np.abs(support_error), dtype=np.float64))
    else:
        support_bias = None
        support_mae = None
    peak_errors = [abs(float(clipped[y, x] - target[y, x])) for y, x in centers]
    local_rmses = []
    for y, x in centers:
        y0, y1 = max(0, y - 3), min(height, y + 4)
        x0, x1 = max(0, x - 3), min(width, x + 4)
        error = clipped[y0:y1, x0:x1] - target[y0:y1, x0:x1]
        local_rmses.append(float(np.sqrt(np.mean(error**2, dtype=np.float64))))
    return {
        "generator_point_count": len(point_parameters),
        "generator_point_support_signed_mean_bias": support_bias,
        "generator_point_support_absolute_mean_bias": None if support_bias is None else abs(support_bias),
        "generator_point_support_pixel_mae": support_mae,
        "generator_point_peak_abs_error_mean": float(np.mean(peak_errors, dtype=np.float64)),
        "generator_point_peak_abs_error_max": float(np.max(peak_errors)),
        "generator_point_local_7x7_rmse": float(np.mean(local_rmses, dtype=np.float64)),
    }
