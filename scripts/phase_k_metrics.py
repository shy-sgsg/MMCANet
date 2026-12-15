"""Phase K 的固定域恢复、散斑残差和 CSD 分解指标。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import reference_masks
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import evaluate_recovery
from scripts.phase_k_models import PhaseKOutput
from scripts.phase_k_theory import decompose_subpixels, reconstruct_subpixels


def _finite_image(value: Any, name: str) -> np.ndarray:
    image = np.asarray(value, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 9:
        raise ValueError(f"{name} 必须是至少 9×9 的二维图像")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} 必须为 finite")
    return image


def _correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if first.size < 2 or second.size != first.size:
        return None
    a = first.astype(np.float64) - float(np.mean(first, dtype=np.float64))
    b = second.astype(np.float64) - float(np.mean(second, dtype=np.float64))
    denominator = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return None if denominator <= 1e-15 else float(np.sum(a * b) / denominator)


def evaluate_phase_k(prediction: Any, reference: Any) -> dict[str, float | None]:
    """统一 `[0,1]` intensity domain 的单图评价，ROI 仅由 clean reference 构造。"""
    pred = _finite_image(prediction, "prediction")
    target = _finite_image(reference, "reference")
    if pred.shape != target.shape:
        raise ValueError("prediction 与 reference shape 必须一致")
    if float(target.min()) < 0.0 or float(target.max()) > 1.0:
        raise ValueError("reference 必须位于固定 [0,1] 强度域")
    base = evaluate_recovery(pred, target)
    clipped = np.clip(pred, 0.0, 1.0)
    error = clipped.astype(np.float64) - target.astype(np.float64)
    masks = reference_masks(target)
    mean_reference = float(np.mean(target, dtype=np.float64))
    mean_prediction = float(np.mean(clipped, dtype=np.float64))
    metrics: dict[str, float | None] = dict(base)
    metrics["mean_intensity_bias"] = mean_prediction - mean_reference
    metrics["relative_mean_intensity_bias"] = (
        (mean_prediction - mean_reference) / mean_reference if abs(mean_reference) > 1e-12 else None
    )

    flat = masks["flat"]
    flat_residual = error[flat]
    flat_output = clipped[flat].astype(np.float64)
    if flat_residual.size:
        flat_variance = float(np.var(flat_residual, dtype=np.float64))
        flat_output_mean = float(np.mean(flat_output, dtype=np.float64))
        flat_output_variance = float(np.var(flat_output, dtype=np.float64))
        flat_enl = flat_output_mean**2 / flat_output_variance if flat_output_variance > 1e-15 else None
        hmask = flat[:, 1:] & flat[:, :-1]
        vmask = flat[1:, :] & flat[:-1, :]
        horizontal = error[:, 1:][hmask]
        horizontal_neighbor = error[:, :-1][hmask]
        vertical = error[1:, :][vmask]
        vertical_neighbor = error[:-1, :][vmask]
    else:
        flat_variance = flat_enl = None
        horizontal = horizontal_neighbor = vertical = vertical_neighbor = np.empty(0)
    metrics["flat_residual_noise_variance"] = flat_variance
    metrics["flat_region_output_enl"] = flat_enl
    metrics["flat_residual_spatial_corr_horizontal"] = _correlation(horizontal, horizontal_neighbor)
    metrics["flat_residual_spatial_corr_vertical"] = _correlation(vertical, vertical_neighbor)

    bright = masks["bright_point"]
    bright_abs = np.abs(error[bright])
    if bright_abs.size:
        reference_sum = float(np.sum(target[bright], dtype=np.float64))
        relative_integral = float(np.sum(error[bright], dtype=np.float64) / max(abs(reference_sum), 1e-12))
        threshold = max(0.8, float(np.quantile(target, 0.995)))
        outside = ~bright
        false_rate = float(np.mean(clipped[outside] > threshold)) if outside.any() else None
        metrics["bright_pixel_mae"] = float(np.mean(bright_abs, dtype=np.float64))
        metrics["bright_peak_abs_error"] = float(np.max(bright_abs))
        metrics["bright_local_integral_signed_relative_error"] = relative_integral
        metrics["false_bright_structure_rate"] = false_rate
    else:
        metrics["bright_pixel_mae"] = None
        metrics["bright_peak_abs_error"] = None
        metrics["bright_local_integral_signed_relative_error"] = None
        metrics["false_bright_structure_rate"] = None

    # 固定全图 residual 的频域分段，零频/DC bin 单独排除。
    spectrum = np.fft.fftshift(np.fft.fft2(error))
    power = np.abs(spectrum) ** 2 / float(error.size)
    yy, xx = np.mgrid[-0.5:0.5:complex(0, error.shape[0]), -0.5:0.5:complex(0, error.shape[1])]
    radius = np.sqrt(xx * xx + yy * yy)
    metrics["residual_low_frequency_energy"] = float(np.mean(power[(radius > 0) & (radius <= 0.125)]))
    metrics["residual_high_frequency_energy"] = float(np.mean(power[radius > 0.25]))
    metrics["residual_total_energy"] = float(np.mean(error * error, dtype=np.float64))
    return metrics


def evaluate_csd_decomposition(
    output: PhaseKOutput,
    reference: Any,
    *,
    intensity_threshold: float = 1e-4,
) -> dict[str, float | None]:
    if output.coarse is None or output.proportions is None:
        raise ValueError("CSD 诊断需要 coarse 与 proportions 输出")
    if isinstance(reference, torch.Tensor):
        reference_array = reference.detach().float().cpu().numpy()
    else:
        reference_array = np.asarray(reference, dtype=np.float32)
    if reference_array.ndim == 4 and reference_array.shape[:2] == (1, 1):
        reference_image = reference_array[0, 0]
    elif reference_array.ndim == 2:
        reference_image = reference_array
    else:
        raise ValueError("reference 必须是二维单图或 [1,1,H,W]")
    truth = torch.from_numpy(np.asarray(reference_image, dtype=np.float32))[None, None]
    target_c, target_p, valid = decompose_subpixels(truth, intensity_threshold=intensity_threshold)
    pred_c = output.coarse.detach().float().cpu()
    pred_p = output.proportions.detach().float().cpu()
    if pred_c.shape != target_c.shape or pred_p.shape != target_p.shape:
        raise ValueError("CSD 输出尺寸与 reference 分解不匹配")
    if not torch.isfinite(pred_c).all().item() or not torch.isfinite(pred_p).all().item():
        raise ValueError("CSD 输出必须为 finite")
    valid_pixels = valid.expand_as(target_p)
    p_error = torch.abs(pred_p - target_p)[valid_pixels]
    p_cross_entropy = -(target_p * torch.log(pred_p.clamp_min(1e-8))).sum(dim=1, keepdim=True)[valid].mean() if bool(valid.any()) else torch.tensor(0.0)
    predicted_hr = output.prediction.detach().float().cpu()
    ref = truth[0, 0].numpy()
    prediction_metrics = evaluate_phase_k(predicted_hr[0, 0].numpy(), ref)
    true_coarse_predicted_proportion = reconstruct_subpixels(target_c, pred_p)
    predicted_coarse_true_proportion = reconstruct_subpixels(pred_c, target_p)
    oracle_c_metrics = evaluate_phase_k(true_coarse_predicted_proportion[0, 0].numpy(), ref)
    oracle_p_metrics = evaluate_phase_k(predicted_coarse_true_proportion[0, 0].numpy(), ref)
    return {
        "coarse_mae": float(torch.mean(torch.abs(pred_c - target_c)).item()),
        "coarse_rmse": float(torch.sqrt(torch.mean((pred_c - target_c) ** 2)).item()),
        "proportion_mae": float(p_error.mean().item()) if p_error.numel() else None,
        "proportion_cross_entropy": float(p_cross_entropy.item()),
        "valid_proportion_fraction": float(valid.float().mean().item()),
        "prediction_psnr_db": prediction_metrics["psnr_db"],
        "true_coarse_predicted_proportion_psnr_db": oracle_c_metrics["psnr_db"],
        "predicted_coarse_true_proportion_psnr_db": oracle_p_metrics["psnr_db"],
    }
