"""Phase K 含噪参考条件偏差及场景/配准压力工具。"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage


def _mix_alpha(rho: float, std_first: float, std_second: float) -> float:
    if rho == 0.0:
        return 0.0
    odds = rho / math.sqrt(max(1.0 - rho * rho, 1e-12))
    return odds * std_second / max(std_first + odds * std_second, 1e-12)


def simulate_reference_supervision_bias(
    *,
    true_intensity: float,
    looks: int,
    rho: float,
    delta: float,
    samples: int = 250_000,
    seed: int = 0,
    local_change_fraction: float = 0.0,
    local_change_scale: float = 1.0,
) -> dict[str, Any]:
    """蒙特卡洛测量 `E[R|Y]` 何时偏离 clean intensity。"""
    if not math.isfinite(true_intensity) or true_intensity <= 0:
        raise ValueError("true_intensity 必须为正有限值")
    if isinstance(looks, bool) or looks not in {1, 2, 4, 8}:
        raise ValueError("looks 必须属于 {1,2,4,8}")
    if not math.isfinite(rho) or not 0 <= rho < 1:
        raise ValueError("rho 必须位于 [0,1)")
    if not math.isfinite(delta) or delta <= -1:
        raise ValueError("delta 必须大于 -1")
    if samples < 1000:
        raise ValueError("samples 至少为 1000")
    if not math.isfinite(local_change_fraction) or not 0 <= local_change_fraction <= 1:
        raise ValueError("local_change_fraction 必须位于 [0,1]")
    if not math.isfinite(local_change_scale) or local_change_scale <= 0:
        raise ValueError("local_change_scale 必须为正有限值")

    rng = np.random.default_rng(int(seed))
    input_noise = rng.gamma(float(looks), 1.0 / float(looks), size=int(samples))
    independent = rng.gamma(float(looks), 1.0 / float(looks), size=int(samples))
    alpha = _mix_alpha(float(rho), float(input_noise.std()), float(independent.std()))
    target_noise = alpha * input_noise + (1.0 - alpha) * independent
    if local_change_fraction > 0:
        changed = rng.random(int(samples)) < float(local_change_fraction)
        target_scene_scale = np.where(changed, float(local_change_scale), 1.0)
    else:
        target_scene_scale = np.ones(int(samples), dtype=np.float64)
    target = float(true_intensity) * (1.0 + float(delta)) * target_scene_scale * target_noise
    quantiles = np.quantile(input_noise, np.linspace(0.0, 1.0, 11))
    conditional_ratios: list[float] = []
    for index in range(10):
        mask = (input_noise >= quantiles[index]) & (
            input_noise <= quantiles[index + 1] if index == 9 else input_noise < quantiles[index + 1]
        )
        conditional_ratios.append(float(np.mean(target[mask]) / float(true_intensity)))
    mean_ratio = float(np.mean(target, dtype=np.float64) / float(true_intensity))
    gamma_gradient = float(looks) * (
        1.0 / float(true_intensity) - float(np.mean(target, dtype=np.float64)) / float(true_intensity) ** 2
    )
    return {
        "true_intensity": float(true_intensity),
        "looks": float(looks),
        "rho_requested": float(rho),
        "empirical_noise_correlation": float(np.corrcoef(input_noise, target_noise)[0, 1]),
        "delta_global": float(delta),
        "local_change_fraction": float(local_change_fraction),
        "local_change_scale": float(local_change_scale),
        "reference_target_mean_ratio": mean_ratio,
        "relative_target_mean_bias": mean_ratio - 1.0,
        "conditional_target_mean_ratio_by_input_noise_decile": conditional_ratios,
        "conditional_target_mean_ratio_range": max(conditional_ratios) - min(conditional_ratios),
        "mse_gradient_at_truth_mean": 2.0 * (float(true_intensity) - float(np.mean(target, dtype=np.float64))),
        "gamma_nll_gradient_at_truth_mean": gamma_gradient,
        "noisy_target_median_ratio": float(np.median(target) / float(true_intensity)),
        "target_samples": int(samples),
        "reference_noise_mixture_alpha": float(alpha),
        "noise_distribution": "gamma" if rho == 0.0 else "correlated_gamma_mixture",
    }


def perturb_reference(
    reference: Any,
    *,
    global_scale: float = 1.0,
    local_change: tuple[slice, slice, float] | None = None,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> np.ndarray:
    image = np.asarray(reference, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 1 or not np.isfinite(image).all():
        raise ValueError("reference 必须是 finite 二维图像")
    if not math.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global_scale 必须为正有限值")
    if not math.isfinite(shift_x) or not math.isfinite(shift_y):
        raise ValueError("shift 必须为有限值")
    shifted = ndimage.shift(
        image, shift=(float(shift_y), float(shift_x)), order=1, mode="reflect", prefilter=False
    )
    changed = shifted * float(global_scale)
    if local_change is not None:
        rows, columns, scale = local_change
        if not math.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError("local_change scale 必须为正有限值")
        changed = changed.copy()
        changed[rows, columns] *= float(scale)
    return np.clip(changed, 0.0, 1.0).astype(np.float32)


def perturb_supervision_target(
    target: Any,
    *,
    global_scale: float = 1.0,
    local_change: tuple[slice, slice, float] | None = None,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
) -> np.ndarray:
    """扰动含噪监督目标并保留 Gamma realization 的大于 1 强度值。"""
    image = np.asarray(target, dtype=np.float32)
    if image.ndim != 2 or min(image.shape) < 1 or not np.isfinite(image).all():
        raise ValueError("target 必须是 finite 二维图像")
    if not math.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global_scale 必须为正有限值")
    if not math.isfinite(shift_x) or not math.isfinite(shift_y):
        raise ValueError("shift 必须为有限值")
    shifted = ndimage.shift(
        image, shift=(float(shift_y), float(shift_x)), order=1, mode="reflect", prefilter=False
    )
    changed = shifted * float(global_scale)
    if local_change is not None:
        rows, columns, scale = local_change
        if not math.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError("local_change scale 必须为正有限值")
        changed = changed.copy()
        changed[rows, columns] *= float(scale)
    if not np.isfinite(changed).all():
        raise ValueError("扰动后的 noisy target 必须保持有限")
    return changed.astype(np.float32)
