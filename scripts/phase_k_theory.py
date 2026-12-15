"""Phase K 的强度/子像元比例分解及合成监督统计工具。"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _validate_intensity(image: torch.Tensor, name: str) -> None:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"{name} 必须是 torch.Tensor")
    if image.ndim != 4 or image.shape[1] != 1 or min(image.shape) < 1:
        raise ValueError(f"{name} 必须为非空 [B,1,H,W]")
    if not image.is_floating_point():
        raise TypeError(f"{name} 必须使用浮点 dtype")
    if not torch.isfinite(image).all().item():
        raise ValueError(f"{name} 必须为 finite")
    if (image < 0).any().item():
        raise ValueError(f"{name} 强度必须 non-negative")


def decompose_subpixels(
    high_resolution: torch.Tensor,
    *,
    intensity_threshold: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """分解 2×2 HR 子块，比例通道顺序为 TL、TR、BL、BR。

    返回面积平均 ``C``、归一化比例 ``P`` 与 ``sum(block)>threshold`` 掩膜。
    零块的比例为全零；非零但低能量块保留可重建比例，同时从比例监督掩膜排除。
    输出采用 FP32，以稳定近零块和混合精度损失。
    """
    _validate_intensity(high_resolution, "high_resolution")
    if high_resolution.shape[-2] % 2 or high_resolution.shape[-1] % 2:
        raise ValueError("high_resolution 的空间尺寸必须为偶数")
    if not math.isfinite(intensity_threshold) or intensity_threshold < 0:
        raise ValueError("intensity_threshold 必须是非负有限数")

    image = high_resolution.float()
    subpixels = torch.cat(
        (
            image[..., 0::2, 0::2],
            image[..., 0::2, 1::2],
            image[..., 1::2, 0::2],
            image[..., 1::2, 1::2],
        ),
        dim=1,
    )
    total = subpixels.sum(dim=1, keepdim=True)
    coarse = total * 0.25
    proportions = torch.where(
        total > 0,
        subpixels / total.clamp_min(torch.finfo(torch.float32).tiny),
        torch.zeros_like(subpixels),
    )
    valid = total > float(intensity_threshold)
    return coarse, proportions, valid


def reconstruct_subpixels(
    coarse: torch.Tensor,
    proportions: torch.Tensor,
) -> torch.Tensor:
    """用 ``X_k=4*C*P_k`` 与相同 TL、TR、BL、BR 顺序重建 HR。"""
    if not isinstance(coarse, torch.Tensor) or not isinstance(proportions, torch.Tensor):
        raise TypeError("coarse 和 proportions 必须是 torch.Tensor")
    if coarse.ndim != 4 or coarse.shape[1] != 1 or min(coarse.shape) < 1:
        raise ValueError("coarse 必须为非空 [B,1,H,W]")
    expected = (coarse.shape[0], 4, coarse.shape[2], coarse.shape[3])
    if tuple(proportions.shape) != expected:
        raise ValueError(f"proportions 必须具有形状 {expected}")
    if not coarse.is_floating_point() or not proportions.is_floating_point():
        raise TypeError("coarse 和 proportions 必须使用浮点 dtype")
    c = coarse.float()
    p = proportions.float()
    if not torch.isfinite(c).all().item() or not torch.isfinite(p).all().item():
        raise ValueError("coarse 和 proportions 必须为 finite")
    if (c < 0).any().item() or (p < 0).any().item():
        raise ValueError("coarse 与 proportions 必须 non-negative")
    mass = p.sum(dim=1, keepdim=True)
    normalized = torch.isclose(mass, torch.ones_like(mass), atol=2e-5, rtol=2e-5)
    empty = torch.isclose(mass, torch.zeros_like(mass), atol=2e-7, rtol=0)
    if not (normalized | empty).all().item():
        raise ValueError("每个 proportions block 必须归一化为 1 或全零")
    return F.pixel_shuffle(4.0 * c * p, upscale_factor=2)


def monte_carlo_supervision(
    *,
    true_intensity: float,
    prediction: float,
    looks: int,
    noisy_draws: int = 100_000,
    reference_replicates: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """检验 noisy-target 梯度均值/方差与理论值；仅使用合成标量真值。"""
    import numpy as np

    if not math.isfinite(true_intensity) or true_intensity <= 0:
        raise ValueError("true_intensity 必须为正有限值")
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError("prediction 必须为正有限值")
    if isinstance(looks, bool) or looks not in {1, 2, 4, 8}:
        raise ValueError("looks 必须属于 {1,2,4,8}")
    if noisy_draws < 1000 or reference_replicates < 1:
        raise ValueError("Monte Carlo 样本数不足")

    rng = np.random.default_rng(int(seed))
    targets = true_intensity * rng.gamma(
        shape=float(looks), scale=1.0 / float(looks), size=int(noisy_draws)
    )
    mse_gradients = 2.0 * (float(prediction) - targets)
    four_targets = true_intensity * rng.gamma(
        shape=float(looks),
        scale=1.0 / float(looks),
        size=(int(noisy_draws), int(reference_replicates)),
    )
    averaged_gradients = 2.0 * (float(prediction) - four_targets.mean(axis=1))
    gamma_gradients_at_truth = float(looks) * (
        1.0 / float(true_intensity) - targets / float(true_intensity) ** 2
    )
    return {
        "true_intensity": float(true_intensity),
        "prediction": float(prediction),
        "looks": float(looks),
        "noisy_draws": float(noisy_draws),
        "reference_replicates": float(reference_replicates),
        "clean_mse_gradient": 2.0 * (float(prediction) - float(true_intensity)),
        "noisy_mse_gradient_mean": float(mse_gradients.mean()),
        "noisy_mse_gradient_variance": float(mse_gradients.var(ddof=1)),
        "noisy_mse_gradient_variance_theory": 4.0 * float(true_intensity) ** 2 / float(looks),
        "four_reference_gradient_variance_theory": 4.0 * float(true_intensity) ** 2 / (float(looks) * float(reference_replicates)),
        "four_reference_gradient_variance_empirical": float(averaged_gradients.var(ddof=1)),
        "clean_l1_gradient": float(np.sign(float(prediction) - float(true_intensity))),
        "noisy_l1_gradient_mean": float(np.sign(float(prediction) - targets).mean()),
        "gamma_nll_gradient_at_truth_mean": float(gamma_gradients_at_truth.mean()),
        "gamma_nll_gradient_at_truth_variance": float(gamma_gradients_at_truth.var(ddof=1)),
    }
