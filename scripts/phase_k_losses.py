"""Phase K 的重建、强度/结构辅助和含噪监督损失。"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from scripts.phase_k_models import PhaseKOutput
from scripts.phase_k_theory import decompose_subpixels


_VALID_SUPERVISION = {"clean_l1", "clean_mse", "noisy_l1", "noisy_mse", "gamma_nll", "multi_noisy_mse"}


def _finite_pair(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("prediction 与 target 必须是 torch.Tensor")
    if prediction.shape != target.shape or prediction.numel() == 0:
        raise ValueError("prediction 与 target 必须具有相同非空形状")
    pred = prediction.float()
    truth = target.float()
    if not torch.isfinite(pred).all().item() or not torch.isfinite(truth).all().item():
        raise ValueError("prediction 与 target 必须为 finite")
    return pred, truth


def compute_csd_loss(
    output: PhaseKOutput,
    reference: torch.Tensor,
    *,
    lambda_coarse: float = 0.0,
    lambda_structure: float = 0.0,
    intensity_threshold: float = 1e-4,
) -> dict[str, torch.Tensor]:
    if output.coarse is None or output.proportions is None:
        raise ValueError("CSD loss 需要 coarse 与 proportions 输出")
    if not math.isfinite(lambda_coarse) or lambda_coarse < 0:
        raise ValueError("lambda_coarse 必须为非负有限值")
    if not math.isfinite(lambda_structure) or lambda_structure < 0:
        raise ValueError("lambda_structure 必须为非负有限值")
    prediction, truth = _finite_pair(output.prediction, reference)
    target_coarse, target_proportions, valid = decompose_subpixels(
        truth, intensity_threshold=intensity_threshold
    )
    coarse, target_coarse = _finite_pair(output.coarse, target_coarse)
    proportions, target_proportions = _finite_pair(output.proportions, target_proportions)
    if proportions.shape != target_proportions.shape:
        raise ValueError("proportions 尺寸与 HR 参考分解不匹配")
    if (proportions < 0).any().item():
        raise ValueError("proportions 必须 non-negative")

    pixel = F.l1_loss(prediction, truth)
    coarse_loss = F.l1_loss(coarse, target_coarse)
    log_p = torch.log(proportions.clamp_min(1e-8))
    per_block = -(target_proportions * log_p).sum(dim=1, keepdim=True)
    valid_float = valid.to(dtype=per_block.dtype)
    valid_count = valid_float.sum()
    structure_loss = (per_block * valid_float).sum() / valid_count.clamp_min(1.0)
    total = pixel + float(lambda_coarse) * coarse_loss + float(lambda_structure) * structure_loss
    return {
        "pixel": pixel,
        "coarse": coarse_loss,
        "structure": structure_loss,
        "valid_structure_fraction": valid_float.mean(),
        "total": total,
    }


def supervision_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    name: str,
    *,
    looks: int = 4,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    pred, truth = _finite_pair(prediction, target)
    if name not in _VALID_SUPERVISION:
        raise ValueError(f"未知 Phase K supervision loss：{name}")
    if name in {"clean_l1", "noisy_l1"}:
        return F.l1_loss(pred, truth)
    if name in {"clean_mse", "noisy_mse", "multi_noisy_mse"}:
        return F.mse_loss(pred, truth)
    if isinstance(looks, bool) or looks not in {1, 2, 4, 8}:
        raise ValueError("Gamma NLL 的 looks 必须属于 {1,2,4,8}")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon 必须为正有限值")
    if (pred <= 0).any().item():
        raise ValueError("Gamma NLL prediction 必须 strictly positive")
    if (truth < 0).any().item():
        raise ValueError("Gamma NLL target 必须 non-negative")
    return float(looks) * (torch.log(pred + float(epsilon)) + truth / (pred + float(epsilon))).mean()
