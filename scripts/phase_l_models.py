"""Phase L 单阶段网络与两阶段 DN→SR 组件。"""
from __future__ import annotations

import torch
from torch import nn

from experiments.phase_g_sar_jdsr_20261201.task_a_models_baseline import build_edsr
from scripts.phase_k_models import build_phase_k_model


_ARCHITECTURES = {
    "Direct-HR": "direct_hr",
    "EDSR-Joint": "edsr_joint",
    "DN→SR": "dn_sr_cascade",
}


class PhaseLConditionedOutputAffine(nn.Module):
    """以退化向量调节全局输出增益和偏置的条件模型候选。"""

    def __init__(self, backbone: nn.Module, condition_dim: int = 8, hidden_features: int = 32) -> None:
        super().__init__()
        if isinstance(condition_dim, bool) or condition_dim < 1 or hidden_features < 2:
            raise ValueError("condition_dim 与 hidden_features 必须为正整数")
        self.backbone = backbone
        self.condition_dim = int(condition_dim)
        self.conditioner = nn.Sequential(
            nn.Linear(self.condition_dim, hidden_features),
            nn.Tanh(),
            nn.Linear(hidden_features, 2),
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, inputs: torch.Tensor, condition_vectors: torch.Tensor) -> torch.Tensor:
        if condition_vectors.ndim != 2 or condition_vectors.shape != (len(inputs), self.condition_dim):
            raise ValueError(f"condition_vectors 必须为 [B,{self.condition_dim}]")
        if not torch.isfinite(condition_vectors).all().item():
            raise ValueError("condition_vectors 必须为 finite")
        values = self.conditioner(condition_vectors.to(device=inputs.device, dtype=inputs.dtype))
        raw_prediction = self.backbone(inputs)
        prediction = getattr(raw_prediction, "prediction", raw_prediction)
        if not isinstance(prediction, torch.Tensor) or prediction.ndim != 4 or prediction.shape[1] != 1:
            raise ValueError("backbone prediction 必须为 [B,1,H,W]")
        gain = torch.exp(0.25 * torch.tanh(values[:, 0:1]))[:, :, None, None]
        bias = (0.05 * torch.tanh(values[:, 1:2]))[:, :, None, None]
        return prediction.float() * gain.float() + bias.float()


def build_phase_l_model(
    architecture: str,
    *,
    features: int = 32,
    blocks: int = 8,
) -> nn.Module:
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"未知 Phase L 架构：{architecture}")
    if features < 4 or blocks < 1:
        raise ValueError("features 必须至少为 4 且 blocks 必须为正数")
    return build_phase_k_model(
        _ARCHITECTURES[architecture],
        features=int(features),
        blocks=int(blocks),
    )


def build_dn_sr_stages(
    *,
    features: int = 32,
    blocks: int = 8,
) -> tuple[nn.Module, nn.Module]:
    """构建 LR denoiser 与 ×2 HR super-resolver，供独立阶段训练使用。"""
    if features < 1 or blocks < 1:
        raise ValueError("features 与 blocks 必须为正数")
    denoiser = build_edsr(scale=1, num_feat=int(features), num_blocks=int(blocks))
    super_resolver = build_edsr(scale=2, num_feat=int(features), num_blocks=int(blocks))
    return denoiser, super_resolver


def build_phase_l_conditioned_model(
    architecture: str,
    *,
    features: int = 32,
    blocks: int = 8,
    condition_dim: int = 8,
) -> PhaseLConditionedOutputAffine:
    backbone = build_phase_l_model(architecture, features=features, blocks=blocks)
    return PhaseLConditionedOutputAffine(backbone, condition_dim=condition_dim)
