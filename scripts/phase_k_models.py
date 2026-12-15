"""Phase K 的单通道联合恢复网络及参数审计工具。"""
from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_g_sar_jdsr_20261201.task_a_models_baseline import (
    DenoiseThenSR,
    build_edsr,
    build_swinir,
)
from scripts.phase_k_theory import reconstruct_subpixels


class PhaseKOutput(NamedTuple):
    prediction: torch.Tensor
    coarse: torch.Tensor | None
    proportions: torch.Tensor | None


def _validate_input(image: torch.Tensor) -> None:
    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("input 必须具有 [B,1,H,W] 形状")
    if min(image.shape) < 1 or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("input 的空间尺寸必须为正偶数")
    if not image.is_floating_point():
        raise TypeError("input 必须是浮点张量")
    if not torch.isfinite(image).all().item():
        raise ValueError("input 必须为 finite")
    if (image < 0).any().item():
        raise ValueError("input 强度必须 non-negative")


class ResidualBlock(nn.Module):
    def __init__(self, features: int, residual_scale: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, padding=1)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1)
        self.activation = nn.ReLU(inplace=True)
        self.residual_scale = float(residual_scale)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = self.conv2(self.activation(self.conv1(value)))
        return value + self.residual_scale * residual


class SharedEDSRTrunk(nn.Module):
    def __init__(self, features: int = 32, blocks: int = 8) -> None:
        super().__init__()
        if features < 4 or blocks < 1:
            raise ValueError("features 必须至少为 4 且 blocks 必须为正数")
        self.head = nn.Conv2d(1, features, 3, padding=1)
        self.body = nn.Sequential(*(ResidualBlock(features) for _ in range(blocks)))
        self.body_tail = nn.Conv2d(features, features, 3, padding=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.head(image)
        return feature + self.body_tail(self.body(feature))


class DirectHRNet(nn.Module):
    """容量可匹配的直接 2× HR 子像元回归基线。"""
    def __init__(self, features: int = 32, blocks: int = 8) -> None:
        super().__init__()
        self.trunk = SharedEDSRTrunk(features, blocks)
        self.output = nn.Conv2d(features, 4, 3, padding=1)
        nn.init.constant_(self.output.bias, -0.9)

    def forward(self, image: torch.Tensor) -> PhaseKOutput:
        _validate_input(image)
        phase_intensity = F.softplus(self.output(self.trunk(image)).float())
        prediction = F.pixel_shuffle(phase_intensity, upscale_factor=2)
        return PhaseKOutput(prediction, None, None)


class CSDJDSR(nn.Module):
    """粗尺度平均强度与归一化 2×2 子像元结构分解模型。"""
    def __init__(self, features: int = 32, blocks: int = 8) -> None:
        super().__init__()
        self.trunk = SharedEDSRTrunk(features, blocks)
        self.coarse_feature = nn.Sequential(
            nn.Conv2d(features, 16, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.coarse_output = nn.Conv2d(16, 1, 1)
        self.structure_interaction = nn.Sequential(
            nn.Conv2d(features + 16, 32, 1),
            nn.ReLU(inplace=True),
        )
        self.structure_output = nn.Conv2d(32, 4, 3, padding=1)
        nn.init.constant_(self.coarse_output.bias, -0.9)

    def forward(self, image: torch.Tensor) -> PhaseKOutput:
        _validate_input(image)
        shared = self.trunk(image)
        coarse_feature = self.coarse_feature(shared)
        coarse = F.softplus(self.coarse_output(coarse_feature).float()) + 1e-6
        logits = self.structure_output(self.structure_interaction(torch.cat((shared, coarse_feature), dim=1)))
        proportions = torch.softmax(logits.float(), dim=1)
        prediction = reconstruct_subpixels(coarse, proportions)
        return PhaseKOutput(prediction, coarse, proportions)


class TensorAdapter(nn.Module):
    def __init__(self, network: nn.Module) -> None:
        super().__init__()
        self.network = network

    def forward(self, image: torch.Tensor) -> PhaseKOutput:
        _validate_input(image)
        prediction = self.network(image).float()
        return PhaseKOutput(prediction, None, None)


def build_phase_k_model(
    name: str,
    *,
    features: int = 32,
    blocks: int = 8,
) -> nn.Module:
    if name == "direct_hr":
        return DirectHRNet(features=features, blocks=blocks)
    if name == "csd_jdsr":
        return CSDJDSR(features=features, blocks=blocks)
    if name == "edsr_joint":
        return TensorAdapter(build_edsr(scale=2, num_feat=features, num_blocks=blocks))
    if name == "swinir_joint":
        if features % 2:
            raise ValueError("SwinIR features 必须能被注意力头数整除")
        heads = (2, 2)
        return TensorAdapter(
            build_swinir(
                scale=2,
                img_size=32,
                embed_dim=features,
                depths=(2, 2),
                num_heads=heads,
                window_size=4,
            )
        )
    if name == "dn_sr_cascade":
        denoiser = build_edsr(scale=1, num_feat=features, num_blocks=blocks)
        super_resolver = build_edsr(scale=2, num_feat=features, num_blocks=blocks)
        return TensorAdapter(DenoiseThenSR(denoiser, super_resolver))
    raise ValueError(f"不支持的 Phase K 模型：{name}")


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return int(total), int(trainable)


def estimate_convolution_macs(
    model: nn.Module,
    *,
    input_shape: tuple[int, int, int, int] = (1, 1, 64, 64),
) -> dict[str, object]:
    """通过真实前向 hook 累计 Conv2d MACs；不把不支持算子伪报成总 FLOPs。"""
    if len(input_shape) != 4 or input_shape[0] < 1 or input_shape[1] != 1 or min(input_shape[2:]) < 1:
        raise ValueError("input_shape 必须是正尺寸 [B,1,H,W]")
    unsupported = [module.__class__.__name__ for module in model.modules() if isinstance(module, nn.Linear)]
    if unsupported:
        raise ValueError("模型包含 Linear/注意力算子，当前 Conv2d hook 不能给出完整 MACs")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    dtype = next(model.parameters()).dtype if any(True for _ in model.parameters()) else torch.float32
    totals = {"macs": 0, "conv_calls": 0}
    handles = []

    def count_conv(module: nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        kernel = module.kernel_size[0] * module.kernel_size[1]
        per_output = kernel * (module.in_channels // module.groups)
        totals["macs"] += int(output.numel() * per_output)
        totals["conv_calls"] += 1

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(count_conv))
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            model(torch.zeros(input_shape, dtype=dtype, device=device))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    return {
        "input_shape": list(input_shape),
        "convolution_macs": int(totals["macs"]),
        "conv_calls_per_forward": int(totals["conv_calls"]),
        "coverage": "all Conv2d operations",
        "total_model_macs_claimed": False,
    }
