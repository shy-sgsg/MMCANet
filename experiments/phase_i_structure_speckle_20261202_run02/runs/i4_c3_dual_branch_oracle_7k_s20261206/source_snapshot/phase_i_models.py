"""Phase I model adapters and differentiable forward operator."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_g_sar_jdsr_20261201.task_a_models_baseline import build_edsr
from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import torch_forward_operator


class ConditionedEDSR(nn.Module):
    """EDSR with identity-initialized FiLM controlled by log looks."""

    def __init__(self, *, num_feat: int = 32, num_blocks: int = 8, conditioner_hidden: int = 16, conditioned: bool = True):
        super().__init__()
        wrapped = build_edsr(scale=2, num_feat=num_feat, num_blocks=num_blocks)
        self.network = wrapped.network
        self.scale = 2
        self.num_feat = int(num_feat)
        self.conditioned = bool(conditioned)
        self.conditioner_hidden = int(conditioner_hidden)
        self.conditioner_in = nn.Linear(1, conditioner_hidden)
        self.conditioner_out = nn.Linear(conditioner_hidden, 2 * num_feat)
        nn.init.zeros_(self.conditioner_out.weight)
        nn.init.zeros_(self.conditioner_out.bias)
        self.static_condition = nn.Parameter(torch.zeros(1, 1))

    def forward(self, image: torch.Tensor, looks: torch.Tensor | None = None) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 1 or not image.is_floating_point():
            raise ValueError("input must be floating tensor [B,1,H,W]")
        if not torch.isfinite(image).all():
            raise ValueError("input contains NaN or Inf")
        batch = image.shape[0]
        if self.conditioned:
            if looks is None or looks.shape not in {(batch,), (batch, 1)}:
                raise ValueError("conditioned EDSR requires one looks value per image")
            if torch.any(looks <= 0) or not torch.isfinite(looks).all():
                raise ValueError("looks values must be finite and positive")
            condition = torch.log(looks.reshape(batch, 1).to(image.dtype))
        else:
            condition = self.static_condition.expand(batch, 1)
        embedding = self.conditioner_out(F.relu(self.conditioner_in(condition)))
        gamma, beta = embedding.chunk(2, dim=1)
        mean = self.network.mean.to(dtype=image.dtype, device=image.device)
        x = (image - mean) * self.network.img_range
        features = self.network.conv_first(x)
        features = features * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        residual = self.network.conv_after_body(self.network.body(features))
        residual = residual + features
        output = self.network.conv_last(self.network.upsample(residual))
        output = output / self.network.img_range + mean
        if output.shape[-2:] != (image.shape[-2] * 2, image.shape[-1] * 2):
            raise RuntimeError("conditioned EDSR violated scale-two output contract")
        return output


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, *, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + 0.1 * self.body(value)


class SSDCNet(nn.Module):
    """Lightweight LR-domain structure/speckle feature collaboration candidate."""

    def __init__(self, channels: int = 32, blocks: int = 8, *, multiscale: bool = True, dual_branch: bool = True, conditioned: bool = False):
        super().__init__()
        self.channels = int(channels)
        self.scale = 2
        self.multiscale = bool(multiscale)
        self.dual_branch = bool(dual_branch)
        self.conditioned = bool(conditioned)
        input_ch = 1
        if conditioned:
            input_ch += 1
        self.head = nn.Conv2d(input_ch, channels, 3, padding=1)
        use_structure = self.multiscale or self.dual_branch
        self.structure3 = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True)) if use_structure else None
        self.structure5 = nn.Sequential(nn.Conv2d(channels, channels, 5, padding=2, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True)) if self.multiscale else None
        self.structure_dilated = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels), nn.Conv2d(channels, channels, 1), nn.ReLU(inplace=True)) if self.multiscale else None
        self.speckle = nn.Sequential(nn.Conv2d(channels + 3, channels, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True)) if self.dual_branch else None
        self.blocks = nn.Sequential(*[ResidualBlock(channels, dilation=1 + (i % 3 if multiscale else 0)) for i in range(blocks)])
        self.fusion = nn.Conv2d(channels * 2, channels, 1) if self.dual_branch else nn.Identity()
        self.structure_scale = nn.Parameter(torch.tensor(0.1)) if self.dual_branch else None
        self.speckle_scale = nn.Parameter(torch.tensor(0.1)) if self.dual_branch else None
        self.tail = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(channels, 4, 3, padding=1), nn.PixelShuffle(2))
        # The tail emits a 1-channel residual after PixelShuffle's 4x channel reduction.
        self.output_refine = nn.Conv2d(1, 1, 3, padding=1)

    def forward(self, image: torch.Tensor, looks: torch.Tensor | None = None) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1] != 1 or not torch.isfinite(image).all():
            raise ValueError("input must be finite [B,1,H,W]")
        base = image
        if self.conditioned:
            if looks is None or looks.shape[0] != image.shape[0]:
                raise ValueError("conditioned SSDCNet requires looks for each image")
            cond = torch.log(looks.reshape(-1, 1, 1, 1).to(image.dtype)).expand(-1, 1, image.shape[-2], image.shape[-1])
            base = torch.cat((image, cond), dim=1)
        features = self.head(base)
        if self.structure3 is None:
            structure = features
        else:
            structure = self.structure3(features)
            if self.multiscale:
                structure = structure + self.structure5(features) + self.structure_dilated(features)
        if not self.dual_branch:
            combined = features + structure if self.multiscale else features
        else:
            local_mean = F.avg_pool2d(F.pad(image, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
            local_square = F.avg_pool2d(F.pad(image.square(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)
            local_var = torch.clamp(local_square - local_mean.square(), min=0.0)
            local_cv = torch.sqrt(local_var + 1e-6) / (torch.abs(local_mean) + 1e-3)
            n = self.speckle(torch.cat((features, local_mean, local_var, local_cv), dim=1))
            combined = self.fusion(torch.cat((features + self.structure_scale * structure, self.speckle_scale * n), dim=1))
        hidden = self.blocks(combined) + combined
        residual = self.output_refine(self.tail(hidden))
        return F.interpolate(image, scale_factor=2, mode="bilinear", align_corners=False) + residual


def count_parameters(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
    }


def estimate_conv_macs(model: nn.Module, input_shape: tuple[int, int, int, int], device: torch.device) -> int:
    macs = 0
    hooks = []

    def add_conv(module: nn.Conv2d, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
        nonlocal macs
        batch, channels, height, width = output.shape
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels // module.groups)
        macs += int(batch * height * width * module.out_channels * kernel_ops)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(add_conv))
    model.eval()
    with torch.inference_mode():
        sample = torch.zeros(input_shape, device=device)
        if isinstance(model, (ConditionedEDSR, SSDCNet)) and model.conditioned:
            model(sample, torch.full((input_shape[0],), 4.0, device=device))
        else:
            model(sample)
    for hook in hooks:
        hook.remove()
    return macs
