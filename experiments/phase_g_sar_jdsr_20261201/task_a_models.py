"""Task A single-channel model adapters for vendored BasicSR networks."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


_REPO_ROOT = Path(__file__).resolve().parents[2]
_BASICSR_ROOT = _REPO_ROOT / "BasicSR"
_BASICSR_PACKAGE_ROOT = _BASICSR_ROOT / "basicsr"
_VENDORED_ARCHITECTURES = None


def _import_vendored_architectures():
    global _VENDORED_ARCHITECTURES
    if _VENDORED_ARCHITECTURES is not None:
        return _VENDORED_ARCHITECTURES
    if not _BASICSR_PACKAGE_ROOT.is_dir():
        raise FileNotFoundError(f"vendored BasicSR package not found: {_BASICSR_PACKAGE_ROOT}")
    root = str(_BASICSR_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    # This checkout preserves the architecture source but omits BasicSR's
    # data package. Its top-level __init__ eagerly imports that missing package,
    # so register the same local package path without executing that eager init.
    existing_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "basicsr" or name.startswith("basicsr.")
    }
    for name in existing_modules:
        del sys.modules[name]
    try:
        package = types.ModuleType("basicsr")
        package.__file__ = str(_BASICSR_PACKAGE_ROOT / "__init__.py")
        package.__path__ = [str(_BASICSR_PACKAGE_ROOT)]
        package.__package__ = "basicsr"
        sys.modules["basicsr"] = package
        from basicsr.archs.edsr_arch import EDSR
        from basicsr.archs.swinir_arch import SwinIR

        for architecture in (EDSR, SwinIR):
            module_path = Path(sys.modules[architecture.__module__].__file__).resolve()
            if _BASICSR_ROOT not in module_path.parents:
                raise ImportError(f"loaded architecture outside vendored BasicSR: {module_path}")
        _VENDORED_ARCHITECTURES = (EDSR, SwinIR)
    finally:
        for name in tuple(sys.modules):
            if name == "basicsr" or name.startswith("basicsr."):
                del sys.modules[name]
        sys.modules.update(existing_modules)
    return _VENDORED_ARCHITECTURES


def _validate_image_tensor(image: torch.Tensor, name: str) -> None:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError(f"{name} must have shape [B, 1, H, W]")
    if min(image.shape[0], image.shape[2], image.shape[3]) < 1:
        raise ValueError(f"{name} dimensions must be positive")
    if not image.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if not torch.isfinite(image).all().item():
        raise ValueError(f"{name} must contain only finite values")


class ScaleCheckedModel(nn.Module):
    """Enforce a single-channel spatial-scale contract around an architecture."""

    def __init__(self, network: nn.Module, scale: int):
        super().__init__()
        if isinstance(scale, bool) or scale not in (1, 2):
            raise ValueError("Task A models support scale 1 or 2")
        self.network = network
        self.scale = int(scale)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _validate_image_tensor(image, "input")
        output = self.network(image)
        _validate_image_tensor(output, "output")
        expected = (image.shape[-2] * self.scale, image.shape[-1] * self.scale)
        if output.shape[-2:] != expected:
            raise RuntimeError(
                f"model output spatial shape {tuple(output.shape[-2:])} != expected {expected}"
            )
        return output


def build_edsr(scale: int = 2, num_feat: int = 32, num_blocks: int = 8) -> ScaleCheckedModel:
    """Create vendored EDSR with explicit one-channel unit-range statistics."""
    if isinstance(scale, bool) or scale not in (1, 2):
        raise ValueError("Task A EDSR supports scale 1 or 2")
    if num_feat < 1 or num_blocks < 1:
        raise ValueError("num_feat and num_blocks must be positive")
    EDSR, _ = _import_vendored_architectures()
    network = EDSR(
        num_in_ch=1,
        num_out_ch=1,
        num_feat=int(num_feat),
        num_block=int(num_blocks),
        upscale=int(scale),
        img_range=1.0,
        rgb_mean=(0.0, 0.0, 0.0),
    )
    # BasicSR's EDSR hard-codes a three-channel mean tensor even when the
    # convolution widths are configured for one channel.
    network.mean = torch.zeros(1, 1, 1, 1)
    return ScaleCheckedModel(network, scale)


def build_swinir(
    scale: int = 2,
    img_size: int = 32,
    embed_dim: int = 32,
    depths: tuple[int, ...] = (2, 2),
    num_heads: tuple[int, ...] = (2, 2),
    window_size: int = 4,
) -> ScaleCheckedModel:
    """Create a compact, one-channel vendored SwinIR task-adaptation model."""
    if isinstance(scale, bool) or scale not in (1, 2):
        raise ValueError("Task A SwinIR supports scale 1 or 2")
    if img_size < window_size or img_size % window_size:
        raise ValueError("img_size must be a positive multiple of window_size")
    if not depths or len(depths) != len(num_heads) or any(value < 1 for value in depths + num_heads):
        raise ValueError("depths and num_heads must be equal-length positive tuples")
    if embed_dim < 1 or any(embed_dim % heads for heads in num_heads):
        raise ValueError("embed_dim must be divisible by each positive attention head count")
    _, SwinIR = _import_vendored_architectures()
    network = SwinIR(
        img_size=int(img_size),
        patch_size=1,
        in_chans=1,
        embed_dim=int(embed_dim),
        depths=tuple(int(value) for value in depths),
        num_heads=tuple(int(value) for value in num_heads),
        window_size=int(window_size),
        drop_path_rate=0.0,
        upscale=int(scale),
        img_range=1.0,
        upsampler="pixelshuffledirect" if scale == 2 else "",
    )
    return ScaleCheckedModel(network, scale)


class _ResidualUnit(nn.Module):
    def __init__(self, num_feat: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1)
        self.activation = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + 0.1 * self.conv2(self.activation(self.conv1(features)))


class _M2SinglePath(nn.Module):
    """Single HR feature path with an upsampled input residual."""

    def __init__(self, num_feat: int, num_blocks: int):
        super().__init__()
        self.head = nn.Conv2d(1, num_feat, kernel_size=3, stride=1, padding=1)
        self.body = nn.Sequential(*[_ResidualUnit(num_feat) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(num_feat, 1, kernel_size=3, stride=1, padding=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(image, scale_factor=2.0, mode="bicubic", align_corners=False)
        features = self.body(self.head(base))
        return base + self.tail(features)


class _M3SharedMultiscale(nn.Module):
    """Shared encoder at LR/HR with one feature-level cross-scale fusion."""

    def __init__(self, num_feat: int, num_blocks: int):
        super().__init__()
        self.head = nn.Conv2d(1, num_feat, kernel_size=3, stride=1, padding=1)
        self.body = nn.Sequential(*[_ResidualUnit(num_feat) for _ in range(num_blocks)])
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * num_feat, num_feat, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.tail = nn.Conv2d(num_feat, 1, kernel_size=3, stride=1, padding=1)

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        return self.body(self.head(image))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(image, scale_factor=2.0, mode="bicubic", align_corners=False)
        coarse = self._encode(image)
        fine = self._encode(base)
        coarse_hr = F.interpolate(coarse, size=base.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fusion(torch.cat((fine, coarse_hr), dim=1))
        return base + self.tail(fused)


def build_m2_single_path(num_feat: int = 24, num_blocks: int = 8) -> ScaleCheckedModel:
    if num_feat < 1 or num_blocks < 1:
        raise ValueError("M2 num_feat and num_blocks must be positive")
    return ScaleCheckedModel(_M2SinglePath(num_feat=int(num_feat), num_blocks=int(num_blocks)), scale=2)


def build_m3_multiscale(num_feat: int = 24, num_blocks: int = 7) -> ScaleCheckedModel:
    if num_feat < 1 or num_blocks < 1:
        raise ValueError("M3 num_feat and num_blocks must be positive")
    return ScaleCheckedModel(_M3SharedMultiscale(num_feat=int(num_feat), num_blocks=int(num_blocks)), scale=2)


class DenoiseThenSR(nn.Module):
    """Run an LR denoiser followed by a scale-two SR model."""

    def __init__(self, denoiser: nn.Module, super_resolver: nn.Module):
        super().__init__()
        self.denoiser = denoiser
        self.super_resolver = super_resolver

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _validate_image_tensor(image, "input")
        denoised = self.denoiser(image)
        _validate_image_tensor(denoised, "denoiser output")
        if denoised.shape != image.shape:
            raise RuntimeError("DN→SR denoiser must preserve the LR tensor shape")
        output = self.super_resolver(denoised)
        _validate_image_tensor(output, "SR output")
        expected = (image.shape[0], 1, image.shape[-2] * 2, image.shape[-1] * 2)
        if tuple(output.shape) != expected:
            raise RuntimeError(f"DN→SR output shape {tuple(output.shape)} != expected {expected}")
        return output


class SRThenDenoise(nn.Module):
    """Run a scale-two noisy-input reconstructor followed by an HR denoiser."""

    def __init__(self, super_resolver: nn.Module, denoiser: nn.Module):
        super().__init__()
        self.super_resolver = super_resolver
        self.denoiser = denoiser

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _validate_image_tensor(image, "input")
        reconstructed = self.super_resolver(image)
        _validate_image_tensor(reconstructed, "SR output")
        expected = (image.shape[-2] * 2, image.shape[-1] * 2)
        if reconstructed.shape[-2:] != expected:
            raise RuntimeError(
                f"SR→DN intermediate shape {tuple(reconstructed.shape[-2:])} != expected {expected}"
            )
        output = self.denoiser(reconstructed)
        _validate_image_tensor(output, "denoiser output")
        if output.shape != reconstructed.shape:
            raise RuntimeError("SR→DN HR denoiser must preserve the HR tensor shape")
        return output


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable
