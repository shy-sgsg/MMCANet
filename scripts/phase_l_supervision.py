"""多参考含噪监督、RRNS 候选权重与方差理论工具。"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def _validate_references(references: torch.Tensor) -> None:
    if not isinstance(references, torch.Tensor) or references.ndim != 5:
        raise ValueError("references 必须为 [B,R,1,H,W] Tensor")
    if references.shape[1] < 1 or references.shape[2] != 1 or min(references.shape[0], *references.shape[-2:]) < 1:
        raise ValueError("references 的 B、R、H、W 必须为正，通道数必须为 1")
    if not references.is_floating_point() or not torch.isfinite(references).all().item():
        raise ValueError("references 必须为 finite 浮点张量")


def _valid_mask(references: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if valid_mask is None:
        return torch.ones_like(references, dtype=torch.bool)
    mask = torch.as_tensor(valid_mask, device=references.device, dtype=torch.bool)
    if mask.shape != references.shape:
        try:
            mask = torch.broadcast_to(mask, references.shape)
        except RuntimeError as exc:
            raise ValueError("valid_mask 必须可广播到 references 形状") from exc
    if not mask.any(dim=1).all().item():
        raise ValueError("每个输出像素必须至少有一个有效参考")
    return mask


def _normalized_weights(weights: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = torch.as_tensor(weights, device=mask.device, dtype=torch.float32)
    if values.shape != mask.shape:
        try:
            values = torch.broadcast_to(values, mask.shape)
        except RuntimeError as exc:
            raise ValueError("weights 必须可广播到 [B,R,1,H,W]") from exc
    if not torch.isfinite(values).all().item() or (values < 0).any().item():
        raise ValueError("weights 必须为非负 finite 数值")
    values = values.masked_fill(~mask, 0.0)
    denominator = values.sum(dim=1, keepdim=True)
    if (denominator <= 0).any().item():
        raise ValueError("每个输出像素的有效参考权重之和必须大于零")
    return values / denominator


def equal_reference_weights(
    references: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    _validate_references(references)
    mask = _valid_mask(references, valid_mask)
    return _normalized_weights(torch.ones_like(references, dtype=torch.float32), mask)


def reliability_reference_weights(
    references: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    epsilon: float = 1e-4,
) -> torch.Tensor:
    """由逐像素跨参考稳健偏差构造候选权重；权重本身可能引入条件偏差。"""
    _validate_references(references)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature 必须为正 finite")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon 必须为正 finite")
    mask = _valid_mask(references, valid_mask)
    values = references.float().masked_fill(~mask, torch.nan)
    center = torch.nanmedian(values, dim=1, keepdim=True).values
    absolute_deviation = (references.float() - center).abs().masked_fill(~mask, torch.nan)
    dispersion = torch.nanmedian(absolute_deviation, dim=1, keepdim=True).values
    scale = (temperature * dispersion).clamp_min(epsilon)
    raw_weights = torch.exp(-absolute_deviation / scale).masked_fill(~mask, 0.0)
    return _normalized_weights(raw_weights, mask)


def estimate_reference_change_mask(
    references: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    robust_z: float = 4.0,
    dilation_size: int = 3,
    epsilon: float = 0.02,
) -> torch.Tensor:
    """从参考间最大相对偏差估计候选变化区；不是经校准的变化检测器。"""
    _validate_references(references)
    if not math.isfinite(robust_z) or robust_z <= 0.0:
        raise ValueError("robust_z 必须为正 finite")
    if isinstance(dilation_size, bool) or not isinstance(dilation_size, int) or dilation_size < 1 or dilation_size % 2 == 0:
        raise ValueError("dilation_size 必须为正奇数")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon 必须为正 finite")
    mask = _valid_mask(references, valid_mask)
    values = references.float().masked_fill(~mask, torch.nan)
    center = torch.nanmedian(values, dim=1).values
    deviation = (references.float() - center.unsqueeze(1)).abs().masked_fill(~mask, torch.nan)
    maximum_relative_deviation = torch.nan_to_num(deviation, nan=0.0).amax(dim=1) / (center.abs() + epsilon)
    output = torch.zeros_like(maximum_relative_deviation, dtype=torch.bool)
    for batch_index in range(references.shape[0]):
        values_i = maximum_relative_deviation[batch_index][mask[batch_index].any(dim=0)].float()
        if values_i.numel() < 8:
            raise ValueError("每组至少需要 8 个有效像素以估计变化阈值")
        median = values_i.median()
        mad = (values_i - median).abs().median()
        threshold = median + robust_z * 1.4826 * mad
        output[batch_index] = maximum_relative_deviation[batch_index] > threshold
    if dilation_size > 1:
        output = torch.nn.functional.max_pool2d(
            output.float(), kernel_size=dilation_size, stride=1, padding=dilation_size // 2
        ).bool()
    return output


def oracle_reliability_weights(
    references: torch.Tensor,
    reference_clean: torch.Tensor,
    clean_target: torch.Tensor,
    *,
    looks: int,
    change_tolerance: float = 1e-6,
    epsilon: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """用已知无噪参考场景和 Gamma 方差构造仅用于机制诊断的 oracle。"""
    _validate_references(references)
    if reference_clean.shape != references.shape:
        raise ValueError("reference_clean 必须与 references 形状相同")
    if clean_target.shape != (references.shape[0], 1, *references.shape[-2:]):
        raise ValueError("clean_target 必须为 [B,1,H,W]")
    _validate_references(reference_clean)
    if not torch.isfinite(clean_target).all().item():
        raise ValueError("clean_target 必须为 finite")
    if isinstance(looks, bool) or not isinstance(looks, int) or looks < 1:
        raise ValueError("looks 必须为正整数")
    if not math.isfinite(change_tolerance) or change_tolerance < 0.0:
        raise ValueError("change_tolerance 必须为 non-negative finite")
    if not math.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon 必须为正 finite")
    expected = clean_target.float().unsqueeze(1)
    stable = (reference_clean.float() - expected).abs() <= change_tolerance
    loss_mask = stable.any(dim=1)
    raw = float(looks) / (reference_clean.float().square() + epsilon)
    raw = raw.masked_fill(~stable, 0.0)
    no_valid = ~loss_mask.unsqueeze(1)
    raw = torch.where(no_valid, torch.ones_like(raw), raw)
    weights = _normalized_weights(raw, torch.ones_like(raw, dtype=torch.bool))
    return weights, loss_mask


def combine_reference_targets(
    references: torch.Tensor,
    *,
    method: str = "mean",
    valid_mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    trim_fraction: float = 0.2,
    temperature: float = 1.0,
    epsilon: float = 1e-4,
) -> torch.Tensor:
    """构造等权、稳健统计或可靠性加权的单个 MSE 监督目标。"""
    _validate_references(references)
    mask = _valid_mask(references, valid_mask)
    if method == "mean":
        selected_weights = equal_reference_weights(references, valid_mask=mask)
        return (references.float() * selected_weights).sum(dim=1)
    if method == "median":
        return torch.nanmedian(references.float().masked_fill(~mask, torch.nan), dim=1).values
    if method == "trimmed_mean":
        if not math.isfinite(trim_fraction) or not 0.0 <= trim_fraction < 0.5:
            raise ValueError("trim_fraction 必须位于 [0,0.5)")
        sorted_values = references.float().masked_fill(~mask, torch.inf).sort(dim=1).values
        valid_count = mask.sum(dim=1, keepdim=True)
        trim_count = torch.floor(valid_count.float() * trim_fraction).to(torch.int64)
        rank = torch.arange(references.shape[1], device=references.device).view(1, -1, 1, 1, 1)
        keep = (rank >= trim_count) & (rank < valid_count - trim_count)
        selected = sorted_values.masked_fill(~keep, 0.0)
        return selected.sum(dim=1) / keep.sum(dim=1).clamp_min(1)
    if method == "reliability":
        selected_weights = (
            reliability_reference_weights(
                references,
                valid_mask=mask,
                temperature=temperature,
                epsilon=epsilon,
            )
            if weights is None
            else _normalized_weights(weights, mask)
        )
        return (references.float() * selected_weights).sum(dim=1)
    if method == "oracle":
        if weights is None:
            raise ValueError("oracle method 仅用于诊断，必须显式提供已知 oracle weights")
        selected_weights = _normalized_weights(weights, mask)
        return (references.float() * selected_weights).sum(dim=1)
    raise ValueError(f"未知参考融合方法：{method}")


def reference_mean_variance(
    *,
    variance: float,
    reference_count: int,
    pairwise_correlation: float = 0.0,
) -> float:
    """等方差、等相关参考均值的理论方差；参考偏差不包含在此式中。"""
    if not math.isfinite(variance) or variance < 0.0:
        raise ValueError("variance 必须为 non-negative finite")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int) or reference_count < 1:
        raise ValueError("reference_count 必须为正整数")
    if not math.isfinite(pairwise_correlation):
        raise ValueError("pairwise_correlation 必须为 finite")
    lower = -1.0 / (reference_count - 1) if reference_count > 1 else 0.0
    if not lower <= pairwise_correlation <= 1.0:
        raise ValueError("pairwise_correlation 超出等相关协方差矩阵的有效范围")
    return variance * (1.0 + (reference_count - 1) * pairwise_correlation) / reference_count


def simulate_reference_mean_variance(
    *,
    variance: float,
    reference_count: int,
    pairwise_correlation: float,
    trials: int = 100_000,
    seed: int = 0,
) -> float:
    """用等相关高斯噪声 Monte Carlo 核验理论方差。"""
    expected = reference_mean_variance(
        variance=variance,
        reference_count=reference_count,
        pairwise_correlation=pairwise_correlation,
    )
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 2:
        raise ValueError("trials 必须至少为 2")
    if not 0.0 <= pairwise_correlation <= 1.0:
        raise ValueError("Monte Carlo 实现要求 pairwise_correlation 位于 [0,1]")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    common = torch.randn((trials, 1), generator=generator)
    private = torch.randn((trials, reference_count), generator=generator)
    samples = math.sqrt(variance) * (
        math.sqrt(pairwise_correlation) * common
        + math.sqrt(max(0.0, 1.0 - pairwise_correlation)) * private
    )
    empirical = float(samples.mean(dim=1).var(unbiased=True).item())
    if not math.isfinite(empirical) or expected < 0.0:
        raise FloatingPointError("Monte Carlo reference variance 非有限")
    return empirical


def empirical_reference_gradient_variance(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    reference_bank: torch.Tensor,
    *,
    reference_count: int,
    draws: int = 32,
    seed: int = 0,
) -> dict[str, float | int]:
    """固定模型与 batch，重采样参考子集并统计 MSE 梯度坐标方差。"""
    _validate_references(reference_bank)
    if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4 or inputs.shape[1] != 1:
        raise ValueError("inputs 必须为 [B,1,H,W] Tensor")
    if len(inputs) != len(reference_bank) or not torch.isfinite(inputs).all().item():
        raise ValueError("inputs 与 reference_bank 组数必须一致且 finite")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int) or not 1 <= reference_count <= reference_bank.shape[1]:
        raise ValueError("reference_count 超出 reference_bank")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("draws 必须至少为 2")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model 必须包含可训练参数")
    device = parameters[0].device
    x = inputs.to(device=device, dtype=torch.float32)
    references = reference_bank.to(device=device, dtype=torch.float32)
    if references.shape[-2:] != (x.shape[-2] * 2, x.shape[-1] * 2):
        raise ValueError("reference_bank 必须与输入空间尺寸为 2×关系")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    gradients: list[torch.Tensor] = []
    was_training = model.training
    model.eval()
    try:
        for _ in range(draws):
            keys = torch.rand((len(x), references.shape[1]), generator=generator)
            selected = torch.argsort(keys, dim=1)[:, :reference_count].to(device)
            batch_indices = torch.arange(len(x), device=device)[:, None]
            target = references[batch_indices, selected].mean(dim=1)
            output = model(x)
            prediction = getattr(output, "prediction", output)
            if not isinstance(prediction, torch.Tensor) or prediction.shape != target.shape:
                raise ValueError("model prediction 与 reference target shape 不符")
            loss = F.mse_loss(prediction.float(), target)
            gradient = torch.autograd.grad(loss, parameters, retain_graph=False, create_graph=False)
            flat = torch.cat([value.detach().float().reshape(-1).cpu() for value in gradient])
            if not torch.isfinite(flat).all().item():
                raise FloatingPointError("reference 子集产生非有限梯度")
            gradients.append(flat)
    finally:
        model.train(was_training)
    matrix = torch.stack(gradients)
    coordinate_variance = matrix.var(dim=0, unbiased=True)
    norms = torch.linalg.vector_norm(matrix, dim=1)
    return {
        "draws": int(draws),
        "reference_count": int(reference_count),
        "coordinate_count": int(matrix.shape[1]),
        "mean_gradient_coordinate_variance": float(coordinate_variance.mean().item()),
        "max_gradient_coordinate_variance": float(coordinate_variance.max().item()),
        "mean_gradient_norm": float(norms.mean().item()),
        "gradient_norm_std": float(norms.std(unbiased=True).item()),
    }
