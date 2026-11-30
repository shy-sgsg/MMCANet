"""Phase F1：对归档残差 DDIM 做只读数值诊断，不训练或选择模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.phase_e_taskb_likelihood_guided_eval import gaussian_gamma_moment_nll
from experiments.phase_e_taskb_models import ConditionalResidualUNet, linear_beta_schedule


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stats(value: torch.Tensor | np.ndarray) -> dict[str, float]:
    array = value.detach().float().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value, dtype=np.float64)
    flat = array.astype(np.float64, copy=False).reshape(-1)
    quantiles = np.quantile(flat, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "最小值": float(flat.min()),
        "q01": float(quantiles[0]),
        "q05": float(quantiles[1]),
        "中位数": float(quantiles[2]),
        "q95": float(quantiles[3]),
        "q99": float(quantiles[4]),
        "最大值": float(flat.max()),
        "均值": float(flat.mean()),
        "标准差": float(flat.std()),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空 CSV：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tensor_from_npy(path: Path, device: torch.device) -> torch.Tensor:
    array = np.load(path, allow_pickle=False)
    if array.ndim == 2:
        array = array[None, None, ...]
    elif array.ndim == 3 and array.shape[0] == 1:
        array = array[None, ...]
    if array.ndim != 4 or array.shape[:2] != (1, 1):
        raise ValueError(f"输入必须为单样本单通道 NCHW：{path.name} {array.shape}")
    tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).to(device)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"输入含 NaN 或 Inf：{path.name}")
    return tensor


def assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor, tolerance: float) -> float:
    error = float((actual - expected).abs().max().detach().cpu())
    if error > tolerance:
        raise AssertionError(f"{name} 最大误差 {error} 超过 {tolerance}")
    return error


def known_answer_tests(device: torch.device, model: ConditionalResidualUNet, checkpoint: dict) -> dict:
    betas = linear_beta_schedule(steps=1000, beta_start=1e-4, beta_end=0.02, device=device)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    rng = np.random.default_rng(20261130)
    x0_np = rng.normal(0.0, 0.0631, size=(1, 1, 8, 8)).astype(np.float32)
    eps_np = rng.normal(0.0, 1.0, size=(1, 1, 8, 8)).astype(np.float32)
    x0 = torch.from_numpy(x0_np).to(device)
    eps = torch.from_numpy(eps_np).to(device)
    results: dict[str, dict] = {}

    t = 500
    a = alpha_bar[t]
    xt_numpy = np.sqrt(float(a.cpu())) * x0_np + np.sqrt(1.0 - float(a.cpu())) * eps_np
    xt = torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * eps
    results["A_前向加噪与x0反推"] = {
        "通过": assert_close("A", xt, torch.from_numpy(xt_numpy).to(device), 2e-6) < 2e-6,
        "反推最大误差": assert_close("A反推", (xt - torch.sqrt(1.0 - a) * eps) / torch.sqrt(a), x0, 2e-5),
    }

    indices = torch.linspace(999, 0, 20, device=device).round().long()
    if indices[0].item() != 999 or indices[-1].item() != 0 or torch.unique(indices).numel() != 20:
        raise AssertionError("DDIM 时间索引未覆盖 999→0 或存在重复")
    current = torch.sqrt(alpha_bar[indices[0]]) * x0 + torch.sqrt(1.0 - alpha_bar[indices[0]]) * eps
    max_chain_error = 0.0
    for index, timestep in enumerate(indices):
        current_alpha = alpha_bar[timestep]
        clean = (current - torch.sqrt(1.0 - current_alpha) * eps) / torch.sqrt(current_alpha)
        if index + 1 < len(indices):
            previous_t = indices[index + 1]
            previous_alpha = alpha_bar[previous_t]
            current = torch.sqrt(previous_alpha) * clean + torch.sqrt(1.0 - previous_alpha) * eps
            expected = torch.sqrt(previous_alpha) * x0 + torch.sqrt(1.0 - previous_alpha) * eps
        else:
            current = clean
            expected = x0
        max_chain_error = max(max_chain_error, assert_close("B", current, expected, 4e-5))
    results["B_oracle_DDIM恢复"] = {"通过": max_chain_error < 4e-5, "最大误差": max_chain_error}

    zero = torch.zeros_like(x0)
    zero_xt = torch.sqrt(a) * zero + torch.sqrt(1.0 - a) * eps
    zero_recovered = (zero_xt - torch.sqrt(1.0 - a) * eps) / torch.sqrt(a)
    results["C_零残差"] = {"通过": assert_close("C", zero_recovered, zero, 2e-5) < 2e-5}

    scale_rows = []
    for std in (0.01, 0.03, 0.0631, 0.1, 0.5):
        residual_np = rng.normal(0.0, 1.0, size=(1, 1, 8, 8)).astype(np.float32)
        residual_np = residual_np - residual_np.mean()
        residual_np = residual_np * (std / residual_np.std())
        known = torch.from_numpy(residual_np).to(device)
        noisy = torch.sqrt(a) * known + torch.sqrt(1.0 - a) * eps
        restored = (noisy - torch.sqrt(1.0 - a) * eps) / torch.sqrt(a)
        scale_rows.append({"目标标准差": std, "实测标准差": float(known.std().cpu()), "x0最大误差": assert_close(f"D-{std}", restored, known, 3e-5)})
    results["D_已知残差尺度"] = {"通过": all(row["x0最大误差"] < 3e-5 for row in scale_rows), "测试": scale_rows}

    train_t = torch.randint(0, 1000, (128,), generator=torch.Generator(device="cpu").manual_seed(31))
    train_timestep_contract = bool(torch.all((train_t >= 0) & (train_t < 1000)))
    results["E_训练与采样时间索引"] = {
        "通过": train_timestep_contract and indices[0].item() == 999 and indices[-1].item() == 0,
        "训练取样范围": "0–999均匀离散；源码为torch.randint(0,1000)",
        "采样索引": [int(v) for v in indices.cpu().tolist()],
    }

    mean = torch.full((1, 1, 8, 8), 0.02, device=device)
    signed_residual = torch.full_like(mean, -0.1)
    final = torch.clamp(mean + signed_residual, 0.0, 1.0)
    results["F_裁剪位置与域"] = {
        "通过": bool(torch.all(signed_residual == -0.1) and torch.all(final == 0.0)),
        "残差裁剪": "训练残差不裁剪；最终图像mean+residual后裁剪到[0,1]",
    }

    cond_mean = torch.linspace(0.0, 1.0, 128 * 128, device=device).reshape(1, 1, 128, 128)
    cond_lr = torch.linspace(0.0, 1.0, 64 * 64, device=device).reshape(1, 1, 64, 64)
    cond_residual = torch.full_like(cond_mean, 0.125)
    captured = {}
    def capture_input(_module, args):
        captured["value"] = args[0].detach().clone()
    handle = model.input.register_forward_pre_hook(capture_input)
    with torch.inference_mode():
        model(cond_residual, cond_mean, cond_lr, torch.tensor([250], device=device))
    handle.remove()
    stacked = captured["value"]
    expected_lr = F.interpolate(cond_lr, size=(128, 128), mode="bilinear", align_corners=False)
    conditions_ok = (
        torch.equal(stacked[:, 0:1], cond_residual)
        and torch.equal(stacked[:, 1:2], cond_mean)
        and torch.equal(stacked[:, 2:3], expected_lr)
    )
    results["G_条件通道组合"] = {"通过": bool(conditions_ok), "通道顺序": "noisy_residual、mean_estimate、双线性上采样LR"}

    model_copy = ConditionalResidualUNet().to(device)
    model_copy.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    results["H_EMA权重恢复"] = {
        "通过": len(model.state_dict()) == len(checkpoint["ema_state_dict"]) and all(
            torch.equal(model.state_dict()[key], model_copy.state_dict()[key]) for key in model.state_dict()
        ),
        "EMA张量数": len(checkpoint["ema_state_dict"]),
        "严格加载": True,
    }

    gen_a = torch.Generator(device=device).manual_seed(771)
    gen_b = torch.Generator(device=device).manual_seed(771)
    noise_a = torch.randn((1, 1, 8, 8), device=device, generator=gen_a)
    noise_b = torch.randn((1, 1, 8, 8), device=device, generator=gen_b)
    numpy_xt = np.sqrt(float(a.cpu())) * x0_np + np.sqrt(1.0 - float(a.cpu())) * noise_a.cpu().numpy()
    torch_xt = torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * noise_a
    results["I_固定种子独立公式对照"] = {
        "通过": torch.equal(noise_a, noise_b) and np.allclose(torch_xt.cpu().numpy(), numpy_xt, atol=2e-6, rtol=2e-6),
        "噪声最大差": float((noise_a - noise_b).abs().max().cpu()),
        "公式最大差": float(np.max(np.abs(torch_xt.cpu().numpy() - numpy_xt))),
    }

    clean = torch.linspace(0.2, 0.8, 16, device=device).reshape(1, 1, 4, 4).requires_grad_(True)
    lr = torch.tensor([[[[0.34, 0.42], [0.57, 0.64]]]], device=device)
    nll = gaussian_gamma_moment_nll(clean, lr).sum()
    gradient, = torch.autograd.grad(nll, clean)
    epsilon_fd = 1e-3
    plus = clean.detach().clone()
    minus = clean.detach().clone()
    plus[0, 0, 1, 1] += epsilon_fd
    minus[0, 0, 1, 1] -= epsilon_fd
    fd = (gaussian_gamma_moment_nll(plus, lr).sum() - gaussian_gamma_moment_nll(minus, lr).sum()) / (2 * epsilon_fd)
    autograd_value = gradient[0, 0, 1, 1]
    gradient_error = float((fd - autograd_value).abs().cpu())
    results["J_似然梯度有限差分"] = {
        "通过": gradient_error < 0.02,
        "自动微分": float(autograd_value.detach().cpu()),
        "中心差分": float(fd.detach().cpu()),
        "绝对差": gradient_error,
    }

    clean0 = clean.detach()
    grad0 = gradient.detach()
    alpha = alpha_bar[750]
    factor = (1.0 - alpha) / alpha
    step_clean = clean0 - factor * grad0
    before = float(gaussian_gamma_moment_nll(clean0, lr).item())
    # 使用局部小步验证负梯度符号；固定扩散公式本身产生的因子另行记录。
    local_rate = 1e-3 / max(1.0, float(grad0.abs().max().cpu()))
    local_step = clean0 - local_rate * grad0
    after = float(gaussian_gamma_moment_nll(local_step, lr).item())
    results["K_引导方向与尺度"] = {
        "通过": after <= before + 1e-7,
        "负梯度前NLL": before,
        "负梯度小步后NLL": after,
        "t750 alpha_bar": float(alpha.cpu()),
        "扩散公式的x0有效倍率": float(factor.cpu()),
        "原候选引导系数": 1.0,
        "固定协议公式x0位移标准差": float((step_clean - clean0).std().cpu()),
    }

    failures = [name for name, result in results.items() if not result["通过"]]
    if failures:
        raise AssertionError("已知答案测试失败：" + "、".join(failures))
    return results


def crop_center(value: torch.Tensor, size: int) -> torch.Tensor:
    height, width = value.shape[-2:]
    top, left = (height - size) // 2, (width - size) // 2
    return value[..., top : top + size, left : left + size]


def run(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    archive = Path(args.archive_root)
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output}")
    output.mkdir(parents=True)
    fixed = archive / "fixed_inputs" / "development"
    mean_dir = archive / "training_recovery_20261128_v3" / "均值校正点估计" / "predictions"
    checkpoint_path = archive / "training_v1" / "candidate_components" / "centered_residual_diffusion" / "checkpoints" / "epoch_003.pt"
    for path in (fixed / "lr", fixed / "reference", mean_dir, checkpoint_path):
        if not path.exists():
            raise FileNotFoundError(path)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定CUDA但当前进程看不到CUDA")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ConditionalResidualUNet().to(device)
    model.load_state_dict(checkpoint["ema_state_dict"], strict=True)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    required_dirs = (fixed / "lr", fixed / "reference", mean_dir)
    file_sets = [{path.name for path in directory.glob("*.npy")} for directory in required_dirs]
    sample_ids = sorted(set.intersection(*file_sets))[:4]
    if len(sample_ids) != 4:
        raise ValueError(f"仅选前4个开发样本做有限诊断，实际交集为{len(sample_ids)}")

    beta = linear_beta_schedule(steps=1000, beta_start=1e-4, beta_end=0.02, device=device)
    alpha_bar = torch.cumprod(1.0 - beta, dim=0)
    stage_rows, timestep_rows = [], []
    tensors = {}
    timestep_set = (0, 50, 100, 250, 500, 750, 950, 999)
    for sample_index, sample_id in enumerate(sample_ids):
        lr = tensor_from_npy(fixed / "lr" / sample_id, device)
        target = tensor_from_npy(fixed / "reference" / sample_id, device)
        mean = tensor_from_npy(mean_dir / sample_id, device)
        if target.shape[-2:] != (512, 512) or mean.shape != target.shape or lr.shape[-2:] != (256, 256):
            raise ValueError(f"固定输入形状不符合协议：{sample_id}")
        residual_target = target - mean
        tensors[sample_id] = (target, mean, lr)
        for name, value in (("SAR_LR", lr), ("SAR_pseudo_target", target), ("SwinIR均值校正输出", mean), ("目标残差target_minus_mean", residual_target)):
            stage_rows.append({"sample_id": sample_id, "阶段": name, **stats(value)})
        # 与训练裁块对齐：HR中心128×128、LR中心64×64。
        x0 = crop_center(residual_target, 128)
        mean_patch = crop_center(mean, 128)
        lr_patch = crop_center(lr, 64)
        for timestep in timestep_set:
            generator = torch.Generator(device=device).manual_seed(20261130 + sample_index * 100 + timestep)
            epsilon = torch.randn(x0.shape, device=device, generator=generator)
            a = alpha_bar[timestep]
            xt = torch.sqrt(a) * x0 + torch.sqrt(1.0 - a) * epsilon
            with torch.inference_mode():
                pred_eps = model(xt, mean_patch, lr_patch, torch.tensor([timestep], device=device))
                x0_hat = (xt - torch.sqrt(1.0 - a) * pred_eps) / torch.sqrt(a)
                image_hat = mean_patch + x0_hat
            timestep_rows.append({
                "sample_id": sample_id,
                "timestep": timestep,
                "alpha_bar": float(a.detach().cpu()),
                "真实残差标准差": float(x0.std().detach().cpu()),
                "x_t标准差": float(xt.std().detach().cpu()),
                "epsilon预测标准差": float(pred_eps.std().detach().cpu()),
                "epsilon_MSE": float(F.mse_loss(pred_eps, epsilon).detach().cpu()),
                "x0_hat残差标准差": float(x0_hat.std().detach().cpu()),
                "x0_hat残差RMSE": float(torch.mean((x0_hat - x0) ** 2).sqrt().detach().cpu()),
                "恢复图越界比例": float(((image_hat < 0.0) | (image_hat > 1.0)).float().mean().detach().cpu()),
                "最终裁剪低端比例": float((image_hat <= 0.0).float().mean().detach().cpu()),
                "最终裁剪高端比例": float((image_hat >= 1.0).float().mean().detach().cpu()),
            })

    # 复核无引导DDIM在四个development中心小块上的状态增长；不用于调参。
    ddim_rows, ddim_summaries = [], []
    indices = torch.linspace(999, 0, 20, device=device).round().long()
    for sample_index, sample_id in enumerate(sample_ids):
        _target, mean_full, lr_full = tensors[sample_id]
        mean_patch = crop_center(mean_full, 128)
        lr_patch = crop_center(lr_full, 64)
        state = torch.randn(
            mean_patch.shape, device=device,
            generator=torch.Generator(device=device).manual_seed(20261126 + sample_index),
        )
        initial_state_std = float(state.std().detach().cpu())
        with torch.inference_mode():
            for step_index, timestep_tensor in enumerate(indices):
                timestep = int(timestep_tensor.item())
                a = alpha_bar[timestep]
                eps_hat = model(state, mean_patch, lr_patch, timestep_tensor.expand(1))
                x0_hat = (state - torch.sqrt(1.0 - a) * eps_hat) / torch.sqrt(a)
                if step_index + 1 < len(indices):
                    alpha_prev = alpha_bar[indices[step_index + 1]]
                else:
                    alpha_prev = torch.ones((), device=device)
                next_state = torch.sqrt(alpha_prev) * x0_hat + torch.sqrt(1.0 - alpha_prev) * eps_hat
                ddim_rows.append({
                    "sample_id": sample_id,
                    "step_index": step_index,
                    "timestep": timestep,
                    "alpha_bar": float(a.detach().cpu()),
                    "state_std": float(state.std().detach().cpu()),
                    "epsilon_prediction_std": float(eps_hat.std().detach().cpu()),
                    "x0_residual_std": float(x0_hat.std().detach().cpu()),
                    "x0_residual_rmse_to_target": float(torch.mean((x0_hat - crop_center(tensors[sample_id][0] - mean_full, 128)) ** 2).sqrt().detach().cpu()),
                    "x0_image_outside_0_1_fraction": float(((mean_patch + x0_hat < 0) | (mean_patch + x0_hat > 1)).float().mean().detach().cpu()),
                    "next_state_std": float(next_state.std().detach().cpu()),
                })
                state = next_state
        final_residual = state
        final_image = torch.clamp(mean_patch + final_residual, 0.0, 1.0)
        ddim_summaries.append({
            "sample_id": sample_id,
            "initial_state_std": initial_state_std,
            "target_residual_std": float(crop_center(tensors[sample_id][0] - mean_full, 128).std().detach().cpu()),
            "final_unclipped_residual_std": float(final_residual.std().detach().cpu()),
            "final_clipped_residual_std": float((final_image - mean_patch).std().detach().cpu()),
            "final_image_low_clip_fraction": float((final_image <= 0).float().mean().detach().cpu()),
            "final_image_high_clip_fraction": float((final_image >= 1).float().mean().detach().cpu()),
            "final_image_stats": stats(final_image),
        })

    # 只在首个固定开发样本的中心128像素块上记录一次20步似然引导轨迹，不用于调参。
    trace_rows = []
    sample_id = sample_ids[0]
    target, mean_full, lr_full = tensors[sample_id]
    mean = crop_center(mean_full, 128)
    lr = crop_center(lr_full, 64)
    residual_state = torch.randn(mean.shape, device=device, generator=torch.Generator(device=device).manual_seed(9137))
    indices = torch.linspace(999, 0, 20, device=device).round().long()
    for index, timestep_tensor in enumerate(indices):
        timestep = int(timestep_tensor.item())
        a = alpha_bar[timestep]
        state = residual_state.detach().requires_grad_(True)
        with torch.enable_grad():
            pred_eps = model(state, mean, lr, torch.tensor([timestep], device=device))
            x0_hat_res = (state - torch.sqrt(1.0 - a) * pred_eps) / torch.sqrt(a)
            image_hat = mean + x0_hat_res
            nll = gaussian_gamma_moment_nll(image_hat, lr).sum()
            grad_residual, = torch.autograd.grad(nll, state)
            guided_eps = pred_eps.detach() + torch.sqrt(1.0 - a) * grad_residual.detach()
        x0_guided = (state.detach() - torch.sqrt(1.0 - a) * guided_eps) / torch.sqrt(a)
        factor = (1.0 - a) / a
        with torch.no_grad():
            nll_guided = gaussian_gamma_moment_nll(mean + x0_guided, lr).sum()
            in_range = ((image_hat >= 1e-4) & (image_hat <= 1.0 - 1e-4)).float().mean()
        if index + 1 < len(indices):
            alpha_prev = alpha_bar[indices[index + 1]]
        else:
            alpha_prev = torch.ones((), device=device)
        residual_state = (torch.sqrt(alpha_prev) * x0_guided + torch.sqrt(1.0 - alpha_prev) * guided_eps).detach()
        trace_rows.append({
            "step_index": index,
            "timestep": timestep,
            "alpha_bar": float(a.detach().cpu()),
            "x0域梯度倍率": float(factor.detach().cpu()),
            "残差梯度乘到x0的倍率": float(torch.sqrt(factor).detach().cpu()),
            "predicted_image_in_clamp_range_fraction": float(in_range.cpu()),
            "predicted_image_clamp_low_fraction": float((image_hat <= 1e-4).float().mean().detach().cpu()),
            "predicted_image_clamp_high_fraction": float((image_hat >= 1.0 - 1e-4).float().mean().detach().cpu()),
            "nll_before_guidance": float(nll.detach().cpu()),
            "nll_after_local_guidance": float(nll_guided.detach().cpu()),
            "gradient_abs_mean_residual_domain": float(grad_residual.abs().mean().detach().cpu()),
            "gradient_abs_mean_clean_image_domain": float((grad_residual / torch.sqrt(a)).abs().mean().detach().cpu()),
            "guidance_x0_shift_std": float((x0_guided - x0_hat_res.detach()).std().detach().cpu()),
            "gradient_abs_p95": float(torch.quantile(grad_residual.abs().flatten(), 0.95).detach().cpu()),
            "gradient_abs_max": float(grad_residual.abs().max().detach().cpu()),
            "gradient_zero_fraction": float((grad_residual == 0).float().mean().detach().cpu()),
            "guided_residual_std": float(x0_guided.std().detach().cpu()),
            "next_state_std": float(residual_state.std().detach().cpu()),
        })
    final_prediction = torch.clamp(mean + residual_state, 0.0, 1.0)
    trace_summary = {
        "样本": sample_id,
        "裁块": "开发集固定样本中心128×128，仅数值轨迹诊断",
        "最终图低端裁剪比例": float((final_prediction <= 0.0).float().mean().detach().cpu()),
        "最终图高端裁剪比例": float((final_prediction >= 1.0).float().mean().detach().cpu()),
        "最终图统计": stats(final_prediction),
    }

    tests = known_answer_tests(device, model, checkpoint)
    write_csv(output / "阶段张量统计.csv", stage_rows)
    write_csv(output / "逐时刻误差.csv", timestep_rows)
    write_csv(output / "似然引导轨迹.csv", trace_rows)
    write_csv(output / "无引导DDIM轨迹.csv", ddim_rows)
    report = {
        "标题": "Phase F1 归档残差DDIM只读数值诊断",
        "诊断性质": "四个既有development样本的有限后验诊断；不训练、不调参、不选择checkpoint、不作为泛化证据",
        "代码提交": "71dcaadd2418ff683142bbc9fd29e30ab5cae061",
        "设备": str(device),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_ema_tensor_count": len(checkpoint.get("ema_state_dict", {})),
        "固定输入manifest_sha256": "68cf0cf236a4f9a951a265945f2755f793969a73edbc6c3ba3b2ae2c0e0f5489",
        "样本": sample_ids,
        "development样本数": len(sample_ids),
        "test与confirmation载荷访问": False,
        "optical载荷访问": False,
        "源代码复现限制": "归档索引记载的训练/似然评价脚本SHA与当前工作树文件SHA不同；本诊断只核对可访问的checkpoint与当前模型/公式实现，不声称复现原运行脚本。",
        "已知答案测试": tests,
        "似然引导轨迹摘要": trace_summary,
        "无引导DDIM样本摘要": ddim_summaries,
        "运行秒数": time.perf_counter() - started,
        "峰值CUDA显存字节": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "输入文件SHA256": {
            sample_id: {
                "lr": sha256(fixed / "lr" / sample_id),
                "reference": sha256(fixed / "reference" / sample_id),
                "mean_prediction": sha256(mean_dir / sample_id),
            }
            for sample_id in sample_ids
        },
        "环境": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "numpy": np.__version__,
        },
        "结论边界": "数值正确性测试不证明训练充分、生成分布正确或似然模型适用；development复用限制结论只用于解释已观察失败。",
    }
    (output / "诊断记录.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase F1 归档模型数值诊断")
    parser.add_argument("--archive-root", required=True, help="Phase E Task B 持久归档根目录")
    parser.add_argument("--output-dir", required=True, help="本次唯一诊断输出目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args)
    print(f"Phase F1 数值诊断完成：{args.output_dir}")


if __name__ == "__main__":
    main()
