"""Phase I training primitives with reproducible online Gamma resampling."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_g_sar_jdsr_20261201.task_a_models_baseline import (
    DenoiseThenSR,
    SRThenDenoise,
    build_edsr,
    build_swinir,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    LOOKS_LEVELS,
    derive_seed,
    sample_gamma_noise,
    torch_forward_operator,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import ConditionedEDSR, SSDCNet, count_parameters


def compute_loss_components(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError("prediction and target must share [B,1,H,W] shape")
    if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
        raise ValueError("loss inputs must be finite")
    pixel = torch.mean(torch.abs(prediction - target))
    # Scharr derivatives use fixed, unit-sum directional scaling and reflect borders.
    sx = torch.tensor([[-3.0, 0, 3.0], [-10.0, 0, 10.0], [-3.0, 0, 3.0]], device=prediction.device, dtype=prediction.dtype).view(1, 1, 3, 3) / 16.0
    sy = sx.transpose(-1, -2)
    pred_p = F.pad(prediction, (1, 1, 1, 1), mode="reflect")
    targ_p = F.pad(target, (1, 1, 1, 1), mode="reflect")
    pred_gx, pred_gy = F.conv2d(pred_p, sx), F.conv2d(pred_p, sy)
    targ_gx, targ_gy = F.conv2d(targ_p, sx), F.conv2d(targ_p, sy)
    edge = torch.mean(torch.abs(pred_gx - targ_gx) + torch.abs(pred_gy - targ_gy)) * 0.5
    weight = 1.0 + 2.0 * target.clamp(min=0.0).square()
    bright = torch.sum(weight * torch.abs(prediction - target)) / torch.sum(weight)
    pred_blur = F.avg_pool2d(F.pad(prediction, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    target_blur = F.avg_pool2d(F.pad(target, (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    radiometric = torch.mean(torch.abs(pred_blur - target_blur))
    return {"pixel": pixel, "edge": edge, "bright": bright, "radiometric": radiometric}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _torch_gamma(shape: torch.Tensor, seed: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) & ((1 << 63) - 1))
    return torch._standard_gamma(shape, generator=generator)


def make_model(
    model_name: str,
    *,
    conditioned: bool = False,
    channels: int = 32,
    blocks: int = 8,
    multiscale: bool = True,
    dual_branch: bool = True,
    embed_dim: int = 32,
) -> nn.Module:
    if model_name == "edsr":
        return build_edsr(scale=2, num_feat=channels, num_blocks=blocks)
    if model_name == "conditioned_edsr":
        return ConditionedEDSR(num_feat=channels, num_blocks=blocks, conditioned=conditioned)
    if model_name == "ssdc":
        return SSDCNet(channels=channels, blocks=blocks, multiscale=multiscale, dual_branch=dual_branch, conditioned=conditioned)
    if model_name == "swinir":
        if conditioned:
            raise ValueError("conditioned SwinIR is not defined in Phase I")
        return build_swinir(scale=2, img_size=64, embed_dim=embed_dim, depths=(2, 2), num_heads=(2, 2), window_size=4)
    if model_name == "cascade_dn_sr":
        if conditioned:
            raise ValueError("conditioned cascades are not defined in Phase I")
        return DenoiseThenSR(
            build_edsr(scale=1, num_feat=channels, num_blocks=blocks),
            build_edsr(scale=2, num_feat=channels, num_blocks=blocks),
        )
    if model_name == "cascade_sr_dn":
        if conditioned:
            raise ValueError("conditioned cascades are not defined in Phase I")
        return SRThenDenoise(
            build_edsr(scale=2, num_feat=channels, num_blocks=blocks),
            build_edsr(scale=1, num_feat=channels, num_blocks=blocks),
        )
    raise ValueError(f"unknown model_name {model_name}")


def _model_call(model: nn.Module, image: torch.Tensor, looks: torch.Tensor | None) -> torch.Tensor:
    if isinstance(model, (ConditionedEDSR, SSDCNet)):
        return model(image, looks)
    return model(image)


def _fixed_noise_batch(
    fixed_bank: np.ndarray,
    row_indices: np.ndarray,
    look_indices: np.ndarray,
    *,
    device: torch.device,
) -> torch.Tensor:
    noise = np.stack([fixed_bank[int(row), int(look)] for row, look in zip(row_indices, look_indices)])
    return torch.from_numpy(np.asarray(noise, dtype=np.float32)).to(device, non_blocking=True)


def _selection_metrics(
    model: nn.Module,
    bank: np.ndarray,
    fixed_noise: np.ndarray,
    looks: Sequence[int],
    *,
    device: torch.device,
    batch_size: int,
    conditioned: bool,
    indices: Sequence[int] | None = None,
) -> dict[str, float]:
    model.eval()
    row_ids = np.arange(len(bank), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    mse_values: list[float] = []
    ssim_values: list[float] = []
    with torch.inference_mode():
        for look in looks:
            look_index = LOOKS_LEVELS.index(int(look))
            for start in range(0, len(row_ids), batch_size):
                selected = row_ids[start : start + batch_size]
                target = torch.from_numpy(np.asarray(bank[selected], dtype=np.float32)).to(device, non_blocking=True)
                lr_clean = torch_forward_operator(target)
                noise = torch.from_numpy(np.asarray(fixed_noise[selected, look_index], dtype=np.float32)).to(device, non_blocking=True)
                observation = lr_clean * noise
                look_values = torch.full((len(selected),), float(look), device=device) if conditioned else None
                prediction = torch.clamp(_model_call(model, observation, look_values), 0.0, 1.0)
                error = (prediction.float() - target).square().flatten(1).mean(1)
                mse_values.extend(error.cpu().numpy().astype(float).tolist())
                # PSNR only is used for model selection; SSIM is recorded on the same fixed inputs.
                for p, x in zip(prediction[:, 0].float().cpu().numpy(), target[:, 0].cpu().numpy()):
                    mu_p = F.avg_pool2d(torch.from_numpy(p)[None, None], 7, stride=1, padding=3, count_include_pad=False)[0, 0].numpy()
                    mu_x = F.avg_pool2d(torch.from_numpy(x)[None, None], 7, stride=1, padding=3, count_include_pad=False)[0, 0].numpy()
                    var_p = F.avg_pool2d(torch.from_numpy(p * p)[None, None], 7, stride=1, padding=3, count_include_pad=False)[0, 0].numpy() - mu_p**2
                    var_x = F.avg_pool2d(torch.from_numpy(x * x)[None, None], 7, stride=1, padding=3, count_include_pad=False)[0, 0].numpy() - mu_x**2
                    cov = F.avg_pool2d(torch.from_numpy(p * x)[None, None], 7, stride=1, padding=3, count_include_pad=False)[0, 0].numpy() - mu_p * mu_x
                    score = ((2 * mu_p * mu_x + 0.01**2) * (2 * cov + 0.03**2)) / ((mu_p**2 + mu_x**2 + 0.01**2) * (var_p + var_x + 0.03**2) + 1e-12)
                    ssim_values.append(float(np.mean(score, dtype=np.float64)))
    mse = float(np.mean(mse_values, dtype=np.float64))
    return {
        "mean_mse": mse,
        "mean_psnr_db": float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse),
        "mean_ssim": float(np.mean(ssim_values, dtype=np.float64)),
        "n_scene_looks": int(len(mse_values)),
    }


def learning_rate_multiplier(
    scheduler_step: int,
    learning_rate: float,
    warmup_updates: int,
    schedule_horizon_updates: int,
) -> float:
    if (
        isinstance(scheduler_step, bool) or scheduler_step < 0
        or not math.isfinite(learning_rate) or learning_rate <= 0
        or isinstance(warmup_updates, bool) or warmup_updates < 1
        or isinstance(schedule_horizon_updates, bool) or schedule_horizon_updates < warmup_updates
    ):
        raise ValueError("invalid schedule contract")
    if scheduler_step < warmup_updates:
        return (scheduler_step + 1) / warmup_updates
    progress = (scheduler_step - warmup_updates) / max(1, schedule_horizon_updates - warmup_updates)
    return 1e-6 / learning_rate + (1.0 - 1e-6 / learning_rate) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def write_failure_record(run_dir: str | Path, payload: Mapping[str, Any]) -> Path:
    path = Path(run_dir) / "failure.json"
    value = {"status": "FAILED", **dict(payload)}
    value["test_set_accessed"] = False
    value["test_set_used"] = False
    value["historical_confirmation_payload_accessed"] = False
    value["historical_confirmation_payload_used"] = False
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return path


def _safe_scalar(value: torch.Tensor | float) -> float | None:
    numeric = float(value.detach().float().item()) if isinstance(value, torch.Tensor) else float(value)
    return numeric if math.isfinite(numeric) else None


def _tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    data = value.detach().float()
    finite = torch.isfinite(data)
    count = int(finite.sum().item())
    return {
        "finite_element_count": count,
        "nonfinite_element_count": int(data.numel() - count),
        "finite_min": float(data[finite].min().item()) if count else None,
        "finite_max": float(data[finite].max().item()) if count else None,
    }


def train_model(
    *,
    run_dir: str | Path,
    train_bank: np.ndarray,
    train_group_ids: Sequence[int],
    selection_bank: np.ndarray,
    selection_fixed_noise: np.ndarray,
    train_fixed_noise: np.ndarray | None = None,
    seed: int,
    updates: int,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    model_name: str = "edsr",
    loss_name: str = "pixel",
    loss_weights: Mapping[str, float] | None = None,
    look_levels: Sequence[int] = LOOKS_LEVELS,
    online_noise: bool = True,
    conditioned: bool = False,
    channels: int = 32,
    blocks: int = 8,
    multiscale: bool = True,
    dual_branch: bool = True,
    embed_dim: int = 32,
    selection_every: int = 500,
    device: str = "cuda",
    use_amp: bool = True,
    amp_initial_scale: float = 32768.0,
    amp_growth_interval: int = 2000,
    warmup_updates: int | None = None,
    schedule_horizon_updates: int | None = None,
    gradient_diagnostic_steps: Sequence[int] = (),
) -> dict[str, Any]:
    destination = Path(run_dir)
    if destination.exists():
        raise FileExistsError(destination)
    if updates < 1 or batch_size < 1 or len(train_bank) < 1 or len(train_group_ids) != len(train_bank):
        raise ValueError("invalid training dimensions")
    gradient_steps = tuple(gradient_diagnostic_steps)
    if (
        len(set(gradient_steps)) != len(gradient_steps)
        or any(isinstance(step, bool) or not isinstance(step, (int, np.integer)) or int(step) < 1 or int(step) > updates for step in gradient_steps)
    ):
        raise ValueError("gradient_diagnostic_steps must contain unique update numbers within the run")
    gradient_steps = tuple(int(step) for step in gradient_steps)
    if loss_name not in {"pixel", "edge", "bright", "radiometric", "pixel_edge", "pixel_bright", "pixel_radiometric", "pixel_edge_bright_radiometric"}:
        raise ValueError("unsupported loss_name")
    if any(look not in LOOKS_LEVELS for look in look_levels):
        raise ValueError("look_levels must use the frozen Phase I levels")
    if not math.isfinite(amp_initial_scale) or amp_initial_scale <= 0:
        raise ValueError("amp_initial_scale must be finite and positive")
    if isinstance(amp_growth_interval, bool) or not isinstance(amp_growth_interval, int) or amp_growth_interval < 1:
        raise ValueError("amp_growth_interval must be a positive integer")
    destination.mkdir(parents=True, exist_ok=False)
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    seed_all(seed)
    model = make_model(model_name, conditioned=conditioned, channels=channels, blocks=blocks, multiscale=multiscale, dual_branch=dual_branch, embed_dim=embed_dim).to(device_obj)
    parameters = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    warmup = min(500, max(1, updates // 10)) if warmup_updates is None else int(warmup_updates)
    schedule_horizon = updates if schedule_horizon_updates is None else int(schedule_horizon_updates)
    if warmup < 1 or warmup > schedule_horizon or schedule_horizon < updates:
        raise ValueError("warmup and schedule horizon must cover the requested updates")

    def lr_lambda(step: int) -> float:
        return learning_rate_multiplier(step, learning_rate, warmup, schedule_horizon)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_enabled = bool(use_amp and device_obj.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=amp_initial_scale, growth_interval=amp_growth_interval, enabled=amp_enabled)
    train_rng = np.random.default_rng(derive_seed(f"phase-i-train-selection:{seed}:{len(train_bank)}"))
    weights = dict(loss_weights or {})
    if loss_name == "pixel":
        active = {"pixel": 1.0}
    elif loss_name == "edge":
        active = {"pixel": 1.0, "edge": float(weights.get("edge", 0.1))}
    elif loss_name == "bright":
        active = {"pixel": 1.0, "bright": float(weights.get("bright", 0.2))}
    elif loss_name == "radiometric":
        active = {"pixel": 1.0, "radiometric": float(weights.get("radiometric", 0.1))}
    elif loss_name == "pixel_edge":
        active = {"pixel": 1.0, "edge": float(weights.get("edge", 0.1))}
    elif loss_name == "pixel_bright":
        active = {"pixel": 1.0, "bright": float(weights.get("bright", 0.2))}
    elif loss_name == "pixel_radiometric":
        active = {"pixel": 1.0, "radiometric": float(weights.get("radiometric", 0.1))}
    else:
        active = {"pixel": 1.0, "edge": float(weights.get("edge", 0.1)), "bright": float(weights.get("bright", 0.2)), "radiometric": float(weights.get("radiometric", 0.1))}
    configuration = {
        "seed": seed, "updates": updates, "batch_size": batch_size, "learning_rate": learning_rate,
        "model_name": model_name, "loss_name": loss_name, "loss_weights": active,
        "look_levels": list(look_levels), "online_noise": online_noise, "conditioned": conditioned,
        "channels": channels, "blocks": blocks, "multiscale": multiscale, "dual_branch": dual_branch,
        "embed_dim": embed_dim,
        "selection_every": selection_every, "device": str(device_obj), "amp": amp_enabled,
        "amp_initial_scale": amp_initial_scale if amp_enabled else None,
        "amp_growth_interval": amp_growth_interval if amp_enabled else None,
        "warmup_updates": warmup,
        "schedule_horizon_updates": schedule_horizon,
        "gradient_diagnostic_steps": list(gradient_steps),
        "train_group_ids": list(map(int, train_group_ids)), "test_set_accessed": False, "test_set_used": False,
    }
    (destination / "config.json").write_text(json.dumps(configuration, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    train_path = destination / "train_log.csv"
    selection_path = destination / "selection_log.csv"
    started = time.perf_counter()
    best_psnr = -float("inf")
    best_step = 0
    component_names = ("pixel", "edge", "bright", "radiometric")
    weighted_names = tuple(f"weighted_{name}" for name in component_names)
    gradient_names = tuple(
        name
        for component in component_names
        for name in (f"grad_norm_{component}", f"weighted_grad_norm_{component}")
    )
    rolling: dict[str, float] = {key: 0.0 for key in (*component_names, *weighted_names, "total")}
    rolling_count = 0
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    with train_path.open("x", newline="", encoding="utf-8") as train_stream, selection_path.open("x", newline="", encoding="utf-8") as selection_stream:
        train_writer = csv.DictWriter(train_stream, fieldnames=["step", "lr", *component_names, *weighted_names, "total", *gradient_names, "elapsed_s", "samples", "looks"])
        selection_writer = csv.DictWriter(selection_stream, fieldnames=["step", "mean_mse", "mean_psnr_db", "mean_ssim", "n_scene_looks", "elapsed_s"])
        train_writer.writeheader(); selection_writer.writeheader()
        model.train()
        for step in range(1, updates + 1):
            rows = train_rng.integers(0, len(train_bank), size=batch_size, endpoint=False)
            target_np = np.asarray(train_bank[rows], dtype=np.float32)
            target = torch.from_numpy(target_np).to(device_obj, non_blocking=True)
            clean_lr = torch_forward_operator(target)
            look_indices = np.asarray([(step * batch_size + i) % len(look_levels) for i in range(batch_size)], dtype=np.int64)
            batch_looks = np.asarray([look_levels[index] for index in look_indices], dtype=np.int64)
            if online_noise:
                seed_key = f"phase-i-online-noise:{seed}:{step}:" + ",".join(map(str, rows.tolist())) + ":" + ",".join(map(str, batch_looks.tolist()))
                noise = _torch_gamma(torch.as_tensor(batch_looks, device=device_obj, dtype=torch.float32).view(-1, 1, 1, 1).expand_as(clean_lr), derive_seed(seed_key), device_obj) / torch.as_tensor(batch_looks, device=device_obj, dtype=torch.float32).view(-1, 1, 1, 1)
            else:
                if train_fixed_noise is not None:
                    if train_fixed_noise.shape[:2] != (len(train_bank), len(LOOKS_LEVELS)):
                        raise ValueError("train_fixed_noise must be indexed [train_scene,looks,...]")
                    canonical_look_indices = np.asarray([LOOKS_LEVELS.index(int(look)) for look in batch_looks], dtype=np.int64)
                    noise = _fixed_noise_batch(train_fixed_noise, rows, canonical_look_indices, device=device_obj)
                else:
                    fixed = np.stack([sample_gamma_noise((target.shape[-2] // 2, target.shape[-1] // 2), looks=look, seed=derive_seed(f"phase-i-fixed:{int(train_group_ids[row])}:L={look}")) for row, look in zip(rows, batch_looks)])
                    noise = torch.from_numpy(fixed[:, None]).to(device_obj, non_blocking=True)
            observation = clean_lr * noise
            looks_tensor = torch.as_tensor(batch_looks, device=device_obj, dtype=torch.float32) if conditioned else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_obj.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = _model_call(model, observation, looks_tensor)
                prediction_for_loss = prediction.float()
                parts = compute_loss_components(prediction_for_loss, target.float())
                total = sum(parts[name] * weight for name, weight in active.items())
            if not torch.isfinite(total):
                write_failure_record(destination, {
                    "failure_type": "nonfinite_training_loss", "update": step,
                    "amp_enabled": amp_enabled, "amp_scale_at_failure": float(scaler.get_scale()) if amp_enabled else None,
                    "amp_growth_interval": amp_growth_interval if amp_enabled else None,
                    "loss_components": {key: _safe_scalar(value) for key, value in parts.items()},
                    "total_loss": _safe_scalar(total),
                    "input_observation": _tensor_summary(observation), "prediction": _tensor_summary(prediction),
                    "train_config_sha256": hashlib.sha256((destination / "config.json").read_bytes()).hexdigest(),
                })
                raise FloatingPointError(f"non-finite training loss at update {step}")
            diagnostic_gradients: dict[str, float] = {}
            if step in gradient_steps:
                for name in component_names:
                    gradient = torch.autograd.grad(
                        parts[name], prediction_for_loss, retain_graph=True, create_graph=False
                    )[0]
                    norm = float(torch.linalg.vector_norm(gradient.detach().float()).item())
                    diagnostic_gradients[f"grad_norm_{name}"] = norm
                    diagnostic_gradients[f"weighted_grad_norm_{name}"] = abs(float(active.get(name, 0.0))) * norm
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            bad_gradient_names = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
            if bad_gradient_names:
                write_failure_record(destination, {
                    "failure_type": "nonfinite_gradient", "update": step,
                    "amp_enabled": amp_enabled, "amp_scale_at_failure": float(scaler.get_scale()) if amp_enabled else None,
                    "amp_growth_interval": amp_growth_interval if amp_enabled else None,
                    "loss_components": {key: _safe_scalar(value) for key, value in parts.items()},
                    "total_loss": _safe_scalar(total), "nonfinite_gradient_parameter_names": bad_gradient_names,
                    "input_observation": _tensor_summary(observation), "prediction": _tensor_summary(prediction),
                    "train_config_sha256": hashlib.sha256((destination / "config.json").read_bytes()).hexdigest(),
                })
                raise FloatingPointError(f"non-finite gradient at update {step}")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            current = {key: float(value.detach().float().item()) for key, value in parts.items()}
            current.update({f"weighted_{name}": current[name] * float(active.get(name, 0.0)) for name in component_names})
            current["total"] = float(total.detach().float().item())
            for key, value in current.items():
                rolling[key] += value
            rolling_count += 1
            if step % 100 == 0 or step == 1 or step == updates or step in gradient_steps:
                row = {
                    "step": step,
                    "lr": optimizer.param_groups[0]["lr"],
                    **{key: rolling[key] / rolling_count for key in rolling},
                    **{name: diagnostic_gradients.get(name, "") for name in gradient_names},
                    "elapsed_s": time.perf_counter() - started,
                    "samples": batch_size,
                    "looks": ",".join(map(str, batch_looks.tolist())),
                }
                train_writer.writerow(row)
                train_stream.flush()
                rolling = {key: 0.0 for key in rolling}
                rolling_count = 0
            if step % selection_every == 0 or step == updates:
                selection = _selection_metrics(model, selection_bank, selection_fixed_noise, look_levels, device=device_obj, batch_size=batch_size, conditioned=conditioned)
                selection_writer.writerow({**selection, "step": step, "elapsed_s": time.perf_counter() - started})
                selection_stream.flush()
                if selection["mean_psnr_db"] > best_psnr:
                    best_psnr = selection["mean_psnr_db"]
                    best_step = step
                    torch.save({"state_dict": model.state_dict(), "config": configuration, "step": step}, destination / "best.pt")
            if step % 100 == 0:
                model.train()
    checkpoint_path = destination / "best.pt"
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    elapsed = time.perf_counter() - started
    runtime = {
        "elapsed_s": elapsed,
        "updates": updates,
        "updates_per_s": updates / elapsed,
        "best_selection_psnr_db": best_psnr,
        "best_step": best_step,
        "parameters": parameters,
        "checkpoint_sha256": checkpoint_sha,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device_obj) if device_obj.type == "cuda" else None,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    (destination / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    return {**runtime, "run_dir": str(destination), "model": model}
