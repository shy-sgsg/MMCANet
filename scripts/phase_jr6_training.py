"""JR6 专用、可原样续跑的训练入口。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    LOOKS_LEVELS,
    derive_seed,
    torch_forward_operator,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import count_parameters
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import (
    _model_call,
    _selection_metrics,
    _torch_gamma,
    compute_loss_components,
    learning_rate_multiplier,
    make_model,
    seed_all,
    write_failure_record,
)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _atomic_torch_save(value: Any, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".part")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _trim_csv(path: Path, step_limit: int) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields is None:
            raise ValueError(f"训练日志缺少表头：{path}")
        rows = [row for row in reader if int(row["step"]) <= step_limit]
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def train_resumable_model(
    *,
    run_dir: str | Path,
    train_bank: np.ndarray,
    train_group_ids: Sequence[int],
    selection_bank: np.ndarray,
    selection_fixed_noise: np.ndarray,
    seed: int,
    updates: int,
    batch_size: int = 32,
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
    selection_every: int = 1000,
    device: str = "cuda",
    use_amp: bool = True,
    amp_initial_scale: float = 32768.0,
    amp_growth_interval: int = 100000,
    warmup_updates: int | None = None,
    schedule_horizon_updates: int | None = None,
    checkpoint_every_updates: int = 500,
    resume: bool = False,
    resume_fingerprint: Mapping[str, Any] | None = None,
    command_text: str | None = None,
    stop_after_updates: int | None = None,
) -> dict[str, Any]:
    """训练并周期性保存完整状态；stop_after_updates 只供确定性恢复验证使用。"""
    destination = Path(run_dir)
    state_path = destination / "resume_state.pt"
    if updates < 1 or batch_size < 1 or len(train_bank) < 1 or len(train_group_ids) != len(train_bank):
        raise ValueError("invalid training dimensions")
    if checkpoint_every_updates < 1:
        raise ValueError("checkpoint_every_updates must be positive")
    if stop_after_updates is not None and not 1 <= stop_after_updates <= updates:
        raise ValueError("stop_after_updates must be within the configured run")
    if loss_name not in {"pixel", "edge", "bright", "radiometric", "pixel_edge", "pixel_bright", "pixel_radiometric", "pixel_edge_bright_radiometric"}:
        raise ValueError("unsupported loss_name")
    if any(look not in LOOKS_LEVELS for look in look_levels):
        raise ValueError("look_levels must use the frozen Phase I levels")
    if not math.isfinite(amp_initial_scale) or amp_initial_scale <= 0:
        raise ValueError("amp_initial_scale must be finite and positive")
    if isinstance(amp_growth_interval, bool) or not isinstance(amp_growth_interval, int) or amp_growth_interval < 1:
        raise ValueError("amp_growth_interval must be a positive integer")
    if resume:
        if not destination.is_dir() or not state_path.is_file():
            raise FileNotFoundError(f"缺少可恢复训练状态：{state_path}")
    else:
        if destination.exists():
            raise FileExistsError(destination)
        destination.mkdir(parents=True, exist_ok=False)
    if command_text:
        command_index = 1
        while (destination / f"command_{command_index:02d}.txt").exists():
            command_index += 1
        (destination / f"command_{command_index:02d}.txt").write_text(command_text + "\n", encoding="utf-8")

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
    elif loss_name in {"edge", "pixel_edge"}:
        active = {"pixel": 1.0, "edge": float(weights.get("edge", 0.1))}
    elif loss_name in {"bright", "pixel_bright"}:
        active = {"pixel": 1.0, "bright": float(weights.get("bright", 0.2))}
    elif loss_name in {"radiometric", "pixel_radiometric"}:
        active = {"pixel": 1.0, "radiometric": float(weights.get("radiometric", 0.1))}
    else:
        active = {"pixel": 1.0, "edge": float(weights.get("edge", 0.1)), "bright": float(weights.get("bright", 0.2)), "radiometric": float(weights.get("radiometric", 0.1))}
    configuration = {
        "seed": seed, "updates": updates, "batch_size": batch_size, "learning_rate": learning_rate,
        "model_name": model_name, "loss_name": loss_name, "loss_weights": active,
        "look_levels": list(look_levels), "online_noise": online_noise, "conditioned": conditioned,
        "channels": channels, "blocks": blocks, "multiscale": multiscale, "dual_branch": dual_branch,
        "embed_dim": embed_dim, "selection_every": selection_every, "device": str(device_obj),
        "amp": amp_enabled, "amp_initial_scale": amp_initial_scale if amp_enabled else None,
        "amp_growth_interval": amp_growth_interval if amp_enabled else None,
        "warmup_updates": warmup, "schedule_horizon_updates": schedule_horizon,
        "checkpoint_every_updates": checkpoint_every_updates,
        "train_group_ids": list(map(int, train_group_ids)), "test_set_accessed": False, "test_set_used": False,
    }
    config_path = destination / "config.json"
    if resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"恢复 run 缺少 config.json：{destination}")
        saved_configuration = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_configuration != configuration:
            raise ValueError("恢复配置与原训练配置不一致")
    else:
        with config_path.open("x", encoding="utf-8") as stream:
            json.dump(configuration, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")

    fingerprint_hash = _canonical_hash(dict(resume_fingerprint or {}))
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    source_hash = _source_hash()
    train_path = destination / "train_log.csv"
    selection_path = destination / "selection_log.csv"
    component_names = ("pixel", "edge", "bright", "radiometric")
    weighted_names = tuple(f"weighted_{name}" for name in component_names)
    gradient_names = tuple(name for component in component_names for name in (f"grad_norm_{component}", f"weighted_grad_norm_{component}"))
    train_fields = ["step", "lr", *component_names, *weighted_names, "total", *gradient_names, "elapsed_s", "samples", "looks"]
    selection_fields = ["step", "mean_mse", "mean_psnr_db", "mean_ssim", "n_scene_looks", "elapsed_s"]
    best_psnr = -float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    step_start = 1
    elapsed_before = 0.0
    rolling: dict[str, float] = {key: 0.0 for key in (*component_names, *weighted_names, "total")}
    rolling_count = 0
    if resume:
        # Keep CPU/CUDA RNG byte tensors on CPU; model and optimizer loaders
        # copy their parameter state onto the active device themselves.
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if (
            state.get("state_version") != 1
            or state.get("config_sha256") != config_hash
            or state.get("fingerprint_sha256") != fingerprint_hash
            or state.get("source_sha256") != source_hash
        ):
            raise ValueError("恢复配置、输入 manifest 或训练代码哈希不匹配")
        completed_step = int(state["step"])
        if not 0 <= completed_step <= updates:
            raise ValueError("resume_state.pt 的 step 超出可恢复范围")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        train_rng.bit_generator.state = state["train_rng_state"]
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if device_obj.type == "cuda" and state["cuda_rng_states"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        best_psnr = float(state["best_psnr"])
        best_step = int(state["best_step"])
        best_state = state["best_state_dict"]
        rolling = {key: float(value) for key, value in state["rolling"].items()}
        rolling_count = int(state["rolling_count"])
        elapsed_before = float(state["elapsed_s"])
        step_start = completed_step + 1
        for path in (train_path, selection_path):
            if not path.is_file():
                raise FileNotFoundError(f"恢复 run 缺少日志：{path}")
            _trim_csv(path, completed_step)
        if best_state is not None:
            _atomic_torch_save({"state_dict": best_state, "config": configuration, "step": best_step}, destination / "best.pt")
    else:
        if train_path.exists() or selection_path.exists():
            raise FileExistsError("新 JR6 run 中已存在训练日志")
        with train_path.open("x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=train_fields).writeheader()
        with selection_path.open("x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=selection_fields).writeheader()

    started = time.perf_counter()
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)

    def save_resume_state(completed_step: int, elapsed_s: float) -> None:
        payload = {
            "state_version": 1,
            "step": completed_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_psnr": best_psnr,
            "best_step": best_step,
            "best_state_dict": best_state,
            "rolling": rolling,
            "rolling_count": rolling_count,
            "train_rng_state": train_rng.bit_generator.state,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device_obj.type == "cuda" else None,
            "elapsed_s": elapsed_s,
            "config_sha256": config_hash,
            "fingerprint_sha256": fingerprint_hash,
            "source_sha256": source_hash,
        }
        _atomic_torch_save(payload, state_path)

    model.train()
    train_stream = train_path.open("a", newline="", encoding="utf-8")
    selection_stream = selection_path.open("a", newline="", encoding="utf-8")
    train_writer = csv.DictWriter(train_stream, fieldnames=train_fields)
    selection_writer = csv.DictWriter(selection_stream, fieldnames=selection_fields)
    try:
        final_step = updates if stop_after_updates is None else min(updates, stop_after_updates)
        for step in range(step_start, final_step + 1):
            rows = train_rng.integers(0, len(train_bank), size=batch_size, endpoint=False)
            target_np = np.asarray(train_bank[rows], dtype=np.float32)
            target = torch.from_numpy(target_np).to(device_obj, non_blocking=True)
            clean_lr = torch_forward_operator(target)
            look_indices = np.asarray([(step * batch_size + index) % len(look_levels) for index in range(batch_size)], dtype=np.int64)
            batch_looks = np.asarray([look_levels[index] for index in look_indices], dtype=np.int64)
            if online_noise:
                seed_key = f"phase-i-online-noise:{seed}:{step}:" + ",".join(map(str, rows.tolist())) + ":" + ",".join(map(str, batch_looks.tolist()))
                look_tensor = torch.as_tensor(batch_looks, device=device_obj, dtype=torch.float32).view(-1, 1, 1, 1)
                noise = _torch_gamma(look_tensor.expand_as(clean_lr), derive_seed(seed_key), device_obj) / look_tensor
            else:
                raise ValueError("JR6 可恢复入口目前只支持冻结协议的 online_noise=true")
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
                    "loss_components": {key: float(value.detach().float().item()) for key, value in parts.items()},
                    "total_loss": float(total.detach().float().item()),
                })
                raise FloatingPointError(f"non-finite training loss at update {step}")
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            bad_names = [name for name, parameter in model.named_parameters() if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
            if bad_names:
                write_failure_record(destination, {
                    "failure_type": "nonfinite_gradient", "update": step,
                    "amp_enabled": amp_enabled, "amp_scale_at_failure": float(scaler.get_scale()) if amp_enabled else None,
                    "nonfinite_gradient_parameter_names": bad_names,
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
            if step % 100 == 0 or step == 1 or step == updates:
                train_writer.writerow({
                    "step": step,
                    "lr": optimizer.param_groups[0]["lr"],
                    **{key: rolling[key] / rolling_count for key in rolling},
                    **{name: "" for name in gradient_names},
                    "elapsed_s": elapsed_before + time.perf_counter() - started,
                    "samples": batch_size,
                    "looks": ",".join(map(str, batch_looks.tolist())),
                })
                train_stream.flush()
                rolling = {key: 0.0 for key in rolling}
                rolling_count = 0
            if step % selection_every == 0 or step == updates:
                selection = _selection_metrics(model, selection_bank, selection_fixed_noise, look_levels, device=device_obj, batch_size=batch_size, conditioned=conditioned)
                selection_writer.writerow({**selection, "step": step, "elapsed_s": elapsed_before + time.perf_counter() - started})
                selection_stream.flush()
                if selection["mean_psnr_db"] > best_psnr:
                    best_psnr = selection["mean_psnr_db"]
                    best_step = step
                    best_state = _cpu_state_dict(model)
                    _atomic_torch_save({"state_dict": best_state, "config": configuration, "step": step}, destination / "best.pt")
            if step % 100 == 0:
                model.train()
            if step % checkpoint_every_updates == 0 or step == updates or step == final_step:
                save_resume_state(step, elapsed_before + time.perf_counter() - started)
                print(f"JR6 训练已保存完整状态：step={step}/{updates}。", flush=True)
    finally:
        train_stream.close()
        selection_stream.close()

    last_step = final_step
    elapsed = elapsed_before + time.perf_counter() - started
    if last_step < updates:
        return {"status": "paused", "step": last_step, "updates": updates, "run_dir": str(destination), "elapsed_s": elapsed}
    checkpoint_path = destination / "best.pt"
    if not checkpoint_path.is_file() or best_state is None:
        raise RuntimeError("JR6 训练未产生有效 best checkpoint")
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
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
    state_path.unlink()
    return {"status": "complete", **runtime, "run_dir": str(destination), "model": model}
