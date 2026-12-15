"""Phase K 可恢复训练器与资源预检。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.phase_k_losses import compute_csd_loss, supervision_loss
from scripts.phase_k_models import PhaseKOutput, parameter_counts


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_torch_save(value: Any, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".part")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, destination)


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _trim_csv(path: Path, step_limit: int) -> None:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if not fields:
            raise ValueError(f"训练日志缺少列名：{path}")
        rows = [row for row in reader if int(row["step"]) <= step_limit]
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _normalize_output(value: Any) -> PhaseKOutput:
    if isinstance(value, PhaseKOutput):
        return value
    if isinstance(value, torch.Tensor):
        return PhaseKOutput(value.float(), None, None)
    raise TypeError("模型必须返回 PhaseKOutput 或 HR Tensor")


def _model_signature(model: nn.Module) -> dict[str, Any]:
    return {
        "class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
        "state_shapes": {name: list(value.shape) for name, value in model.state_dict().items()},
        "parameters": parameter_counts(model)[0],
    }


def _to_cpu_tensor_bank(values: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32, device="cpu")
    if tensor.ndim != 4 or tensor.shape[1] != 1 or not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} 必须是 finite [N,1,H,W]")
    if len(tensor) < 1:
        raise ValueError(f"{name} 不能为空")
    return tensor.contiguous()


def _loss_components(
    output: PhaseKOutput,
    target: torch.Tensor,
    *,
    loss_name: str,
    lambda_coarse: float,
    lambda_structure: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if loss_name == "csd_aux":
        parts = compute_csd_loss(
            output,
            target,
            lambda_coarse=lambda_coarse,
            lambda_structure=lambda_structure,
        )
        return parts["total"], parts
    return supervision_loss(output.prediction, target, loss_name), {}


def _grad_norm(parameters: Any) -> float:
    squared = torch.zeros((), dtype=torch.float64, device="cpu")
    for parameter in parameters:
        if parameter.grad is not None:
            squared += parameter.grad.detach().float().square().sum().cpu().double()
    return math.sqrt(float(squared.item()))


def _selection_value(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    rule: str,
    loss_name: str,
    batch_size: int,
    device: torch.device,
    lambda_coarse: float,
    lambda_structure: float,
) -> float:
    model.eval()
    values: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            x = inputs[start : start + batch_size].to(device, non_blocking=True)
            y = targets[start : start + batch_size].to(device, non_blocking=True)
            output = _normalize_output(model(x))
            if rule == "psnr":
                error = output.prediction.float() - y.float()
                mse = error.square().mean(dim=(1, 2, 3)).clamp_min(1e-20)
                values.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
            else:
                value, _ = _loss_components(
                    output,
                    y,
                    loss_name=loss_name,
                    lambda_coarse=lambda_coarse,
                    lambda_structure=lambda_structure,
                )
                values.append(float(value.item()))
    if not values or not np.isfinite(values).all():
        raise FloatingPointError("Selection 结果缺失或非有限")
    return float(np.mean(values, dtype=np.float64))


def train_model(
    *,
    run_dir: str | Path,
    model_factory: Callable[[], nn.Module],
    train_inputs: Any,
    train_targets: Any,
    selection_inputs: Any,
    selection_targets: Any,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    loss_name: str,
    selection_rule: str,
    selection_target_role: str | None = None,
    lambda_coarse: float = 0.0,
    lambda_structure: float = 0.0,
    selection_every: int = 1000,
    checkpoint_every: int = 500,
    gradient_diagnostics_every: int = 1000,
    device: str = "cuda",
    use_amp: bool = True,
    amp_scaler_init_scale: float = 4096.0,
    amp_scaler_growth_interval: int = 1_000_000,
    input_fingerprint: Mapping[str, Any] | None = None,
    command_text: str | None = None,
    resume: bool = False,
    stop_after_updates: int | None = None,
) -> dict[str, Any]:
    if updates < 1 or batch_size < 1 or selection_every < 1 or checkpoint_every < 1:
        raise ValueError("updates、batch_size 和间隔参数必须为正数")
    if loss_name not in {"clean_l1", "clean_mse", "noisy_l1", "noisy_mse", "gamma_nll", "multi_noisy_mse", "csd_aux"}:
        raise ValueError("unsupported loss_name")
    if selection_rule not in {"psnr", "loss"}:
        raise ValueError("selection_rule 必须是 psnr 或 loss")
    if stop_after_updates is not None and not 1 <= stop_after_updates <= updates:
        raise ValueError("stop_after_updates 必须位于训练范围内")
    if not math.isfinite(float(amp_scaler_init_scale)) or float(amp_scaler_init_scale) <= 0:
        raise ValueError("amp_scaler_init_scale 必须为正有限值")
    if (
        isinstance(amp_scaler_growth_interval, bool)
        or not isinstance(amp_scaler_growth_interval, int)
        or amp_scaler_growth_interval < 1
    ):
        raise ValueError("amp_scaler_growth_interval 必须为正整数")
    destination = Path(run_dir)
    resume_state_path = destination / "resume_state.pt"
    if resume:
        if not destination.is_dir() or not resume_state_path.is_file():
            raise FileNotFoundError(f"缺少可恢复状态：{resume_state_path}")
    else:
        if destination.exists():
            raise FileExistsError(destination)
        destination.mkdir(parents=True, exist_ok=False)

    x_train = _to_cpu_tensor_bank(train_inputs, "train_inputs")
    y_train = _to_cpu_tensor_bank(train_targets, "train_targets")
    x_val = _to_cpu_tensor_bank(selection_inputs, "selection_inputs")
    y_val = _to_cpu_tensor_bank(selection_targets, "selection_targets")
    if len(x_train) != len(y_train) or len(x_val) != len(y_val):
        raise ValueError("输入与目标的样本数必须一一对应")
    if x_train.shape[-2:] == y_train.shape[-2:] or tuple(y_train.shape[-2:]) != (x_train.shape[-2] * 2, x_train.shape[-1] * 2):
        raise ValueError("目标 HR 尺寸必须是输入 LR 的两倍")
    if tuple(x_val.shape[-2:]) != tuple(x_train.shape[-2:]) or tuple(y_val.shape[-2:]) != tuple(y_train.shape[-2:]):
        raise ValueError("train 与 selection 张量尺寸必须一致")

    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = model_factory().to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates)
    amp_enabled = bool(use_amp and device_obj.type == "cuda")
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled,
        init_scale=float(amp_scaler_init_scale),
        growth_interval=int(amp_scaler_growth_interval),
    )
    sample_generator = torch.Generator(device="cpu")
    sample_generator.manual_seed(int(seed) + 33_817)

    if selection_target_role is None:
        selection_target_role = (
            "noisy_validation_target" if loss_name in {"noisy_l1", "noisy_mse", "gamma_nll", "multi_noisy_mse"}
            else ("clean_selection_reference" if selection_rule == "psnr" else "clean_validation_target")
        )
    fingerprint_hash = _canonical_hash(dict(input_fingerprint or {}))
    started_utc = datetime.now(timezone.utc).isoformat()
    configuration = {
        "seed": int(seed), "updates": int(updates), "batch_size": int(batch_size),
        "learning_rate": float(learning_rate), "loss_name": loss_name,
        "selection_rule": selection_rule, "selection_target_role": selection_target_role,
        "lambda_coarse": float(lambda_coarse), "lambda_structure": float(lambda_structure),
        "selection_every": int(selection_every), "checkpoint_every": int(checkpoint_every),
        "device": str(device_obj), "amp": amp_enabled,
        "amp_scaler": {
            "enabled": amp_enabled,
            "init_scale": float(amp_scaler_init_scale),
            "growth_interval": int(amp_scaler_growth_interval),
        },
        "train_count": len(x_train), "selection_count": len(x_val),
        "train_input_shape": list(x_train.shape[1:]), "target_shape": list(y_train.shape[1:]),
        "model_signature": _model_signature(model),
        "input_fingerprint_sha256": fingerprint_hash,
        "test_set_accessed": False, "test_set_used": False,
    }
    config_path = destination / "config.json"
    if resume:
        if not config_path.is_file():
            raise FileNotFoundError("resume run 缺少 config.json")
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config != configuration:
            raise ValueError("resume configuration/fingerprint mismatch")
    else:
        with config_path.open("x", encoding="utf-8") as stream:
            json.dump(configuration, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    command_path = destination / "command.txt"
    if command_text and not resume:
        with command_path.open("x", encoding="utf-8") as stream:
            stream.write(command_text.rstrip() + "\n")
    repo_root = Path(__file__).resolve().parents[1]
    def git_text(*arguments: str) -> str | None:
        try:
            return subprocess.check_output(["git", *arguments], cwd=repo_root, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    git_status = git_text("status", "--porcelain", "--untracked-files=all") or ""
    try:
        gpu_driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        gpu_driver = []
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
        "torch": torch.__version__, "torchvision": __import__("torchvision").__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "device": str(device_obj),
        "gpu_name": torch.cuda.get_device_name(device_obj) if device_obj.type == "cuda" else None,
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(device_obj).total_memory if device_obj.type == "cuda" else None,
        "gpu_count": torch.cuda.device_count() if device_obj.type == "cuda" else 0,
        "gpu_driver_versions": gpu_driver if device_obj.type == "cuda" else [],
    }
    environment_path = destination / "environment.json"
    if not resume:
        with environment_path.open("x", encoding="utf-8") as stream:
            json.dump(environment, stream, ensure_ascii=False, sort_keys=True, indent=2, default=str)
            stream.write("\n")

    train_log = destination / "train_log.csv"
    selection_log = destination / "selection_log.csv"
    train_fields = ["step", "lr", "loss", "pixel", "coarse", "structure", "valid_structure_fraction", "grad_norm_total", "grad_norm_pixel", "grad_norm_coarse", "grad_norm_structure", "elapsed_s"]
    selection_fields = ["step", "selection_metric", "selection_rule", "elapsed_s"]
    best_metric = -float("inf") if selection_rule == "psnr" else float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    start_step = 1
    elapsed_before = 0.0
    if resume:
        state = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        if state.get("config_hash") != config_hash or state.get("fingerprint_hash") != fingerprint_hash or state.get("source_hash") != source_hash:
            raise ValueError("resume configuration、source 或 fingerprint 不匹配")
        completed = int(state["step"])
        if not 0 <= completed <= updates:
            raise ValueError("resume step 超出训练范围")
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        scaler.load_state_dict(state["scaler_state_dict"])
        sample_generator.set_state(state["sample_generator_state"])
        random.setstate(state["python_rng_state"])
        np.random.set_state(state["numpy_rng_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if device_obj.type == "cuda" and state["cuda_rng_states"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        best_metric = float(state["best_metric"])
        best_step = int(state["best_step"])
        best_state = state["best_state_dict"]
        elapsed_before = float(state["elapsed_s"])
        start_step = completed + 1
        for log in (train_log, selection_log):
            if not log.is_file():
                raise FileNotFoundError(f"resume run 缺少日志：{log}")
            _trim_csv(log, completed)
    else:
        for path, fields in ((train_log, train_fields), (selection_log, selection_fields)):
            with path.open("x", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=fields).writeheader()

    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    started = time.perf_counter()

    def save_state(completed_step: int, elapsed_s: float) -> None:
        state = {
            "state_version": 1, "step": completed_step,
            "model_state_dict": _cpu_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "sample_generator_state": sample_generator.get_state(),
            "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all() if device_obj.type == "cuda" else None,
            "best_metric": best_metric, "best_step": best_step,
            "best_state_dict": best_state, "elapsed_s": elapsed_s,
            "config_hash": config_hash, "fingerprint_hash": fingerprint_hash, "source_hash": source_hash,
        }
        _atomic_torch_save(state, resume_state_path)
        _atomic_torch_save(
            {"model_state_dict": state["model_state_dict"], "config": configuration, "step": completed_step},
            destination / "last.pt",
        )
        if best_state is not None:
            _atomic_torch_save(
                {"model_state_dict": best_state, "config": configuration, "step": best_step,
                 "selection_metric": best_metric, "config_hash": config_hash},
                destination / "best.pt",
            )

    manifest_path = destination / "manifest.json"
    if resume and manifest_path.is_file():
        previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        started_utc = previous_manifest.get("started_utc", started_utc)

    def write_run_manifest(status: str, completed_step: int, runtime_value: Mapping[str, Any] | None = None) -> None:
        def file_hash(path: Path) -> str | None:
            if not path.is_file():
                return None
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest()
        manifest_value = {
            "run_id": destination.name, "method": loss_name, "seed": int(seed),
            "status": status, "configured_updates": int(updates), "completed_updates": int(completed_step),
            "started_utc": started_utc, "updated_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_text("rev-parse", "HEAD"), "git_branch": git_text("branch", "--show-current"),
            "git_dirty": bool(git_status), "git_dirty_entries": len(git_status.splitlines()),
            "config_sha256": config_hash, "input_fingerprint_sha256": fingerprint_hash,
            "input_fingerprint": dict(input_fingerprint or {}), "training_source_sha256": source_hash,
            "checkpoint_sha256": {name: file_hash(destination / name) for name in ("best.pt", "last.pt", "resume_state.pt")},
            "environment": environment, "runtime": dict(runtime_value or {}),
            "train_sample_count": len(x_train), "selection_sample_count": len(x_val),
            "selection_target_role": selection_target_role, "command": command_text,
            "test_set_accessed": False, "test_set_used": False,
        }
        temporary = manifest_path.with_name(manifest_path.name + ".part")
        temporary.write_text(json.dumps(manifest_value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temporary, manifest_path)

    final_step = int(start_step - 1)
    for step in range(start_step, updates + 1):
        model.train()
        indices = torch.randint(len(x_train), (batch_size,), generator=sample_generator)
        x = x_train[indices].to(device_obj, non_blocking=True)
        y = y_train[indices].to(device_obj, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device_obj.type, dtype=torch.float16, enabled=amp_enabled):
            output = _normalize_output(model(x))
        loss, parts = _loss_components(
            output, y, loss_name=loss_name, lambda_coarse=lambda_coarse,
            lambda_structure=lambda_structure,
        )
        if not torch.isfinite(loss).item():
            failure = {"step": step, "failure": "nonfinite_loss", "loss": str(loss.detach().cpu())}
            (destination / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            raise FloatingPointError(f"step {step} loss 非有限")
        grad_parts: dict[str, float | None] = {"pixel": None, "coarse": None, "structure": None}
        if parts and gradient_diagnostics_every > 0 and step % gradient_diagnostics_every == 0:
            active = (("pixel", parts["pixel"]), ("coarse", float(lambda_coarse) * parts["coarse"]), ("structure", float(lambda_structure) * parts["structure"]))
            parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
            for name, component in active:
                if name != "pixel" and (lambda_coarse if name == "coarse" else lambda_structure) == 0:
                    grad_parts[name] = 0.0
                    continue
                gradients = torch.autograd.grad(component, parameters, retain_graph=True, allow_unused=True)
                grad_parts[name] = math.sqrt(sum(float(gradient.detach().float().square().sum().item()) for gradient in gradients if gradient is not None))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_total = _grad_norm(model.parameters())
        if not math.isfinite(grad_total):
            raise FloatingPointError(f"step {step} 梯度范数非有限")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        final_step = step

        if step % 100 == 0 or step == 1 or step == updates:
            with train_log.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=train_fields)
                writer.writerow({
                    "step": step, "lr": optimizer.param_groups[0]["lr"], "loss": float(loss.item()),
                    "pixel": float(parts["pixel"].item()) if parts else float(loss.item()),
                    "coarse": float(parts["coarse"].item()) if parts else 0.0,
                    "structure": float(parts["structure"].item()) if parts else 0.0,
                    "valid_structure_fraction": float(parts["valid_structure_fraction"].item()) if parts else 0.0,
                    "grad_norm_total": grad_total, "grad_norm_pixel": grad_parts["pixel"],
                    "grad_norm_coarse": grad_parts["coarse"], "grad_norm_structure": grad_parts["structure"],
                    "elapsed_s": elapsed_before + time.perf_counter() - started,
                })
                stream.flush()

        if step % selection_every == 0 or step == updates:
            metric = _selection_value(
                model, x_val, y_val, rule=selection_rule, loss_name=loss_name,
                batch_size=batch_size, device=device_obj,
                lambda_coarse=lambda_coarse, lambda_structure=lambda_structure,
            )
            improved = metric > best_metric if selection_rule == "psnr" else metric < best_metric
            if improved:
                best_metric = metric
                best_step = step
                best_state = _cpu_state_dict(model)
            with selection_log.open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=selection_fields).writerow({
                    "step": step, "selection_metric": metric,
                    "selection_rule": selection_rule,
                    "elapsed_s": elapsed_before + time.perf_counter() - started,
                })
                stream.flush()

        elapsed = elapsed_before + time.perf_counter() - started
        if step % checkpoint_every == 0 or step == updates or (stop_after_updates is not None and step == stop_after_updates):
            save_state(step, elapsed)
            print(
                f"训练进度 {destination.name}: {step}/{updates} 更新，耗时 {elapsed / 3600.0:.2f} 小时，"
                f"当前损失 {float(loss.detach().cpu()):.6f}。",
                flush=True,
            )
        if stop_after_updates is not None and step == stop_after_updates and step < updates:
            paused_result = {
                "status": "paused", "step": step, "best_step": best_step,
                "best_selection_metric": best_metric, "selection_target_role": selection_target_role,
            }
            write_run_manifest("paused", step, paused_result)
            return paused_result

    total_elapsed = elapsed_before + time.perf_counter() - started
    _atomic_torch_save(
        {"model_state_dict": _cpu_state_dict(model), "config": configuration, "step": final_step},
        destination / "last.pt",
    )
    if best_state is None:
        raise RuntimeError("没有有效 Selection checkpoint")
    _atomic_torch_save(
        {"model_state_dict": best_state, "config": configuration, "step": best_step,
         "selection_metric": best_metric, "config_hash": config_hash},
        destination / "best.pt",
    )
    runtime = {
        "status": "complete", "updates": final_step, "best_step": best_step,
        "best_selection_metric": best_metric, "elapsed_s": total_elapsed,
        "updates_per_second": final_step / total_elapsed if total_elapsed > 0 else None,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_obj)) if device_obj.type == "cuda" else None,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_obj)) if device_obj.type == "cuda" else None,
        "device": str(device_obj), "amp": amp_enabled,
        "selection_target_role": selection_target_role,
    }
    with (destination / "runtime.json").open("x", encoding="utf-8") as stream:
        json.dump(runtime, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    write_run_manifest("complete", final_step, runtime)
    return runtime


def load_model_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    *,
    expected_config_hash: str | None = None,
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if expected_config_hash is not None and checkpoint.get("config_hash") != expected_config_hash:
        raise ValueError("checkpoint config hash 不匹配")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return checkpoint


def benchmark_in_memory_loader(
    inputs: Any,
    *,
    batch_size: int,
    worker_counts: tuple[int, ...] = (0, 2, 4),
    batches: int = 64,
) -> list[dict[str, Any]]:
    """比较内存常驻张量集经 DataLoader 的 worker 吞吐；训练仍使用确定性张量索引。"""
    from torch.utils.data import DataLoader, TensorDataset

    tensor = torch.as_tensor(inputs, dtype=torch.float32, device="cpu").contiguous()
    if tensor.ndim != 4 or len(tensor) < batch_size or batches < 1:
        raise ValueError("loader 输入或测量批次数无效")
    dataset = TensorDataset(tensor)
    result: list[dict[str, Any]] = []
    for workers in worker_counts:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
            pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0,
        )
        started = time.perf_counter()
        samples = 0
        completed = 0
        while completed < batches:
            for (batch,) in loader:
                samples += len(batch)
                completed += 1
                if completed >= batches:
                    break
        elapsed = time.perf_counter() - started
        result.append({
            "num_workers": workers, "batch_size": batch_size, "batches": batches,
            "elapsed_s": elapsed, "samples_per_second": samples / elapsed,
        })
        del loader
    return result


def run_gpu_preflight(
    *,
    model_factory: Callable[[], nn.Module],
    batch_sizes: tuple[int, ...] = (32, 64, 128),
    input_size: int = 64,
    device: str = "cuda",
    amp_modes: tuple[bool, ...] = (False, True),
    warmup_steps: int = 2,
    measured_steps: int = 6,
    learning_rate: float = 3e-4,
    amp_scaler_init_scale: float = 4096.0,
    amp_scaler_growth_interval: int = 1_000_000,
) -> list[dict[str, Any]]:
    device_obj = torch.device(device)
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("preflight learning_rate 必须为正有限值")
    if device_obj.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU preflight 需要可用 CUDA")
    if warmup_steps < 0 or measured_steps < 2:
        raise ValueError("preflight 至少测量两个 optimizer updates")
    if not math.isfinite(float(amp_scaler_init_scale)) or float(amp_scaler_init_scale) <= 0:
        raise ValueError("amp_scaler_init_scale 必须为正有限值")
    if (
        isinstance(amp_scaler_growth_interval, bool)
        or not isinstance(amp_scaler_growth_interval, int)
        or amp_scaler_growth_interval < 1
    ):
        raise ValueError("amp_scaler_growth_interval 必须为正整数")
    results: list[dict[str, Any]] = []
    for amp in amp_modes:
        stopped_for_mode = False
        for batch_size in batch_sizes:
            if stopped_for_mode:
                results.append({"batch_size": batch_size, "amp": amp, "status": "NOT_RUN_AFTER_OOM"})
                continue
            model = model_factory().to(device_obj)
            optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
            x = torch.rand(batch_size, 1, input_size, input_size, device=device_obj)
            target = torch.rand(batch_size, 1, input_size * 2, input_size * 2, device=device_obj)
            scaler = torch.amp.GradScaler(
                "cuda",
                enabled=amp,
                init_scale=float(amp_scaler_init_scale),
                growth_interval=int(amp_scaler_growth_interval),
            )
            torch.cuda.reset_peak_memory_stats(device_obj)
            memory_free_before, memory_total = torch.cuda.mem_get_info(device_obj)
            try:
                amp_delta = None
                if amp:
                    model.eval()
                    with torch.inference_mode():
                        fp32_prediction = _normalize_output(model(x)).prediction.float()
                        fp32_loss = F.l1_loss(fp32_prediction, target)
                    model.train()
                step_times: list[float] = []
                grad_norms: list[float] = []
                first_loss: float | None = None
                total_steps = warmup_steps + measured_steps
                for step_index in range(total_steps):
                    torch.cuda.synchronize(device_obj)
                    step_started = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        output = _normalize_output(model(x))
                        loss = F.l1_loss(output.prediction.float(), target)
                    if not torch.isfinite(loss).item() or not torch.isfinite(output.prediction).all().item():
                        raise FloatingPointError("preflight 出现非有限 loss 或输出")
                    if amp and step_index == 0:
                        amp_delta = {
                            "loss_abs_delta": abs(float(loss.detach().cpu()) - float(fp32_loss.detach().cpu())),
                            "output_max_abs_delta": float((output.prediction.float() - fp32_prediction).abs().max().detach().cpu()),
                            "output_relative_l2_delta": float(
                                torch.linalg.vector_norm(output.prediction.float() - fp32_prediction).detach().cpu()
                                / torch.linalg.vector_norm(fp32_prediction).clamp_min(1e-8).detach().cpu()
                            ),
                        }
                    if first_loss is None:
                        first_loss = float(loss.detach().cpu())
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = _grad_norm(model.parameters())
                    if not math.isfinite(grad_norm):
                        raise FloatingPointError("preflight 出现非有限梯度范数")
                    grad_norms.append(grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    torch.cuda.synchronize(device_obj)
                    if step_index >= warmup_steps:
                        step_times.append(time.perf_counter() - step_started)
                elapsed = float(sum(step_times))
                results.append({
                    "batch_size": batch_size, "amp": amp, "status": "PASS",
                    "amp_scaler": {
                        "enabled": bool(amp),
                        "init_scale": float(amp_scaler_init_scale),
                        "growth_interval": int(amp_scaler_growth_interval),
                    },
                    "learning_rate": float(learning_rate),
                    "warmup_steps": warmup_steps, "measured_steps": len(step_times),
                    "median_step_seconds": float(np.median(step_times)),
                    "mean_step_seconds": elapsed / len(step_times),
                    "updates_per_second": len(step_times) / elapsed,
                    "samples_per_second": batch_size * len(step_times) / elapsed,
                    "maximum_gradient_norm": max(grad_norms),
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_obj)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_obj)),
                    "free_bytes_before": int(memory_free_before), "total_bytes": int(memory_total),
                    "loss_after_preflight": float(loss.detach().cpu()),
                    "amp_vs_fp32": amp_delta,
                })
            except torch.cuda.OutOfMemoryError as exc:
                results.append({
                    "batch_size": batch_size, "amp": amp, "status": "OOM",
                    "amp_scaler": {
                        "enabled": bool(amp),
                        "init_scale": float(amp_scaler_init_scale),
                        "growth_interval": int(amp_scaler_growth_interval),
                    },
                    "learning_rate": float(learning_rate), "free_bytes_before": int(memory_free_before),
                    "error": str(exc)[:500],
                })
                stopped_for_mode = True
                optimizer.zero_grad(set_to_none=True)
                del model, optimizer, x, target, scaler
                torch.cuda.empty_cache()
            finally:
                if not stopped_for_mode:
                    del model, optimizer, x, target, scaler
                    torch.cuda.empty_cache()
            if results[-1]["status"] not in {"PASS", "OOM"}:
                stopped_for_mode = True
    return results


def profile_inference(
    *,
    model_factory: Callable[[], nn.Module],
    input_shape: tuple[int, int, int, int] = (1, 1, 64, 64),
    device: str = "cuda",
    use_amp: bool = False,
    warmup: int = 10,
    repeats: int = 50,
) -> dict[str, Any]:
    device_obj = torch.device(device)
    if len(input_shape) != 4 or input_shape[1] != 1 or min(input_shape) < 1:
        raise ValueError("input_shape 必须是 [B,1,H,W]")
    if warmup < 0 or repeats < 2:
        raise ValueError("需要至少两次正式推理测量")
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = model_factory().to(device_obj).eval()
    image = torch.rand(input_shape, dtype=torch.float32, device=device_obj)
    amp_enabled = bool(use_amp and device_obj.type == "cuda")
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)
    with torch.inference_mode():
        for _ in range(warmup):
            with torch.autocast(device_type=device_obj.type, dtype=torch.float16, enabled=amp_enabled):
                result = _normalize_output(model(image))
            if not torch.isfinite(result.prediction).all().item():
                raise FloatingPointError("推理预检产生非有限输出")
        if device_obj.type == "cuda":
            torch.cuda.synchronize(device_obj)
        samples: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            with torch.autocast(device_type=device_obj.type, dtype=torch.float16, enabled=amp_enabled):
                result = _normalize_output(model(image))
            if device_obj.type == "cuda":
                torch.cuda.synchronize(device_obj)
            samples.append(time.perf_counter() - started)
    values = np.asarray(samples, dtype=np.float64)
    return {
        "input_shape": list(input_shape), "device": str(device_obj), "amp": amp_enabled,
        "warmup": int(warmup), "repeats": int(repeats),
        "mean_latency_ms": float(values.mean() * 1000.0),
        "median_latency_ms": float(np.median(values) * 1000.0),
        "p95_latency_ms": float(np.quantile(values, 0.95) * 1000.0),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_obj)) if device_obj.type == "cuda" else None,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_obj)) if device_obj.type == "cuda" else None,
        "output_shape": list(result.prediction.shape),
    }
