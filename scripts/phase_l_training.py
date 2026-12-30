"""Phase L 单阶段 MSE 训练、固定/动态多参考选择与 checkpoint 管理。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


PHASE_L_AMP_INIT_SCALE = 4096.0
PHASE_L_AMP_GROWTH_INTERVAL = 1_000_000


def _canonical_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _same_resume_environment(saved: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """比较硬件/软件环境；Git dirty 计数会因 run 自身新增文件而变化。"""
    volatile_git_fields = {"git_dirty", "git_dirty_entries"}
    stable_saved = {key: value for key, value in saved.items() if key not in volatile_git_fields}
    stable_current = {key: value for key, value in current.items() if key not in volatile_git_fields}
    return stable_saved == stable_current


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _atomic_torch_save(value: Any, path: Path) -> None:
    temporary = path.with_name(path.name + ".part")
    torch.save(value, temporary)
    os.replace(temporary, path)


def _prediction(
    model: nn.Module,
    inputs: torch.Tensor,
    condition_vectors: torch.Tensor | None = None,
) -> torch.Tensor:
    output = model(inputs, condition_vectors) if condition_vectors is not None else model(inputs)
    value = getattr(output, "prediction", output)
    if not isinstance(value, torch.Tensor):
        raise TypeError("model 输出必须是 Tensor 或带 Tensor prediction 的结构")
    if value.ndim != 4 or value.shape[1] != 1:
        raise ValueError("model prediction 必须具有 [B,1,H,W] 形状")
    if not torch.isfinite(value).all().item():
        raise FloatingPointError("model prediction 含 NaN/Inf")
    return value.float()


def select_reference_targets(
    reference_bank: torch.Tensor,
    sample_indices: torch.Tensor,
    *,
    reference_count: int,
    target_strategy: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """从形状为 [N,R,1,H,W] 的参考库选择或平均目标，不裁剪 Gamma 尾部。"""
    if reference_bank.ndim != 5 or reference_bank.shape[2] != 1:
        raise ValueError("reference_bank 必须为 [N,R,1,H,W]")
    if sample_indices.ndim != 1 or sample_indices.dtype != torch.int64:
        raise ValueError("sample_indices 必须是一维 int64")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int):
        raise ValueError("reference_count 必须为正整数")
    if not 1 <= reference_count <= reference_bank.shape[1]:
        raise ValueError("reference_count 超出 reference_bank")
    if target_strategy not in {"single_reference", "fixed_reference_mean", "dynamic_reference_mean"}:
        raise ValueError("未知 target_strategy")
    if target_strategy == "single_reference" and reference_count != 1:
        raise ValueError("single_reference 必须使用 reference_count=1")
    if target_strategy in {"single_reference", "fixed_reference_mean"}:
        indices = torch.arange(reference_count, dtype=torch.int64)
        return reference_bank[sample_indices[:, None], indices[None, :]].mean(dim=1)

    random_keys = torch.rand(
        (len(sample_indices), reference_bank.shape[1]),
        generator=generator,
        dtype=torch.float32,
    )
    selected = torch.argsort(random_keys, dim=1)[:, :reference_count]
    return reference_bank[sample_indices[:, None], selected].mean(dim=1)


def _bank(values: Any, name: str, *, target_bank: bool = False) -> torch.Tensor:
    tensor = torch.as_tensor(values, dtype=torch.float32, device="cpu")
    if target_bank and tensor.ndim == 4:
        tensor = tensor.unsqueeze(1)
    valid = (
        tensor.ndim == 5 and tensor.shape[2] == 1
        if target_bank
        else tensor.ndim == 4 and tensor.shape[1] == 1
    )
    if not valid or len(tensor) < 1 or not torch.isfinite(tensor).all().item():
        expected = "[N,R,1,H,W]" if target_bank else "[N,1,H,W]"
        raise ValueError(f"{name} 必须为非空 finite {expected}")
    return tensor.contiguous()


def _model_signature(model: nn.Module) -> dict[str, Any]:
    return {
        "class": f"{model.__class__.__module__}.{model.__class__.__qualname__}",
        "state_shapes": {name: list(value.shape) for name, value in model.state_dict().items()},
        "parameters_total": int(sum(parameter.numel() for parameter in model.parameters())),
        "parameters_trainable": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
    }


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    candidates = (
        "scripts/phase_l_data.py",
        "scripts/phase_l_metrics.py",
        "scripts/phase_l_models.py",
        "scripts/phase_l_supervision.py",
        "scripts/phase_l_runner.py",
        "scripts/phase_l_multireference_runner.py",
        "scripts/phase_l_screen_writer.py",
        "scripts/phase_l_training.py",
        "scripts/phase_l_robustness_runner.py",
        "scripts/phase_k_models.py",
        "scripts/phase_k_training.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py",
    )
    return {relative: _sha256_file(root / relative) for relative in candidates if (root / relative).is_file()}


def _environment(device: torch.device) -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if device.type == "cuda":
        record.update({
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory),
        })
    root = Path(__file__).resolve().parents[1]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        record.update({"git_commit": head, "git_dirty": bool(status), "git_dirty_entries": len(status.splitlines())})
    except (OSError, subprocess.CalledProcessError):
        record.update({"git_commit": None, "git_dirty": None, "git_dirty_entries": None})
    return record


def _selection_psnr(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    condition_vectors: torch.Tensor | None = None,
) -> float:
    model.eval()
    values: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            x = inputs[start : start + batch_size].to(device, non_blocking=True)
            y = targets[start : start + batch_size].to(device, non_blocking=True)
            conditions = (
                condition_vectors[start : start + batch_size].to(device, non_blocking=True)
                if condition_vectors is not None
                else None
            )
            prediction = _prediction(model, x, conditions)
            if prediction.shape != y.shape:
                raise ValueError(f"Selection prediction shape {tuple(prediction.shape)} != target {tuple(y.shape)}")
            mse = (prediction - y).square().mean(dim=(1, 2, 3)).clamp_min(1e-20)
            values.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
    if not values or not np.isfinite(values).all():
        raise FloatingPointError("Selection PSNR 缺失或非有限")
    return float(np.mean(values, dtype=np.float64))


def _checkpoint_hashes(run_dir: Path) -> dict[str, str | None]:
    paths = {
        "best.pt": run_dir / "checkpoints/best.pt",
        "last.pt": run_dir / "checkpoints/last.pt",
        "resume_state.pt": run_dir / "checkpoints/resume_state.pt",
    }
    return {name: _sha256_file(path) if path.is_file() else None for name, path in paths.items()}


def _write_manifest(
    run_dir: Path,
    *,
    status: str,
    completed_updates: int,
    config_sha256: str,
    fingerprint_sha256: str,
    input_fingerprint: Mapping[str, Any],
    training_target_role: str,
    selection_target_role: str,
    seed: int,
    updates: int,
    source_hashes: Mapping[str, str],
    environment: Mapping[str, Any],
    runtime: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "run_id": run_dir.name,
        "status": status,
        "seed": int(seed),
        "configured_updates": int(updates),
        "completed_updates": int(completed_updates),
        "config_sha256": config_sha256,
        "input_fingerprint_sha256": fingerprint_sha256,
        "input_fingerprint": dict(input_fingerprint),
        "training_target_role": training_target_role,
        "selection_target_role": selection_target_role,
        "source_sha256": dict(source_hashes),
        "environment": dict(environment),
        "checkpoint_sha256": _checkpoint_hashes(run_dir),
        "runtime": dict(runtime or {}),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    destination = run_dir / "manifest.json"
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return manifest


def train_phase_l_stage(
    *,
    run_dir: str | Path,
    model: nn.Module,
    train_inputs: Any,
    train_reference_bank: Any,
    selection_inputs: Any,
    selection_targets: Any,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    scale_factor: int,
    target_strategy: str,
    reference_count: int,
    training_target_role: str,
    selection_target_role: str,
    selection_every: int = 500,
    checkpoint_every: int = 500,
    log_every: int = 100,
    device: str = "cuda",
    use_amp: bool = True,
    allow_negative_inputs: bool = False,
    training_pixel_mask: Any | None = None,
    train_condition_vectors: Any | None = None,
    selection_condition_vectors: Any | None = None,
    input_fingerprint: Mapping[str, Any] | None = None,
    resume: bool = False,
    stop_after_updates: int | None = None,
) -> dict[str, Any]:
    """训练一个 Phase L 单阶段；训练目标和 clean development 选择目标明确分离。"""
    if isinstance(updates, bool) or not isinstance(updates, int) or updates < 1:
        raise ValueError("updates 必须为正整数")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    if scale_factor not in {1, 2}:
        raise ValueError("scale_factor 仅支持 1 或 2")
    if min(selection_every, checkpoint_every, log_every) < 1:
        raise ValueError("日志、Selection 和 checkpoint 间隔必须为正整数")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate 必须为正 finite")
    if not training_target_role or not selection_target_role:
        raise ValueError("training_target_role 与 selection_target_role 必须显式填写")

    run_path = Path(run_dir)
    if resume:
        if not run_path.is_dir() or not (run_path / "checkpoints/resume_state.pt").is_file():
            raise FileNotFoundError(f"缺少可恢复 Phase L 状态：{run_path}")
    elif run_path.exists():
        raise FileExistsError(run_path)

    x_train = _bank(train_inputs, "train_inputs")
    y_train = _bank(train_reference_bank, "train_reference_bank", target_bank=True)
    x_selection = _bank(selection_inputs, "selection_inputs")
    y_selection = _bank(selection_targets, "selection_targets")
    if len(x_train) != len(y_train) or len(x_selection) != len(y_selection):
        raise ValueError("输入与目标组数必须一一对应")
    if y_train.shape[-2:] != (x_train.shape[-2] * scale_factor, x_train.shape[-1] * scale_factor):
        raise ValueError("训练 target 尺寸与 scale_factor 不符")
    if y_selection.shape[-2:] != (x_selection.shape[-2] * scale_factor, x_selection.shape[-1] * scale_factor):
        raise ValueError("Selection target 尺寸与 scale_factor 不符")
    if tuple(x_train.shape[1:]) != tuple(x_selection.shape[1:]):
        raise ValueError("train 与 Selection 输入尺寸不一致")
    if float(y_train.min()) < 0.0:
        raise ValueError("强度域监督 target 必须 non-negative")
    if not allow_negative_inputs and (float(x_train.min()) < 0.0 or float(x_selection.min()) < 0.0):
        raise ValueError("原始强度域输入必须 non-negative；内部表示须显式 allow_negative_inputs")
    if float(y_selection.min()) < 0.0 or float(y_selection.max()) > 1.0:
        raise ValueError("Selection clean reference 必须位于固定 [0,1] 表示域")
    if not 1 <= reference_count <= y_train.shape[1]:
        raise ValueError("reference_count 超出训练 reference bank")
    if target_strategy not in {"single_reference", "fixed_reference_mean", "dynamic_reference_mean"}:
        raise ValueError("未知 target_strategy")
    if target_strategy == "single_reference" and reference_count != 1:
        raise ValueError("single_reference 必须使用 reference_count=1")
    if stop_after_updates is not None and not 1 <= stop_after_updates <= updates:
        raise ValueError("stop_after_updates 超出训练 update 范围")
    if not input_fingerprint:
        raise ValueError("必须提供绑定 split 与输入来源的 input_fingerprint")

    pixel_mask = None
    pixel_mask_sha256 = None
    if training_pixel_mask is not None:
        pixel_mask_raw = torch.as_tensor(training_pixel_mask, device="cpu")
        expected_mask_shape = (len(x_train), 1, *y_train.shape[-2:])
        if tuple(pixel_mask_raw.shape) != expected_mask_shape:
            raise ValueError(f"training_pixel_mask 必须为 {expected_mask_shape}")
        if pixel_mask_raw.is_floating_point():
            if not torch.isfinite(pixel_mask_raw).all().item() or (pixel_mask_raw < 0).any().item() or (
                pixel_mask_raw > 1
            ).any().item():
                raise ValueError("training_pixel_mask 浮点值必须有限并位于 [0,1]")
        pixel_mask = pixel_mask_raw.bool().contiguous()
        valid_per_sample = pixel_mask.sum(dim=(1, 2, 3))
        if (valid_per_sample < 1).any().item():
            raise ValueError("training_pixel_mask 每个样本必须保留至少一个有效像素")
        pixel_mask_sha256 = hashlib.sha256(pixel_mask.numpy().tobytes(order="C")).hexdigest()

    train_conditions = None
    selection_conditions = None
    train_conditions_sha256 = None
    selection_conditions_sha256 = None
    if (train_condition_vectors is None) != (selection_condition_vectors is None):
        raise ValueError("train_condition_vectors 与 selection_condition_vectors 必须同时提供")
    if train_condition_vectors is not None:
        train_conditions = torch.as_tensor(train_condition_vectors, dtype=torch.float32, device="cpu").contiguous()
        selection_conditions = torch.as_tensor(
            selection_condition_vectors, dtype=torch.float32, device="cpu"
        ).contiguous()
        if train_conditions.ndim != 2 or train_conditions.shape[0] != len(x_train) or train_conditions.shape[1] < 1:
            raise ValueError("train_condition_vectors 必须为 [N,D]")
        if selection_conditions.ndim != 2 or selection_conditions.shape[0] != len(x_selection) or (
            selection_conditions.shape[1] != train_conditions.shape[1]
        ):
            raise ValueError("selection_condition_vectors 必须为对应的 [N,D]")
        if not torch.isfinite(train_conditions).all().item() or not torch.isfinite(selection_conditions).all().item():
            raise ValueError("condition vectors 必须为 finite")
        train_conditions_sha256 = hashlib.sha256(train_conditions.numpy().tobytes(order="C")).hexdigest()
        selection_conditions_sha256 = hashlib.sha256(
            selection_conditions.numpy().tobytes(order="C")
        ).hexdigest()

    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但当前设备不可见")
    if not resume:
        run_path.mkdir(parents=True, exist_ok=False)
        (run_path / "checkpoints").mkdir(exist_ok=False)

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if device_obj.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    sample_generator = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    target_generator = torch.Generator(device="cpu").manual_seed(int(seed) + 2)
    model = model.to(device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=updates)
    amp_enabled = bool(use_amp and device_obj.type == "cuda")
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=PHASE_L_AMP_INIT_SCALE,
        growth_interval=PHASE_L_AMP_GROWTH_INTERVAL,
        enabled=amp_enabled,
    )
    fingerprint = dict(input_fingerprint)
    fingerprint["training_pixel_mask_sha256"] = pixel_mask_sha256
    fingerprint["train_condition_vectors_sha256"] = train_conditions_sha256
    fingerprint["selection_condition_vectors_sha256"] = selection_conditions_sha256
    fingerprint_sha256 = _canonical_hash(fingerprint)
    source_hashes = _source_hashes()
    environment = _environment(device_obj)
    configuration = {
        "seed": int(seed),
        "updates": int(updates),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "scale_factor": int(scale_factor),
        "loss": "MSE",
        "target_strategy": target_strategy,
        "reference_count": int(reference_count),
        "training_target_role": training_target_role,
        "selection_target_role": selection_target_role,
        "selection_rule": "mean per-image PSNR on clean development reference",
        "selection_every": int(selection_every),
        "checkpoint_every": int(checkpoint_every),
        "log_every": int(log_every),
        "device": str(device_obj),
        "amp_enabled": amp_enabled,
        "amp_scaler_init_scale": PHASE_L_AMP_INIT_SCALE if amp_enabled else None,
        "amp_scaler_growth_interval": PHASE_L_AMP_GROWTH_INTERVAL if amp_enabled else None,
        "allow_negative_inputs": bool(allow_negative_inputs),
        "training_pixel_mask_sha256": pixel_mask_sha256,
        "condition_dim": int(train_conditions.shape[1]) if train_conditions is not None else None,
        "train_condition_vectors_sha256": train_conditions_sha256,
        "selection_condition_vectors_sha256": selection_conditions_sha256,
        "model_signature": _model_signature(model),
        "input_fingerprint_sha256": fingerprint_sha256,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    config_path = run_path / "config.json"
    environment_path = run_path / "environment.json"
    train_log_path = run_path / "train_log.csv"
    selection_log_path = run_path / "selection_log.csv"
    command_path = run_path / "command.txt"
    manifest_path = run_path / "manifest.json"

    if resume:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config != configuration:
            raise ValueError("resume configuration or input fingerprint mismatch")
        config_sha256 = _sha256_file(config_path)
        if not _same_resume_environment(json.loads(environment_path.read_text(encoding="utf-8")), environment):
            raise ValueError("resume environment changed")
    else:
        config_path.write_text(
            json.dumps(configuration, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        environment_path.write_text(
            json.dumps(environment, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        command_path.write_text(
            f"train_phase_l_stage run_id={run_path.name} seed={seed} updates={updates} device={device_obj}\n",
            encoding="utf-8",
        )
        config_sha256 = _sha256_file(config_path)
    if manifest_path.is_file() and not resume:
        raise FileExistsError(manifest_path)

    best_score = -math.inf
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    start_step = 1
    elapsed_before = 0.0
    if resume:
        saved = torch.load(
            run_path / "checkpoints/resume_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        if saved.get("config_sha256") != config_sha256 or saved.get("input_fingerprint_sha256") != fingerprint_sha256:
            raise ValueError("resume checkpoint configuration/input fingerprint mismatch")
        if saved.get("source_sha256") != source_hashes:
            raise ValueError("resume checkpoint source SHA256 mismatch")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        scaler.load_state_dict(saved["scaler_state_dict"])
        sample_generator.set_state(saved["sample_generator_state"])
        target_generator.set_state(saved["target_generator_state"])
        random.setstate(saved["python_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        if device_obj.type == "cuda" and saved.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        best_score = float(saved["best_selection_psnr_db"])
        best_step = int(saved["best_step"])
        best_state = saved["best_model_state"]
        start_step = int(saved["completed_updates"]) + 1
        elapsed_before = float(saved.get("elapsed_s", 0.0))
        if start_step > updates:
            raise ValueError("resume checkpoint 已完成配置中的全部 updates")

    def save_training_state(completed: int, elapsed_s: float) -> None:
        state = {
            "model_state_dict": _cpu_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "completed_updates": int(completed),
            "best_selection_psnr_db": float(best_score),
            "best_step": int(best_step),
            "best_model_state": best_state,
            "sample_generator_state": sample_generator.get_state(),
            "target_generator_state": target_generator.get_state(),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device_obj.type == "cuda" else [],
            "elapsed_s": float(elapsed_s),
            "config_sha256": config_sha256,
            "input_fingerprint_sha256": fingerprint_sha256,
            "source_sha256": source_hashes,
        }
        _atomic_torch_save(state, run_path / "checkpoints/resume_state.pt")
        _atomic_torch_save(
            {
                "model_state_dict": _cpu_state_dict(model),
                "step": int(completed),
                "config_sha256": config_sha256,
                "input_fingerprint_sha256": fingerprint_sha256,
            },
            run_path / "checkpoints/last.pt",
        )

    train_stream = train_log_path.open("a" if resume else "x", newline="", encoding="utf-8")
    selection_stream = selection_log_path.open("a" if resume else "x", newline="", encoding="utf-8")
    train_fields = ("update", "loss", "gradient_norm", "learning_rate", "elapsed_s", "target_strategy", "reference_count")
    selection_fields = ("update", "selection_psnr_db", "selection_target_role")
    train_writer = csv.DictWriter(train_stream, fieldnames=train_fields)
    selection_writer = csv.DictWriter(selection_stream, fieldnames=selection_fields)
    if not resume:
        train_writer.writeheader()
        selection_writer.writeheader()
        train_stream.flush()
        selection_stream.flush()

    started = time.perf_counter()
    final_step = start_step - 1
    try:
        for step in range(start_step, updates + 1):
            model.train()
            indices = torch.randint(len(x_train), (batch_size,), generator=sample_generator)
            x = x_train[indices].to(device_obj, non_blocking=True)
            y = select_reference_targets(
                y_train,
                indices,
                reference_count=reference_count,
                target_strategy=target_strategy,
                generator=target_generator,
            ).to(device_obj, non_blocking=True)
            conditions = train_conditions[indices].to(device_obj, non_blocking=True) if train_conditions is not None else None
            mask_batch = pixel_mask[indices].to(device_obj, non_blocking=True) if pixel_mask is not None else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_obj.type, dtype=torch.float16, enabled=amp_enabled):
                prediction = _prediction(model, x, conditions)
                if prediction.shape != y.shape:
                    raise ValueError(f"train prediction shape {tuple(prediction.shape)} != target {tuple(y.shape)}")
                squared_error = (prediction - y).square()
                if mask_batch is None:
                    loss = squared_error.mean()
                else:
                    valid_count = mask_batch.sum(dim=(1, 2, 3)).clamp_min(1)
                    per_sample_loss = (squared_error * mask_batch).sum(dim=(1, 2, 3)) / valid_count
                    loss = per_sample_loss.mean()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"update {step} loss 非有限")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            squared = sum(
                float(parameter.grad.detach().float().square().sum().item())
                for parameter in model.parameters()
                if parameter.grad is not None
            )
            gradient_norm = math.sqrt(squared)
            if not math.isfinite(gradient_norm):
                raise FloatingPointError(f"update {step} gradient norm 非有限")
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            final_step = step
            elapsed = elapsed_before + time.perf_counter() - started

            if step % log_every == 0 or step == 1 or step == updates:
                train_writer.writerow({
                    "update": step,
                    "loss": float(loss.detach().cpu()),
                    "gradient_norm": gradient_norm,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "elapsed_s": elapsed,
                    "target_strategy": target_strategy,
                    "reference_count": reference_count,
                })
                train_stream.flush()

            if step % selection_every == 0 or step == updates:
                score = _selection_psnr(
                    model,
                    x_selection,
                    y_selection,
                    batch_size=batch_size,
                    device=device_obj,
                    condition_vectors=selection_conditions,
                )
                if score > best_score:
                    best_score = score
                    best_step = step
                    best_state = _cpu_state_dict(model)
                    _atomic_torch_save(
                        {
                            "model_state_dict": best_state,
                            "step": best_step,
                            "selection_psnr_db": best_score,
                            "config_sha256": config_sha256,
                            "input_fingerprint_sha256": fingerprint_sha256,
                        },
                        run_path / "checkpoints/best.pt",
                    )
                selection_writer.writerow({
                    "update": step,
                    "selection_psnr_db": score,
                    "selection_target_role": selection_target_role,
                })
                selection_stream.flush()

            if step % checkpoint_every == 0 or step == updates:
                elapsed = elapsed_before + time.perf_counter() - started
                save_training_state(step, elapsed)
                _write_manifest(
                    run_path,
                    status="training",
                    completed_updates=step,
                    config_sha256=config_sha256,
                    fingerprint_sha256=fingerprint_sha256,
                    input_fingerprint=fingerprint,
                    training_target_role=training_target_role,
                    selection_target_role=selection_target_role,
                    seed=seed,
                    updates=updates,
                    source_hashes=source_hashes,
                    environment=environment,
                    runtime={"elapsed_s": elapsed, "updates_per_second": step / max(elapsed, 1e-12)},
                )

            if stop_after_updates is not None and step >= stop_after_updates and step < updates:
                elapsed = elapsed_before + time.perf_counter() - started
                if step % checkpoint_every != 0:
                    save_training_state(step, elapsed)
                result = {
                    "status": "paused",
                    "completed_updates": step,
                    "best_step": best_step,
                    "best_selection_psnr_db": best_score,
                    "elapsed_s": elapsed,
                }
                _write_manifest(
                    run_path,
                    status="paused",
                    completed_updates=step,
                    config_sha256=config_sha256,
                    fingerprint_sha256=fingerprint_sha256,
                    input_fingerprint=fingerprint,
                    training_target_role=training_target_role,
                    selection_target_role=selection_target_role,
                    seed=seed,
                    updates=updates,
                    source_hashes=source_hashes,
                    environment=environment,
                    runtime=result,
                )
                return result

        elapsed = elapsed_before + time.perf_counter() - started
        if best_state is None:
            raise RuntimeError("未产生有限 Selection checkpoint")
        _atomic_torch_save(
            {
                "model_state_dict": _cpu_state_dict(model),
                "step": final_step,
                "config_sha256": config_sha256,
                "input_fingerprint_sha256": fingerprint_sha256,
            },
            run_path / "checkpoints/last.pt",
        )
        runtime = {
            "status": "complete",
            "completed_updates": final_step,
            "best_step": best_step,
            "best_selection_psnr_db": best_score,
            "elapsed_s": elapsed,
            "updates_per_second": final_step / max(elapsed, 1e-12),
            "device": str(device_obj),
            "amp_enabled": amp_enabled,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_obj)) if device_obj.type == "cuda" else None,
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_obj)) if device_obj.type == "cuda" else None,
        }
        (run_path / "runtime.json").write_text(
            json.dumps(runtime, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _write_manifest(
            run_path,
            status="complete",
            completed_updates=final_step,
            config_sha256=config_sha256,
            fingerprint_sha256=fingerprint_sha256,
            input_fingerprint=fingerprint,
            training_target_role=training_target_role,
            selection_target_role=selection_target_role,
            seed=seed,
            updates=updates,
            source_hashes=source_hashes,
            environment=environment,
            runtime=runtime,
        )
        return runtime
    except Exception as exc:
        elapsed = elapsed_before + time.perf_counter() - started
        try:
            if final_step >= start_step:
                save_training_state(final_step, elapsed)
            (run_path / "failure.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "failed_update": final_step + 1,
                        "exception_type": type(exc).__name__,
                        "exception": str(exc),
                        "test_set_accessed": False,
                        "test_set_used": False,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            _write_manifest(
                run_path,
                status="failed",
                completed_updates=final_step,
                config_sha256=config_sha256,
                fingerprint_sha256=fingerprint_sha256,
                input_fingerprint=fingerprint,
                training_target_role=training_target_role,
                selection_target_role=selection_target_role,
                seed=seed,
                updates=updates,
                source_hashes=source_hashes,
                environment=environment,
                runtime={"elapsed_s": elapsed},
            )
        finally:
            raise
    finally:
        train_stream.close()
        selection_stream.close()


def load_phase_l_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    *,
    strict: bool = True,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    if strict is not True:
        raise ValueError("Phase L 正式 checkpoint 必须 strict=True")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise ValueError("Phase L checkpoint 缺少 model_state_dict")
    if expected_config_sha256 is not None and payload.get("config_sha256") != expected_config_sha256:
        raise ValueError("checkpoint config SHA256 与预期不符")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return payload


def freeze_phase_l_checkpoint(
    run_dir: str | Path,
    *,
    checkpoint_name: str = "best.pt",
) -> dict[str, Any]:
    """将完成 run 的 checkpoint 与其 manifest 绑定为只读评价输入。"""
    run_path = Path(run_dir)
    manifest_path = run_path / "manifest.json"
    checkpoint_path = run_path / "checkpoints" / checkpoint_name
    freeze_path = run_path / "checkpoint_freeze.json"
    if freeze_path.exists():
        raise FileExistsError(f"checkpoint 已冻结：{freeze_path}")
    if not manifest_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError("冻结前必须存在 manifest 与 checkpoint")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("只有 complete Phase L run 才能冻结")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError("Phase L run 的 test flags 必须保持 false 才能冻结")
    checkpoint_hash = _sha256_file(checkpoint_path)
    recorded_hash = manifest.get("checkpoint_sha256", {}).get(checkpoint_name)
    if checkpoint_hash != recorded_hash:
        raise ValueError("checkpoint SHA256 与 complete manifest 不一致")
    freeze = {
        "run_id": run_path.name,
        "checkpoint": str(Path("checkpoints") / checkpoint_name),
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": _sha256_file(manifest_path),
        "config_sha256": manifest.get("config_sha256"),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    freeze_path.write_text(
        json.dumps(freeze, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return freeze
