"""Deterministic training primitives and intensity-domain baselines for Task A."""
from __future__ import annotations

import copy
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

from experiments.phase_g_sar_jdsr_20261201.task_a_data import make_degraded_sample
from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction


_PROTECTED_FLAGS = (
    "test_set_accessed",
    "test_set_used",
    "confirmation_payload_accessed",
    "confirmation_payload_used",
)


def create_unique_run_dir(path: str | Path) -> Path:
    """Create a new run directory; collisions fail instead of reusing outputs."""
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def write_json_new(path: str | Path, content: Mapping[str, Any]) -> None:
    """Write a JSON artifact once, refusing to replace prior run evidence."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def save_checkpoint_new(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Save one checkpoint to a new file without silently overwriting it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        torch.save(dict(payload), stream)
        stream.flush()
    return destination


def validate_run_metadata(metadata: Mapping[str, Any]) -> None:
    missing = [key for key in _PROTECTED_FLAGS if key not in metadata]
    if missing:
        raise ValueError(f"run metadata is missing protection flags: {missing}")
    invalid = [key for key in _PROTECTED_FLAGS if metadata[key] is not False]
    if invalid:
        raise ValueError(f"protected payload flags must remain false: {invalid}")


def seed_everything(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_image_batch(values: torch.Tensor, name: str) -> None:
    if not isinstance(values, torch.Tensor) or values.ndim != 4 or values.shape[1] != 1:
        raise ValueError(f"{name} must have shape [N, 1, H, W]")
    if min(values.shape) < 1 or not values.is_floating_point():
        raise ValueError(f"{name} must have positive dimensions and floating-point dtype")
    if not torch.isfinite(values).all().item():
        raise ValueError(f"{name} contains NaN or Inf")


def bicubic_x2(image: torch.Tensor) -> torch.Tensor:
    """Apply the common 2x bicubic interpolation without range postprocessing."""
    _validate_image_batch(image, "bicubic input")
    return F.interpolate(image, scale_factor=2.0, mode="bicubic", align_corners=False)


def lee_filter_intensity(image: np.ndarray, looks: int, window: int = 7) -> np.ndarray:
    """Apply the local-means Lee estimator for known Gamma intensity looks."""
    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 2 or min(source.shape) < 1 or not np.isfinite(source).all():
        raise ValueError("Lee input must be a finite 2D intensity image")
    if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)) or looks not in (1, 4):
        raise ValueError("Task A Lee baseline requires known looks L in {1, 4}")
    if isinstance(window, bool) or not isinstance(window, int) or window != 7:
        raise ValueError("Task A freezes a 7x7 Lee window")
    local_mean = ndimage.uniform_filter(source, size=window, mode="reflect")
    local_second = ndimage.uniform_filter(source * source, size=window, mode="reflect")
    local_variance = np.maximum(local_second - local_mean * local_mean, 0.0)
    noise_variance = local_mean * local_mean / float(looks)
    signal_variance = np.maximum(local_variance - noise_variance, 0.0)
    weight = signal_variance / np.maximum(signal_variance + noise_variance, 1e-12)
    return (local_mean + weight * (source - local_mean)).astype(np.float32)


def _selection_score(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, device: torch.device) -> float:
    _validate_image_batch(inputs, "selection inputs")
    _validate_image_batch(targets, "selection targets")
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("selection inputs and targets must have the same sample count")
    model.eval()
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, inputs.shape[0], 16):
            stop = min(start + 16, inputs.shape[0])
            prediction = model(inputs[start:stop].to(device))
            target = targets[start:stop].to(device)
            if prediction.shape != target.shape:
                raise ValueError("selection prediction and target shapes do not match")
            if not torch.isfinite(prediction).all().item():
                raise FloatingPointError("non-finite selection prediction")
            error = prediction.clamp(0.0, 1.0) - target
            per_image_mse = torch.mean(error.to(torch.float64) ** 2, dim=(1, 2, 3)).cpu().numpy()
            scores.extend(math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / float(mse)) for mse in per_image_mse)
    return float(np.mean(np.asarray(scores, dtype=np.float64)))


def _cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _rng_state(generator: torch.Generator) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "batch_generator": generator.get_state(),
    }


def _restore_rng_state(state: Mapping[str, Any], generator: torch.Generator) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    generator.set_state(state["batch_generator"])


def fit_supervised(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    selection_inputs: torch.Tensor,
    selection_targets: torch.Tensor,
    config: Mapping[str, Any],
    checkpoint_dir: str | Path | None = None,
    run_key: str | None = None,
    resume_from: str | Path | None = None,
    stop_after: int | None = None,
) -> dict[str, Any]:
    """Train with deterministic sampling and selection-only checkpoint choice.

    ``config['updates']`` is the frozen total budget. ``stop_after`` supports a
    deliberate interruption while retaining the same configuration for resume.
    Checkpoint paths include their update count and are always create-once.
    """
    for name, values in (("inputs", inputs), ("targets", targets)):
        _validate_image_batch(values, name)
    if inputs.shape[0] != targets.shape[0]:
        raise ValueError("training inputs and targets must have the same sample count")
    _validate_image_batch(selection_inputs, "selection inputs")
    _validate_image_batch(selection_targets, "selection targets")
    if selection_inputs.shape[0] != selection_targets.shape[0] or selection_inputs.shape[0] < 1:
        raise ValueError("selection inputs and targets must have the same positive sample count")
    if inputs.shape[0] < 1 or not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("training requires non-empty data and at least one trainable parameter")
    required = ("updates", "batch_size", "learning_rate", "eval_every", "seed", "config_hash")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"training config is missing: {missing}")
    total_updates = config["updates"]
    batch_size = config["batch_size"]
    eval_every = config["eval_every"]
    seed = config["seed"]
    learning_rate = config["learning_rate"]
    config_hash = config["config_hash"]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (total_updates, batch_size, eval_every)):
        raise ValueError("updates, batch_size and eval_every must be positive integers")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(learning_rate, (int, float)) or not math.isfinite(float(learning_rate)) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not isinstance(config_hash, str) or not config_hash:
        raise ValueError("config_hash must be a non-empty string")
    end_update = total_updates if stop_after is None else stop_after
    if isinstance(end_update, bool) or not isinstance(end_update, int) or not 1 <= end_update <= total_updates:
        raise ValueError("stop_after must be within the frozen update budget")
    if (checkpoint_dir is None) != (run_key is None):
        raise ValueError("checkpoint_dir and run_key must be provided together")
    checkpoint_root = None if checkpoint_dir is None else Path(checkpoint_dir)
    if checkpoint_root is not None and not checkpoint_root.is_dir():
        raise FileNotFoundError(f"checkpoint directory does not exist: {checkpoint_root}")

    device = next(model.parameters()).device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    start_update = 0
    best_score = _selection_score(model, selection_inputs, selection_targets, device)
    best_step = 0
    best_state = _cpu_state_dict(model)
    if resume_from is not None:
        checkpoint = torch.load(Path(resume_from), map_location=device, weights_only=False)
        if checkpoint.get("config_hash") != config_hash:
            raise ValueError("resume checkpoint config hash does not match the frozen config")
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_update = int(checkpoint["step"])
        best_score = float(checkpoint["best_selection_psnr_db"])
        best_step = int(checkpoint["best_step"])
        best_state = checkpoint["best_model_state"]
        _restore_rng_state(checkpoint["rng_state"], generator)
        if start_update >= end_update:
            raise ValueError("resume checkpoint already reached the requested stop_after")
    elif start_update == 0:
        # The batch generator is independent, while seed_everything fixes any
        # stochastic layers and records aligned Python/NumPy/PyTorch streams.
        seed_everything(seed)
        generator.manual_seed(seed)

    model.train()
    loss_history: list[dict[str, Any]] = []
    selection_history: list[dict[str, Any]] = [
        {"step": start_update, "mean_per_group_psnr_db": best_score, "selected": start_update == best_step}
    ]
    latest_checkpoint: Path | None = None
    started = time.perf_counter()
    for step in range(start_update + 1, end_update + 1):
        indices = torch.randint(0, inputs.shape[0], (batch_size,), generator=generator)
        batch_inputs = inputs[indices].to(device)
        batch_targets = targets[indices].to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch_inputs)
        if prediction.shape != batch_targets.shape:
            raise ValueError("training prediction and target shapes do not match")
        if not torch.isfinite(prediction).all().item():
            raise FloatingPointError("non-finite training prediction")
        loss = F.l1_loss(prediction, batch_targets)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        for parameter in model.parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all().item():
                raise FloatingPointError("non-finite training gradient")
        optimizer.step()
        loss_history.append({"step": step, "training_l1": float(loss.detach().cpu())})

        should_evaluate = step % eval_every == 0 or step == end_update
        if should_evaluate:
            score = _selection_score(model, selection_inputs, selection_targets, device)
            improved = score > best_score
            if improved:
                best_score = score
                best_step = step
                best_state = _cpu_state_dict(model)
            selection_history.append(
                {"step": step, "mean_per_group_psnr_db": score, "selected": improved}
            )
            if checkpoint_root is not None:
                latest_checkpoint = save_checkpoint_new(
                    checkpoint_root / f"{run_key}_step_{step:06d}.pt",
                    {
                        "schema_version": 1,
                        "config_hash": config_hash,
                        "step": step,
                        "model_state": _cpu_state_dict(model),
                        "optimizer_state": optimizer.state_dict(),
                        "best_model_state": best_state,
                        "best_selection_psnr_db": best_score,
                        "best_step": best_step,
                        "rng_state": _rng_state(generator),
                    },
                )
    elapsed = time.perf_counter() - started
    model.load_state_dict(best_state, strict=True)
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    return {
        "updates": end_update,
        "start_update": start_update,
        "best_step": best_step,
        "best_selection_psnr_db": best_score,
        "mean_training_l1": float(np.mean([row["training_l1"] for row in loss_history])) if loss_history else None,
        "elapsed_seconds": elapsed,
        "updates_per_second": (end_update - start_update) / elapsed if elapsed > 0 else math.inf,
        "parameter_count": parameter_count,
        "latest_checkpoint": latest_checkpoint,
        "training_log": loss_history,
        "selection_log": selection_history,
    }


def materialize_group_tensors(group_ids: list[int] | tuple[int, ...], looks: int) -> dict[str, Any]:
    """Generate fixed Task A arrays in caller order for one known group role."""
    if not group_ids:
        raise ValueError("group_ids must not be empty")
    samples = [make_degraded_sample(group_id, looks=looks) for group_id in group_ids]
    if len({sample["role"] for sample in samples}) != 1:
        raise ValueError("materialized tensor batch must contain only one split role")
    return {
        "group_ids": tuple(int(sample["group_id"]) for sample in samples),
        "role": samples[0]["role"],
        "scene_types": tuple(sample["scene_type"] for sample in samples),
        "x": torch.from_numpy(np.stack([sample["reference"] for sample in samples])[:, None]),
        "z": torch.from_numpy(np.stack([sample["clean_lr"] for sample in samples])[:, None]),
        "y": torch.from_numpy(np.stack([sample["observation"] for sample in samples])[:, None]),
    }


def predict_tensor(model: nn.Module, inputs: torch.Tensor, batch_size: int = 16) -> np.ndarray:
    """Run inference in fixed order, with no resizing, stretching or output clamp."""
    _validate_image_batch(inputs, "prediction inputs")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    device = next(model.parameters()).device
    model.eval()
    pieces: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, inputs.shape[0], batch_size):
            prediction = model(inputs[start : start + batch_size].to(device))
            if prediction.ndim != 4 or prediction.shape[0] != min(batch_size, inputs.shape[0] - start) or prediction.shape[1] != 1:
                raise ValueError("prediction must preserve batch size and use one output channel")
            if not torch.isfinite(prediction).all().item():
                raise FloatingPointError("non-finite inference output")
            pieces.append(prediction.detach().cpu().numpy()[:, 0])
    return np.concatenate(pieces, axis=0).astype(np.float32, copy=False)


def bicubic_predictor(inputs: torch.Tensor) -> np.ndarray:
    return bicubic_x2(inputs).cpu().numpy()[:, 0].astype(np.float32, copy=False)


def lee_bicubic_predictor(inputs: torch.Tensor, looks: int) -> np.ndarray:
    _validate_image_batch(inputs, "Lee inputs")
    filtered = np.stack([lee_filter_intensity(image[0].numpy(), looks=looks) for image in inputs])
    filtered_tensor = torch.from_numpy(filtered[:, None])
    return bicubic_predictor(filtered_tensor)


def evaluate_group_set(
    data: Mapping[str, Any],
    looks: int,
    predictors: Mapping[str, Callable[[torch.Tensor], np.ndarray]],
) -> list[dict[str, Any]]:
    """Evaluate a fixed split with the shared reference-derived metrics."""
    if not predictors:
        raise ValueError("at least one prediction method is required")
    inputs, references = data["y"], data["x"]
    _validate_image_batch(inputs, "evaluation inputs")
    _validate_image_batch(references, "evaluation references")
    if inputs.shape[0] != references.shape[0] or len(data["group_ids"]) != inputs.shape[0]:
        raise ValueError("evaluation tensors and group ids must have identical sample counts")
    rows: list[dict[str, Any]] = []
    for method, predictor in predictors.items():
        predictions = np.asarray(predictor(inputs), dtype=np.float32)
        if predictions.shape != tuple(references.shape[i] for i in (0, 2, 3)):
            raise ValueError(f"{method} predictions have unexpected shape {predictions.shape}")
        if not np.isfinite(predictions).all():
            raise FloatingPointError(f"{method} predictions contain NaN or Inf")
        for index, group_id in enumerate(data["group_ids"]):
            metrics = evaluate_prediction(predictions[index], references[index, 0].numpy())
            rows.append(
                {
                    "group_id": int(group_id),
                    "role": data["role"],
                    "scene_type": data["scene_types"][index],
                    "method": method,
                    "looks": int(looks),
                    **metrics,
                }
            )
    return rows


def write_csv_new(path: str | Path, rows: list[Mapping[str, Any]]) -> Path:
    """Write a non-empty row table once, deriving columns from its first row."""
    if not rows:
        raise ValueError("cannot write an empty result table")
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return destination
