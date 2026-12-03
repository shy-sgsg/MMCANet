"""Fixed-noise, per-group evaluation for the Phase I synthetic task."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import torch_forward_operator
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import evaluate_recovery


_CONDITION_MODES = {"correct", "fixed_l4", "wrong"}
_WRONG_CONDITION = {1: 8, 2: 4, 3: 8, 4: 2, 6: 1, 8: 1}
_ROW_METADATA = {
    "model_id", "seed", "group_id", "scene_type", "generator_mode", "look",
    "condition_mode", "condition_looks",
}


def _condition_look(mode: str, true_look: int) -> int:
    if mode == "correct":
        return true_look
    if mode == "fixed_l4":
        return 4
    if mode == "wrong":
        try:
            return _WRONG_CONDITION[true_look]
        except KeyError as error:
            raise ValueError(f"wrong-condition mapping is not defined for L={true_look}") from error
    raise ValueError(f"unsupported condition mode: {mode}")


def evaluate_fixed_noise(
    model: nn.Module,
    reference_bank: Any,
    speckle_by_look: Mapping[int, Any],
    group_ids: Sequence[int],
    *,
    model_id: str,
    seed: int,
    metadata_by_group: Mapping[int, Mapping[str, Any]] | None = None,
    condition_modes: Sequence[str] | None = None,
    device: str | torch.device = "cuda",
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate identical fixed observations and return one row per group/look/condition."""
    references = np.asarray(reference_bank, dtype=np.float32)
    ids = [int(value) for value in group_ids]
    if references.ndim != 4 or references.shape[1] != 1 or references.shape[0] < 1:
        raise ValueError("reference_bank must have shape [N,1,H,W]")
    if len(ids) != references.shape[0] or len(set(ids)) != len(ids):
        raise ValueError("one group ID per reference is required; IDs must be unique")
    if references.shape[-2] < 18 or references.shape[-1] < 18 or references.shape[-2] % 2 or references.shape[-1] % 2:
        raise ValueError("reference images must be even-sized and at least 18x18")
    if not np.isfinite(references).all() or float(references.min()) < 0.0 or float(references.max()) > 1.0:
        raise ValueError("reference images must be finite and lie in [0,1]")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not speckle_by_look:
        raise ValueError("at least one fixed speckle bank is required")
    looks: list[int] = []
    noises: dict[int, np.ndarray] = {}
    expected_shape = (len(ids), 1, references.shape[-2] // 2, references.shape[-1] // 2)
    for raw_look, bank in speckle_by_look.items():
        if isinstance(raw_look, bool) or not isinstance(raw_look, int) or raw_look < 1:
            raise ValueError("look keys must be positive integers")
        noise = np.asarray(bank, dtype=np.float32)
        if noise.shape != expected_shape or not np.isfinite(noise).all() or float(noise.min()) < 0.0:
            raise ValueError(f"speckle shape/values must be finite nonnegative {expected_shape}")
        looks.append(raw_look)
        noises[raw_look] = noise
    looks.sort()

    is_conditioned = bool(getattr(model, "conditioned", False))
    if is_conditioned:
        modes = tuple(condition_modes or ("correct",))
        if not modes or len(set(modes)) != len(modes) or any(mode not in _CONDITION_MODES for mode in modes):
            raise ValueError(f"condition_modes must be unique values from {sorted(_CONDITION_MODES)}")
        for mode in modes:
            for look in looks:
                _condition_look(mode, look)
    else:
        modes = tuple(condition_modes or ("not_applicable",))
        if modes != ("not_applicable",):
            raise ValueError("condition ablations require a model with an active conditioning input")

    device_obj = torch.device(device)
    model.to(device_obj)
    was_training = model.training
    model.eval()
    metadata = metadata_by_group or {}
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for look in looks:
            for condition_mode in modes:
                condition_look = _condition_look(condition_mode, look) if is_conditioned else None
                for start in range(0, len(ids), batch_size):
                    stop = min(start + batch_size, len(ids))
                    target_np = references[start:stop]
                    target = torch.from_numpy(target_np).to(device_obj)
                    observation = torch_forward_operator(target)
                    noise = torch.from_numpy(noises[look][start:stop]).to(device_obj)
                    observation = observation * noise
                    if is_conditioned:
                        look_tensor = torch.full((stop - start,), float(condition_look), dtype=target.dtype, device=device_obj)
                        prediction = model(observation, look_tensor)
                    else:
                        prediction = model(observation)
                    expected_output = (stop - start, 1, references.shape[-2], references.shape[-1])
                    if tuple(prediction.shape) != expected_output:
                        raise ValueError(f"model output must have shape {expected_output}; got {tuple(prediction.shape)}")
                    if not torch.isfinite(prediction).all():
                        raise ValueError("model output contains NaN or Inf")
                    prediction_np = torch.clamp(prediction.float(), 0.0, 1.0).cpu().numpy()
                    for local_index, group_id in enumerate(ids[start:stop]):
                        group_metadata = metadata.get(group_id, {})
                        metric_values = evaluate_recovery(
                            prediction_np[local_index, 0],
                            target_np[local_index, 0],
                            bright_regions=group_metadata.get("bright_regions", ()),
                        )
                        rows.append({
                            "model_id": model_id,
                            "seed": int(seed),
                            "group_id": group_id,
                            "scene_type": str(group_metadata.get("scene_type", "")),
                            "generator_mode": str(group_metadata.get("generator_mode", "")),
                            "look": look,
                            "condition_mode": condition_mode,
                            "condition_looks": condition_look,
                            **metric_values,
                        })
    model.train(was_training)
    return rows


def aggregate_group_metrics(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Summarize group-level rows without treating repeated looks as new scenes."""
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    group_keys = ("model_id", "seed", "look", "condition_mode", "condition_looks")
    for record in records:
        try:
            key = tuple(record[name] for name in group_keys)
        except KeyError as error:
            raise ValueError(f"evaluation record lacks required grouping field {error.args[0]}") from error
        grouped[key].append(record)
    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped, key=lambda value: tuple("" if item is None else str(item) for item in value)):
        rows = grouped[key]
        result = dict(zip(group_keys, key))
        result["n_groups"] = len({int(row["group_id"]) for row in rows})
        metric_names = sorted({name for row in rows for name in row if name not in _ROW_METADATA})
        for name in metric_names:
            values = [float(row[name]) for row in rows if row.get(name) is not None and math.isfinite(float(row[name]))]
            result[f"mean_{name}"] = float(np.mean(values, dtype=np.float64)) if values else None
            result[f"median_{name}"] = float(np.median(values)) if values else None
        summaries.append(result)
    return summaries
