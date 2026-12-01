"""Diagnostic-only spatial-frequency error decomposition for Task A."""
from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np
from scipy import ndimage
import torch


def frequency_error_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    sigma: float = 2.0,
) -> dict[str, float]:
    """Separate low-pass and residual high-pass absolute error on HR arrays."""
    pred = np.asarray(prediction, dtype=np.float32)
    target = np.asarray(reference, dtype=np.float32)
    if pred.ndim != 2 or target.ndim != 2 or min(pred.shape) < 9:
        raise ValueError("frequency metric inputs must be equally sized 2D images of at least 9x9")
    if pred.shape != target.shape:
        raise ValueError("frequency metric prediction and reference shapes must match")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("frequency metric inputs must be finite")
    if sigma != 2.0:
        raise ValueError("diagnostic decomposition freezes Gaussian sigma at 2.0 HR pixels")
    error = pred - target
    low_error = ndimage.gaussian_filter(error, sigma=sigma, mode="reflect")
    high_error = error - low_error
    reference_high = target - ndimage.gaussian_filter(target, sigma=sigma, mode="reflect")
    return {
        "low_frequency_mae": float(np.mean(np.abs(low_error), dtype=np.float64)),
        "high_frequency_mae": float(np.mean(np.abs(high_error), dtype=np.float64)),
        "reference_high_frequency_mean_abs": float(np.mean(np.abs(reference_high), dtype=np.float64)),
    }


def diagnostic_frequency_rows(
    data: Mapping[str, Any],
    predictors: Mapping[str, Callable[[torch.Tensor], np.ndarray]],
) -> list[dict[str, Any]]:
    """Produce per-group frequency diagnostics; refuse non-diagnostic roles."""
    if data.get("role") != "diagnostic":
        raise ValueError("frequency decomposition is restricted to the Task A diagnostic role")
    if not predictors:
        raise ValueError("at least one prediction method is required")
    inputs, references = data["y"], data["x"]
    if inputs.ndim != 4 or references.ndim != 4 or inputs.shape[0] != references.shape[0]:
        raise ValueError("diagnostic input and reference batches must be aligned NCHW tensors")
    if len(data["group_ids"]) != references.shape[0] or len(data["scene_types"]) != references.shape[0]:
        raise ValueError("diagnostic group metadata must align with tensor batch size")
    rows: list[dict[str, Any]] = []
    for method, predictor in predictors.items():
        predictions = np.asarray(predictor(inputs), dtype=np.float32)
        expected = (references.shape[0], references.shape[2], references.shape[3])
        if predictions.shape != expected:
            raise ValueError(f"{method} frequency predictions have unexpected shape {predictions.shape}")
        if not np.isfinite(predictions).all():
            raise FloatingPointError(f"{method} frequency predictions contain NaN or Inf")
        for index, group_id in enumerate(data["group_ids"]):
            rows.append(
                {
                    "group_id": int(group_id),
                    "role": "diagnostic",
                    "scene_type": data["scene_types"][index],
                    "method": method,
                    **frequency_error_metrics(predictions[index], references[index, 0].numpy()),
                }
            )
    return rows
