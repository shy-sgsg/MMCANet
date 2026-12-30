"""Phase L L4 单因素退化条件训练模式 screen 编排。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.phase_l_evaluation import evaluate_frozen_model
from scripts.phase_l_models import build_phase_l_conditioned_model, build_phase_l_model
from scripts.phase_l_runner import (
    _dataset_role_manifest,
    _stage_training,
    array_sha256,
    build_phase_l_role_arrays,
)
from scripts.phase_l_supervision import combine_reference_targets, estimate_reference_change_mask, reliability_reference_weights
from scripts.phase_l_training import freeze_phase_l_checkpoint


L4_FACTOR_LEVELS: dict[str, tuple[float, ...]] = {
    "looks": (1, 2, 4, 8),
    "psf_sigma": (0.5, 0.8, 1.0, 1.2),
    "intensity_scale": (0.6, 0.8, 1.0, 1.2, 1.4),
    "input_noise_spatial_sigma": (0.0, 0.5, 1.0, 1.5),
    "input_reference_noise_correlation": (0.0, 0.1, 0.3, 0.6),
    "reference_noise_correlation": (0.0, 0.1, 0.3, 0.6),
    "shift_px": (0.0, 0.25, 0.5, 1.0),
    "local_change_fraction": (0.0, 0.05, 0.1, 0.2),
}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _condition_levels(group_count: int, factor: str, seed: int) -> list[float]:
    levels = np.asarray(L4_FACTOR_LEVELS[factor], dtype=np.float64)
    repeated = np.resize(levels, group_count)
    rng = np.random.default_rng(seed)
    rng.shuffle(repeated)
    if factor == "looks":
        return [int(value) for value in repeated]
    return [float(value) for value in repeated]


def _per_group_conditions(group_count: int, factor: str, seed: int) -> dict[str, list[float]]:
    values = _condition_levels(group_count, factor, seed)
    if factor == "input_reference_noise_correlation":
        return {factor: values, "reference_noise_correlation": [value**2 for value in values]}
    return {factor: values}


def _condition_fingerprint(train: dict[str, Any], development: dict[str, Any], method_id: str) -> dict[str, Any]:
    return {
        "protocol": "Phase L L4 one-factor v1 draft",
        "method_id": method_id,
        "train_group_ids_sha256": array_sha256(train["group_ids"]),
        "development_group_ids_sha256": array_sha256(development["group_ids"]),
        "train_input_sha256": train["array_sha256"]["input_lr"],
        "development_input_sha256": development["array_sha256"]["input_lr"],
        "train_condition_vectors_sha256": train["array_sha256"]["condition_vectors"],
        "development_condition_vectors_sha256": development["array_sha256"]["condition_vectors"],
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "test_set_accessed": False,
        "test_set_used": False,
    }


def run_phase_l_l4_training_modes(
    *,
    output_dir: str | Path,
    architecture: str,
    factor: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    train_group_ids: Any | None = None,
    development_group_ids: Any | None = None,
    looks_for_gamma: int = 4,
) -> dict[str, Any]:
    """对一个预先指定因素比较 fixed/random/conditioned/RRNS 四种训练模式。"""
    if factor not in L4_FACTOR_LEVELS:
        raise ValueError(f"factor 必须属于 {tuple(L4_FACTOR_LEVELS)}")
    if updates < 1 or batch_size < 1:
        raise ValueError("updates 与 batch_size 必须为正整数")
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    train_ids = tuple(train_group_ids) if train_group_ids is not None else None
    development_ids = tuple(development_group_ids) if development_group_ids is not None else None
    train_count = len(train_ids) if train_ids is not None else 1024
    development_count = len(development_ids) if development_ids is not None else 256

    fixed_conditions = {
        "looks": looks_for_gamma,
        "psf_sigma": 0.8,
        "intensity_scale": 1.0,
        "input_noise_spatial_sigma": 0.0,
        "input_reference_noise_correlation": 0.0,
        "reference_noise_correlation": 0.0,
        "shift_px": 0.0,
        "local_change_fraction": 0.0,
    }
    randomized_conditions = _per_group_conditions(train_count, factor, seed)
    development_conditions = _per_group_conditions(development_count, factor, seed + 10_000)
    fixed_train = build_phase_l_role_arrays(
        "train", reference_count=8, group_ids=train_ids, conditions=fixed_conditions
    )
    randomized_train = build_phase_l_role_arrays(
        "train", reference_count=8, group_ids=train_ids, conditions=randomized_conditions
    )
    development = build_phase_l_role_arrays(
        "development", reference_count=1, group_ids=development_ids, conditions=development_conditions
    )
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    (root / "evaluations").mkdir()
    _write_json(
        root / "matrix_config.json",
        {
            "protocol": "Phase L L4 one-factor v1 draft",
            "status": "development_screen_not_frozen",
            "architecture": architecture,
            "factor": factor,
            "factor_levels": list(L4_FACTOR_LEVELS[factor]),
            "seed": seed,
            "updates": updates,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "features": features,
            "blocks": blocks,
            "device": device,
            "training_modes": ["fixed", "random", "conditioned", "rrns"],
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    _write_json(
        root / "dataset_manifest.json",
        {
            "roles": {
                "fixed_train": _dataset_role_manifest(fixed_train),
                "randomized_train": _dataset_role_manifest(randomized_train),
                "development": _dataset_role_manifest(development),
            },
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    reliability_weights = reliability_reference_weights(torch.from_numpy(randomized_train["noisy_reference_hr"]))
    rrns_target = combine_reference_targets(
        torch.from_numpy(randomized_train["noisy_reference_hr"]),
        method="reliability",
        weights=reliability_weights,
    ).numpy()
    rrns_mask = ~estimate_reference_change_mask(
        torch.from_numpy(randomized_train["noisy_reference_hr"])
    ).numpy()
    modes = (
        ("fixed", fixed_train, False, None, None, None, "fixed_degradation_single_noisy_reference"),
        ("random", randomized_train, False, None, None, None, "random_degradation_single_noisy_reference"),
        (
            "conditioned",
            randomized_train,
            True,
            randomized_train["condition_vectors"],
            development["condition_vectors"],
            None,
            "random_degradation_conditioned_output_affine_single_noisy_reference",
        ),
        (
            "rrns",
            randomized_train,
            False,
            None,
            None,
            rrns_mask,
            "random_degradation_reliability_weighted_masked_references",
        ),
    )
    completed: list[str] = []
    results: list[dict[str, Any]] = []
    try:
        for mode, train_bank, conditioned, train_conditions, dev_conditions, mask, target_role in modes:
            run_id = f"{mode}_s{seed}"
            torch.manual_seed(seed)
            model = (
                build_phase_l_conditioned_model(architecture, features=features, blocks=blocks)
                if conditioned
                else build_phase_l_model(architecture, features=features, blocks=blocks)
            )
            target_bank = rrns_target if mode == "rrns" else train_bank["noisy_reference_hr"]
            fingerprint = {
                **_condition_fingerprint(train_bank, development, mode),
                "fixed_train_input_sha256": fixed_train["array_sha256"]["input_lr"],
                "randomized_train_input_sha256": randomized_train["array_sha256"]["input_lr"],
                "factor": factor,
                "factor_levels": list(L4_FACTOR_LEVELS[factor]),
                "training_pixel_mask_sha256": array_sha256(mask) if mask is not None else None,
            }
            _stage_training(
                stage_dir=root / "runs" / run_id,
                model=model,
                train_inputs=train_bank["input_lr"],
                reference_bank=target_bank,
                selection_inputs=development["input_lr"],
                selection_targets=development["clean_hr"],
                seed=seed,
                updates=updates,
                batch_size=batch_size,
                learning_rate=learning_rate,
                scale_factor=2,
                target_strategy="fixed_reference_mean" if mode == "rrns" else "single_reference",
                reference_count=1,
                training_target_role=target_role,
                selection_target_role="clean_development_hr_one_factor",
                fingerprint=fingerprint,
                device=device,
                use_amp=use_amp,
                training_pixel_mask=mask,
                train_condition_vectors=train_conditions,
                selection_condition_vectors=dev_conditions,
            )
            freeze = freeze_phase_l_checkpoint(root / "runs" / run_id)
            evaluation_model = model
            evaluation = evaluate_frozen_model(
                run_dir=root / "runs" / run_id,
                model=evaluation_model,
                data=development,
                output_dir=root / "evaluations" / run_id,
                method_id=f"L4-{mode.upper()}",
                seed=seed,
                cohort="development_one_factor",
                batch_size=batch_size,
                device=device,
                looks=None,
            )
            completed.append(run_id)
            results.append({"run_id": run_id, "target_role": target_role, "checkpoint_freeze": freeze,
                            "development_evaluation": evaluation})
            _write_json(root / "matrix_status.json", {"status": "running", "completed_modes": completed})
    except Exception as exc:
        _write_json(
            root / "matrix_status.json",
            {"status": "failed", "completed_modes": completed, "exception_type": type(exc).__name__,
             "exception": str(exc), "test_set_accessed": False, "test_set_used": False},
        )
        raise
    _write_json(root / "matrix_results.json", results)
    status = {"status": "complete", "completed_modes": completed, "test_set_accessed": False, "test_set_used": False}
    _write_json(root / "matrix_status.json", status)
    return status
