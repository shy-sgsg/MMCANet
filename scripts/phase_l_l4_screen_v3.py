"""Phase L L4 v3 配对单因素退化筛选。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scripts.phase_l_data import (
    HR_SIZE,
    derive_seed,
    make_phase_l_group,
    phase_l_group_ids,
    phase_l_role,
    sample_gamma_multiplier,
)
from scripts.phase_l_metrics import evaluate_restoration_metrics, make_homogeneous_mask
from scripts.phase_l_models import build_phase_l_conditioned_model, build_phase_l_model
from scripts.phase_l_runner import _stage_training, array_sha256
from scripts.phase_l_supervision import (
    combine_reference_targets,
    estimate_reference_change_mask,
    reliability_reference_weights,
)
from scripts.phase_l_training import freeze_phase_l_checkpoint, load_phase_l_checkpoint


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "protocols/phase_l/phase_l_l4_screen_v3.json"
FACTOR_LEVELS: dict[str, tuple[float, ...]] = {
    "looks": (1, 2, 4, 8),
    "psf_sigma": (0.5, 0.8, 1.0, 1.2),
    "intensity_scale": (0.6, 0.8, 1.0, 1.2, 1.4),
    "input_noise_spatial_sigma": (0.0, 0.5, 1.0, 1.5),
    "input_reference_noise_correlation": (0.0, 0.1, 0.3, 0.6),
    "reference_noise_correlation": (0.0, 0.1, 0.3, 0.6),
    "shift_px": (0.0, 0.25, 0.5, 1.0),
    "local_change_fraction": (0.0, 0.05, 0.1, 0.2),
}
NOMINAL: dict[str, float] = {
    "looks": 4,
    "psf_sigma": 0.8,
    "intensity_scale": 1.0,
    "input_noise_spatial_sigma": 0.0,
    "input_reference_noise_correlation": 0.0,
    "reference_noise_correlation": 0.0,
    "shift_px": 0.0,
    "local_change_fraction": 0.0,
}
CONDITIONABLE_FACTORS = frozenset(
    {"looks", "psf_sigma", "intensity_scale", "input_noise_spatial_sigma"}
)
INPUT_FACTORS = CONDITIONABLE_FACTORS
REFERENCE_FACTORS = frozenset(set(FACTOR_LEVELS) - set(INPUT_FACTORS))
REFERENCE_LOOKS = 4
REFERENCE_COUNT = 8
INPUT_REFERENCE_PAIR_CORRELATION = 0.36


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _ids_for_role(role: str, group_ids: Sequence[int] | None) -> tuple[int, ...]:
    ids = tuple(int(value) for value in (phase_l_group_ids(role) if group_ids is None else group_ids))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("group_ids 必须非空且不重复")
    if any(phase_l_role(group_id) != role for group_id in ids):
        raise ValueError(f"group_ids 必须全部属于 {role}")
    return ids


def _factor_value(value: float, factor: str) -> float | int:
    if factor == "looks":
        if float(value) not in FACTOR_LEVELS[factor]:
            raise ValueError(f"looks 必须属于 {FACTOR_LEVELS[factor]}")
        return int(value)
    if not math.isfinite(float(value)) or float(value) not in FACTOR_LEVELS[factor]:
        raise ValueError(f"{factor} 必须是预登记值之一：{FACTOR_LEVELS[factor]}")
    return float(value)


def _condition_vector(factor: str | None, value: float | int) -> np.ndarray:
    """仅编码假定可由SAR输入侧采集/校准元数据获得的条件。"""
    vector = np.zeros((8,), dtype=np.float32)
    if factor not in CONDITIONABLE_FACTORS:
        return vector
    scalar = float(value)
    if factor == "looks":
        vector[0] = scalar / 8.0
    elif factor == "psf_sigma":
        vector[1] = scalar / 1.2
    elif factor == "intensity_scale":
        vector[2] = (scalar - 0.6) / 0.8
    elif factor == "input_noise_spatial_sigma":
        vector[3] = scalar / 1.5
    return vector


def _conditions(factor: str | None, value: float | int | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "looks": REFERENCE_LOOKS,
        "psf_sigma": 0.8,
        "intensity_scale": 1.0,
        "input_noise_spatial_sigma": 0.0,
        "input_reference_noise_correlation": 0.0,
        "reference_noise_correlation": 0.0,
        "shift_px": 0.0,
        "local_change_fraction": 0.0,
    }
    if factor is None:
        return result
    if factor not in FACTOR_LEVELS or value is None:
        raise ValueError("factor必须已登记且value不能为空")
    selected = _factor_value(float(value), factor)
    if factor == "looks":
        result["looks"] = int(selected)
    elif factor in {"psf_sigma", "input_noise_spatial_sigma", "input_reference_noise_correlation",
                    "reference_noise_correlation", "shift_px", "local_change_fraction"}:
        result[factor] = float(selected)
    elif factor == "intensity_scale":
        # 只在下方乘到含噪SAR input，不改 clean HR 或参考场景。
        result["intensity_scale"] = 1.0
    if factor == "input_reference_noise_correlation":
        result["reference_noise_correlation"] = INPUT_REFERENCE_PAIR_CORRELATION
    if factor == "reference_noise_correlation":
        result["input_reference_noise_correlation"] = 0.0
    return result


def _reference_noise_for_fixed_looks(
    reference_hr_clean: np.ndarray,
    *,
    group_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    noisy: list[np.ndarray] = []
    multipliers: list[np.ndarray] = []
    for reference_index in range(len(reference_hr_clean)):
        multiplier = sample_gamma_multiplier(
            tuple(int(size) for size in reference_hr_clean[reference_index].shape),
            looks=REFERENCE_LOOKS,
            seed=derive_seed(f"phase-l:l4-v3:reference-noise:{group_id}:{reference_index}"),
        )
        multipliers.append(multiplier)
        noisy.append(reference_hr_clean[reference_index] * multiplier)
    return np.stack(noisy).astype(np.float32), np.stack(multipliers).astype(np.float32)


def _observed_noise_correlations(
    input_multiplier_lr: np.ndarray,
    reference_multipliers_hr: np.ndarray,
) -> tuple[float, float]:
    ref_lr = reference_multipliers_hr.reshape(
        len(reference_multipliers_hr), input_multiplier_lr.shape[0], 2,
        input_multiplier_lr.shape[1], 2,
    ).mean(axis=(2, 4))
    input_values = input_multiplier_lr.astype(np.float64).ravel()
    input_ref_values = ref_lr.astype(np.float64).reshape(len(ref_lr), -1)
    input_ref_corr = []
    for values in input_ref_values:
        if input_values.std() > 1e-12 and values.std() > 1e-12:
            input_ref_corr.append(float(np.corrcoef(input_values, values)[0, 1]))
    ref_corr = []
    flattened = reference_multipliers_hr.astype(np.float64).reshape(len(reference_multipliers_hr), -1)
    for first in range(len(flattened)):
        for second in range(first + 1, len(flattened)):
            a, b = flattened[first], flattened[second]
            if a.std() > 1e-12 and b.std() > 1e-12:
                ref_corr.append(float(np.corrcoef(a, b)[0, 1]))
    return (
        float(np.mean(input_ref_corr, dtype=np.float64)) if input_ref_corr else 0.0,
        float(np.mean(ref_corr, dtype=np.float64)) if ref_corr else 0.0,
    )


def build_l4_bank(
    role: str,
    *,
    factor: str | None = None,
    factor_values: Sequence[float] | None = None,
    group_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """生成L4单因素数据；factor=None表示全名义条件。"""
    ids = _ids_for_role(role, group_ids)
    if factor is not None and factor not in FACTOR_LEVELS:
        raise ValueError(f"未知L4 factor：{factor}")
    if factor_values is None:
        values = [NOMINAL[factor] for _ in ids] if factor is not None else [None] * len(ids)
    else:
        if factor is None or len(factor_values) != len(ids):
            raise ValueError("提供factor_values时必须有factor且长度与group_ids一致")
        values = [_factor_value(float(value), factor) for value in factor_values]
    if factor is None and factor_values is not None:
        raise ValueError("名义队列不能带factor_values")

    n = len(ids)
    input_lr = np.empty((n, 1, 64, 64), dtype=np.float32)
    clean_hr = np.empty((n, 1, HR_SIZE, HR_SIZE), dtype=np.float32)
    reference_hr_clean = np.empty((n, REFERENCE_COUNT, 1, HR_SIZE, HR_SIZE), dtype=np.float32)
    noisy_reference_hr = np.empty_like(reference_hr_clean)
    condition_vectors = np.zeros((n, 8), dtype=np.float32)
    scene_types: list[str] = []
    group_conditions: list[dict[str, Any]] = []
    observed_input_reference: list[float] = []
    observed_reference_pair: list[float] = []
    observed_spatial: list[float] = []
    for position, (group_id, value) in enumerate(zip(ids, values)):
        per_group = _conditions(factor, value)
        sample = make_phase_l_group(
            group_id,
            reference_count=REFERENCE_COUNT,
            **per_group,
        )
        input_values = sample["input_lr"].copy()
        if factor == "intensity_scale":
            input_values *= np.float32(float(value))
        if factor == "looks":
            noisy_refs, reference_multipliers = _reference_noise_for_fixed_looks(
                sample["reference_hr_clean"], group_id=group_id
            )
        else:
            noisy_refs = sample["noisy_reference_hr"]
            reference_multipliers = np.divide(
                noisy_refs,
                sample["reference_hr_clean"],
                out=np.ones_like(noisy_refs),
                where=sample["reference_hr_clean"] > 1e-8,
            )
        observed_rho, observed_pair = _observed_noise_correlations(
            sample["input_noise_multiplier_lr"], reference_multipliers
        )
        input_lr[position, 0] = input_values
        clean_hr[position, 0] = sample["clean_hr"]
        reference_hr_clean[position, :, 0] = sample["reference_hr_clean"]
        noisy_reference_hr[position, :, 0] = noisy_refs
        if factor is not None:
            condition_vectors[position] = _condition_vector(factor, value)
        scene_types.append(str(sample["scene_type"]))
        metadata = dict(per_group)
        metadata.update({
            "group_id": int(group_id),
            "factor": factor,
            "factor_value": None if value is None else float(value),
            "input_looks": int(per_group["looks"]),
            "reference_looks": REFERENCE_LOOKS,
            "input_reference_noise_correlation_observed": observed_rho,
            "reference_noise_correlation_observed": observed_pair,
            "input_noise_spatial_lag1_observed": float(sample["input_noise_spatial_lag1_observed"]),
        })
        group_conditions.append(metadata)
        observed_input_reference.append(observed_rho)
        observed_reference_pair.append(observed_pair)
        observed_spatial.append(float(sample["input_noise_spatial_lag1_observed"]))

    arrays = {
        "input_lr": input_lr,
        "clean_hr": clean_hr,
        "reference_hr_clean": reference_hr_clean,
        "noisy_reference_hr": noisy_reference_hr,
        "condition_vectors": condition_vectors,
        "group_ids": np.asarray(ids, dtype=np.int64),
    }
    hashes = {name: array_sha256(array) for name, array in arrays.items()}
    return {
        "role": role,
        "factor": factor,
        "factor_values": [None if value is None else float(value) for value in values],
        "conditions_per_group": group_conditions,
        "scene_types": np.asarray(scene_types, dtype="U40"),
        "input_reference_noise_correlation_observed": np.asarray(observed_input_reference, dtype=np.float32),
        "reference_noise_correlation_observed": np.asarray(observed_reference_pair, dtype=np.float32),
        "input_noise_spatial_lag1_observed": np.asarray(observed_spatial, dtype=np.float32),
        "array_sha256": hashes,
        **arrays,
    }


def balanced_factor_values(
    role: str,
    factor: str,
    *,
    seed: int,
    group_ids: Sequence[int] | None = None,
) -> list[float | int]:
    ids = _ids_for_role(role, group_ids)
    if factor not in FACTOR_LEVELS:
        raise ValueError(f"未知L4 factor：{factor}")
    levels = np.asarray(FACTOR_LEVELS[factor], dtype=np.float64)
    values = np.resize(levels, len(ids))
    generator = np.random.default_rng(derive_seed(f"phase-l:l4-v3:assignment:{role}:{factor}:{seed}"))
    generator.shuffle(values)
    return [int(value) if factor == "looks" else float(value) for value in values]


def _dataset_manifest(bank: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "role": bank["role"],
        "factor": bank["factor"],
        "group_ids": bank["group_ids"].tolist(),
        "group_ids_sha256": bank["array_sha256"]["group_ids"],
        "factor_values": bank["factor_values"],
        "condition_vectors_sha256": bank["array_sha256"]["condition_vectors"],
        "array_sha256": dict(bank["array_sha256"]),
        "observed_input_reference_correlation": {
            "mean": float(np.mean(bank["input_reference_noise_correlation_observed"], dtype=np.float64)),
            "min": float(np.min(bank["input_reference_noise_correlation_observed"])),
            "max": float(np.max(bank["input_reference_noise_correlation_observed"])),
        },
        "observed_reference_pair_correlation": {
            "mean": float(np.mean(bank["reference_noise_correlation_observed"], dtype=np.float64)),
            "min": float(np.min(bank["reference_noise_correlation_observed"])),
            "max": float(np.max(bank["reference_noise_correlation_observed"])),
        },
        "test_set_accessed": False,
        "test_set_used": False,
    }


def _rrns_target_and_mask(reference_bank: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    references = torch.from_numpy(reference_bank)
    weights = reliability_reference_weights(references)
    target = combine_reference_targets(references, method="reliability", weights=weights)
    mask = ~estimate_reference_change_mask(references)
    return target.numpy().astype(np.float32), mask.numpy().astype(bool)


def _reference_target_diagnostics(bank: Mapping[str, Any]) -> list[dict[str, Any]]:
    references = bank["noisy_reference_hr"]
    clean = bank["clean_hr"]
    equal_target = references.mean(axis=1, dtype=np.float64).astype(np.float32)
    rrns_target, rrns_mask = _rrns_target_and_mask(references)
    between_reference_variance = references.var(axis=1, dtype=np.float64).mean(axis=(1, 2, 3))
    rows: list[dict[str, Any]] = []
    for position, group_id in enumerate(bank["group_ids"]):
        equal_error = equal_target[position] - clean[position]
        rrns_error = rrns_target[position] - clean[position]
        rows.append({
            "factor": bank["factor"],
            "factor_level": float(bank["factor_values"][position]),
            "group_id": int(group_id),
            "equal_mean_bias": float(np.mean(equal_error, dtype=np.float64)),
            "equal_mean_mae": float(np.mean(np.abs(equal_error), dtype=np.float64)),
            "equal_mean_rmse": float(np.sqrt(np.mean(equal_error.astype(np.float64) ** 2))),
            "between_reference_variance": float(between_reference_variance[position]),
            "rrns_target_bias": float(np.mean(rrns_error, dtype=np.float64)),
            "rrns_target_mae": float(np.mean(np.abs(rrns_error), dtype=np.float64)),
            "rrns_target_rmse": float(np.sqrt(np.mean(rrns_error.astype(np.float64) ** 2))),
            "rrns_masked_fraction": float(1.0 - np.mean(rrns_mask[position], dtype=np.float64)),
            "test_set_accessed": False,
            "test_set_used": False,
        })
    return rows


def _metric_rows(
    model: torch.nn.Module,
    bank: Mapping[str, Any],
    *,
    mode: str,
    factor: str,
    level: float | str,
    batch_size: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    model = model.to(device).eval()
    rows: list[dict[str, Any]] = []
    conditioned = getattr(model, "condition_dim", None) is not None
    with torch.inference_mode():
        for start in range(0, len(bank["group_ids"]), batch_size):
            stop = min(start + batch_size, len(bank["group_ids"]))
            inputs = torch.from_numpy(bank["input_lr"][start:stop]).to(device)
            conditions = (
                torch.from_numpy(bank["condition_vectors"][start:stop]).to(device)
                if conditioned else None
            )
            output = model(inputs, conditions) if conditions is not None else model(inputs)
            prediction = getattr(output, "prediction", output)
            if prediction.ndim != 4 or prediction.shape[1] != 1 or not torch.isfinite(prediction).all().item():
                raise FloatingPointError("L4预测shape错误或含NaN/Inf")
            predictions = prediction.float().cpu().numpy()[:, 0]
            targets = bank["clean_hr"][start:stop, 0]
            for offset, group_id in enumerate(bank["group_ids"][start:stop]):
                reference = targets[offset]
                metrics = evaluate_restoration_metrics(
                    predictions[offset], reference, homogeneous_mask=make_homogeneous_mask(reference)
                )
                rows.append({
                    "mode": mode,
                    "factor": factor,
                        "factor_level": level if isinstance(level, str) else float(level),
                    "group_id": int(group_id),
                    **metrics,
                })
    return rows


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("L4开发screen不得写空指标")
    fieldnames = list(rows[0])
    if any(set(row) != set(fieldnames) for row in rows):
        raise ValueError("L4逐组指标字段不一致")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _train_arm(
    *,
    run_dir: Path,
    mode: str,
    factor: str | None,
    train_bank: Mapping[str, Any],
    selection_bank: Mapping[str, Any],
    protocol_sha256: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    features: int,
    blocks: int,
    device: str,
    use_amp: bool,
) -> dict[str, Any]:
    conditioned = mode == "conditioned"
    model = (
        build_phase_l_conditioned_model("EDSR-Joint", features=features, blocks=blocks)
        if conditioned else build_phase_l_model("EDSR-Joint", features=features, blocks=blocks)
    )
    target_bank: np.ndarray
    target_strategy: str
    target_count: int
    mask = None
    target_role: str
    if mode == "rrns":
        target_bank, mask = _rrns_target_and_mask(train_bank["noisy_reference_hr"])
        target_strategy, target_count = "fixed_reference_mean", 1
        target_role = "rrns_weighted_8_noisy_hr_references_with_change_mask"
    else:
        target_bank = train_bank["noisy_reference_hr"]
        target_strategy, target_count = "fixed_reference_mean", REFERENCE_COUNT
        target_role = "equal_fixed_mean_of_8_noisy_hr_references"
    condition_train = train_bank["condition_vectors"] if conditioned else None
    condition_selection = selection_bank["condition_vectors"] if conditioned else None
    fingerprint = {
        "protocol": "phase-l-l4-single-factor-and-combination-v3",
        "protocol_sha256": protocol_sha256,
        "l4_screen_module_sha256": _sha256_file(Path(__file__).resolve()),
        "mode": mode,
        "factor": factor,
        "train_role": train_bank["role"],
        "selection_role": selection_bank["role"],
        "train_group_ids_sha256": train_bank["array_sha256"]["group_ids"],
        "selection_group_ids_sha256": selection_bank["array_sha256"]["group_ids"],
        "train_input_sha256": train_bank["array_sha256"]["input_lr"],
        "selection_input_sha256": selection_bank["array_sha256"]["input_lr"],
        "selection_clean_hr_sha256": selection_bank["array_sha256"]["clean_hr"],
        "train_noisy_reference_hr_sha256": train_bank["array_sha256"]["noisy_reference_hr"],
        "training_target_sha256": array_sha256(target_bank),
        "factor_values": train_bank["factor_values"],
        "conditioned_information_policy": "input_metadata_only" if conditioned else None,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    training = _stage_training(
        stage_dir=run_dir,
        model=model,
        train_inputs=train_bank["input_lr"],
        reference_bank=target_bank,
        selection_inputs=selection_bank["input_lr"],
        selection_targets=selection_bank["clean_hr"],
        seed=seed,
        updates=updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        scale_factor=2,
        target_strategy=target_strategy,
        reference_count=target_count,
        training_target_role=target_role,
        selection_target_role="clean_development_l4_nominal_hr",
        fingerprint=fingerprint,
        device=device,
        use_amp=use_amp,
        training_pixel_mask=mask,
        train_condition_vectors=condition_train,
        selection_condition_vectors=condition_selection,
    )
    freeze = freeze_phase_l_checkpoint(run_dir)
    load_phase_l_checkpoint(
        run_dir / freeze["checkpoint"],
        model,
        strict=True,
        expected_config_sha256=freeze.get("config_sha256"),
    )
    return {"training": training, "checkpoint_freeze": freeze, "model": model}


def run_phase_l_l4_screen_v3(
    *,
    output_dir: str | Path,
    seed: int = 20261220,
    updates: int = 10_000,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    train_group_ids: Sequence[int] | None = None,
    development_group_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """运行L4 v3的一个固定anchor及八因素×三模式单因素development screen。"""
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    if updates < 1 or batch_size < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("updates、batch_size与learning_rate必须为正值")
    if features < 4 or blocks < 1:
        raise ValueError("features必须至少为4且blocks必须为正整数")
    train_ids = _ids_for_role("train", train_group_ids)
    development_ids = _ids_for_role("development_l4", development_group_ids)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA，但CUDA当前不可用")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_L4_V3_SCREEN":
        raise ValueError("L4 v3协议未冻结")
    protocol_sha256 = _sha256_file(PROTOCOL_PATH)
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    (root / "development_factor_screen").mkdir()
    _write_json(root / "command.json", {
        "entrypoint": "python -m scripts.phase_l_l4_screen_v3",
        "protocol_sha256": protocol_sha256,
        "seed": seed,
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "test_set_accessed": False,
        "test_set_used": False,
    })
    _write_json(root / "matrix_config.json", {
        "protocol": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "status_scope": "single_seed_development_screen_only",
        "architecture": "EDSR-Joint",
        "seed": seed,
        "updates_per_arm": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "reference_count": REFERENCE_COUNT,
        "factor_names": list(FACTOR_LEVELS),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    fixed_train = build_l4_bank("train", group_ids=train_ids)
    development_nominal = build_l4_bank("development_l4", group_ids=development_ids)
    _write_json(root / "dataset_manifest.json", {
        "training_fixed_anchor": _dataset_manifest(fixed_train),
        "selection_development_l4_nominal": _dataset_manifest(development_nominal),
        "l4_screen_module_sha256": _sha256_file(Path(__file__).resolve()),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    results: list[dict[str, Any]] = []
    status_path = root / "matrix_status.json"
    started = time.time()
    status: dict[str, Any] = {"status": "running", "completed_arms": [], "test_set_accessed": False,
                              "test_set_used": False, "evaluation_l4_accessed": False,
                              "l6_evaluation_accessed": False, "stress_accessed": False}
    _write_json(status_path, status)
    device_obj = torch.device(device)
    all_modes: dict[str, Any] = {}
    target_diagnostic_rows: list[dict[str, Any]] = []
    try:
        torch.manual_seed(seed)
        anchor = _train_arm(
            run_dir=root / "runs" / f"fixed_anchor_s{seed}", mode="fixed_anchor", factor=None,
            train_bank=fixed_train, selection_bank=development_nominal, protocol_sha256=protocol_sha256,
            seed=seed, updates=updates, batch_size=batch_size, learning_rate=learning_rate,
            features=features, blocks=blocks, device=device, use_amp=use_amp,
        )
        all_modes["fixed_anchor"] = anchor
        results.append({"run_id": f"fixed_anchor_s{seed}", "mode": "fixed_anchor", "factor": None,
                        "training": anchor["training"], "checkpoint_freeze": anchor["checkpoint_freeze"]})
        status["completed_arms"].append("fixed_anchor")
        _write_json(status_path, status)
        del anchor

        for factor in FACTOR_LEVELS:
            values = balanced_factor_values("train", factor, seed=seed, group_ids=train_ids)
            randomized_train = build_l4_bank("train", factor=factor, factor_values=values, group_ids=train_ids)
            if factor in REFERENCE_FACTORS:
                target_diagnostic_rows.extend(_reference_target_diagnostics(randomized_train))
            for mode in ("random", "conditioned", "rrns"):
                run_id = f"{mode}_{factor}_s{seed}"
                torch.manual_seed(seed)
                selection_for_mode = development_nominal
                if mode == "conditioned":
                    selection_for_mode = dict(development_nominal)
                    nominal_vector = _condition_vector(factor, NOMINAL[factor])
                    selection_for_mode["condition_vectors"] = np.repeat(
                        nominal_vector[None, :], len(development_ids), axis=0
                    )
                    selection_for_mode["array_sha256"] = dict(development_nominal["array_sha256"])
                    selection_for_mode["array_sha256"]["condition_vectors"] = array_sha256(
                        selection_for_mode["condition_vectors"]
                    )
                trained = _train_arm(
                    run_dir=root / "runs" / run_id, mode=mode, factor=factor,
                    train_bank=randomized_train, selection_bank=selection_for_mode,
                    protocol_sha256=protocol_sha256, seed=seed, updates=updates,
                    batch_size=batch_size, learning_rate=learning_rate, features=features,
                    blocks=blocks, device=device, use_amp=use_amp,
                )
                all_modes[run_id] = trained
                results.append({"run_id": run_id, "mode": mode, "factor": factor,
                                "training": trained["training"],
                                "checkpoint_freeze": trained["checkpoint_freeze"]})
                status["completed_arms"].append(run_id)
                _write_json(status_path, status)
            del randomized_train

        # 所有checkpoint冻结后才生成/读取单因素development panel；独立evaluation仍封存。
        rows: list[dict[str, Any]] = []
        for factor, levels in FACTOR_LEVELS.items():
            panel_levels: Sequence[float | str] = levels if factor in INPUT_FACTORS else ("training_range",)
            for level in panel_levels:
                if factor in INPUT_FACTORS:
                    panel = build_l4_bank(
                        "development_l4", factor=factor, factor_values=[float(level)] * len(development_ids),
                        group_ids=development_ids,
                    )
                else:
                    panel = development_nominal
                mode_keys = ["fixed_anchor"] + [f"{mode}_{factor}_s{seed}" for mode in ("random", "conditioned", "rrns")]
                for mode_key in mode_keys:
                    record = all_modes[mode_key]
                    mode_label = "fixed" if mode_key == "fixed_anchor" else mode_key.split("_")[0]
                    rows.extend(_metric_rows(record["model"], panel, mode=mode_label, factor=factor,
                                             level=level if isinstance(level, str) else float(level),
                                             batch_size=batch_size, device=device_obj))
                level_slug = str(level).replace(".", "p")
                _write_json(root / "development_factor_screen" / f"{factor}_{level_slug}.json", {
                    "factor": factor,
                    "level": level if isinstance(level, str) else float(level),
                    "group_ids_sha256": panel["array_sha256"]["group_ids"],
                    "array_sha256": panel["array_sha256"],
                    "conditions_per_group": panel["conditions_per_group"],
                    "test_set_accessed": False,
                    "evaluation_l4_accessed": False,
                    "l6_evaluation_accessed": False,
                    "stress_accessed": False,
                })
                if factor in INPUT_FACTORS:
                    del panel
        _write_metrics_csv(root / "development_factor_screen" / "per_group_metrics.csv", rows)
        metrics_path = root / "development_factor_screen" / "per_group_metrics.csv"
        target_diagnostics_path = root / "development_factor_screen" / "reference_target_diagnostics.csv"
        _write_metrics_csv(target_diagnostics_path, target_diagnostic_rows)
        _write_json(root / "matrix_results.json", {
            "protocol_sha256": protocol_sha256,
            "status": "development_screen_complete_combination_unselected",
            "arms": [
                {"run_id": item["run_id"], "mode": item["mode"], "factor": item["factor"],
                 "best_step": item["training"].get("best_step"),
                 "best_selection_psnr_db": item["training"].get("best_selection_psnr_db"),
                 "checkpoint_freeze": item["checkpoint_freeze"]}
                for item in results
            ],
            "development_per_group_metrics": str(metrics_path.relative_to(root)),
            "development_per_group_metrics_sha256": _sha256_file(metrics_path),
            "reference_target_diagnostics": str(target_diagnostics_path.relative_to(root)),
            "reference_target_diagnostics_sha256": _sha256_file(target_diagnostics_path),
            "wall_time_s": time.time() - started,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        })
        status.update({"status": "development_screen_complete_combination_unselected",
                       "completed_arms": status["completed_arms"],
                       "development_factor_metrics_sha256": _sha256_file(metrics_path),
                       "reference_target_diagnostics_sha256": _sha256_file(target_diagnostics_path),
                       "test_set_accessed": False, "test_set_used": False,
                       "evaluation_l4_accessed": False, "l6_evaluation_accessed": False,
                       "stress_accessed": False})
    except Exception as exc:
        status.update({"status": "failed", "exception_type": type(exc).__name__, "exception": str(exc),
                       "test_set_accessed": False, "test_set_used": False,
                       "evaluation_l4_accessed": False, "l6_evaluation_accessed": False,
                       "stress_accessed": False})
        _write_json(status_path, status)
        raise
    _write_json(status_path, status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="运行Phase L L4 v3单因素development筛选")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--updates", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    result = run_phase_l_l4_screen_v3(
        output_dir=args.output_dir,
        seed=args.seed,
        updates=args.updates,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        features=args.features,
        blocks=args.blocks,
        device=args.device,
        use_amp=not args.no_amp,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
