"""Phase L L1 六臂共同数据集构建与训练编排。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import nn

from scripts.phase_l_data import make_phase_l_group, phase_l_group_ids
from scripts.phase_l_models import build_dn_sr_stages, build_phase_l_model
from scripts.phase_l_training import (
    _source_hashes,
    freeze_phase_l_checkpoint,
    load_phase_l_checkpoint,
    train_phase_l_stage,
)


L1_ARMS = {
    "L1-A": ("Direct-HR", "clean"),
    "L1-B": ("Direct-HR", "noisy"),
    "L1-C": ("EDSR-Joint", "clean"),
    "L1-D": ("EDSR-Joint", "noisy"),
    "L1-E": ("DN→SR", "clean"),
    "L1-F": ("DN→SR", "noisy"),
}


def _seed_arm_initialization(seed: int) -> None:
    """在构建模型前固定参数初始化；训练函数随后会重置训练期 RNG。"""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def array_sha256(values: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    view = memoryview(contiguous).cast("B")
    for start in range(0, len(view), 8 * 1024 * 1024):
        digest.update(view[start : start + 8 * 1024 * 1024])
    return digest.hexdigest()


def _dataset_role_manifest(bank: Mapping[str, Any]) -> dict[str, Any]:
    inter_reference_values = bank["reference_noise_correlation_observed"]
    finite_inter_reference_values = inter_reference_values[np.isfinite(inter_reference_values)]
    return {
        "role": bank["role"],
        "conditions": _json_safe(dict(bank.get("conditions", {}))),
        "conditions_per_group": _json_safe(bank.get("conditions_per_group", [])),
        "condition_vectors_sha256": array_sha256(bank["condition_vectors"]),
        "group_ids": bank["group_ids"].tolist(),
        "group_ids_sha256": array_sha256(bank["group_ids"]),
        "scene_type_counts": {
            str(name): int(count)
            for name, count in zip(*np.unique(bank["scene_types"], return_counts=True))
        },
        "array_sha256": dict(bank["array_sha256"]),
        "input_reference_noise_correlation_observed": {
            "mean": float(np.mean(bank["input_reference_noise_correlation_observed"], dtype=np.float64)),
            "min": float(np.min(bank["input_reference_noise_correlation_observed"])),
            "max": float(np.max(bank["input_reference_noise_correlation_observed"])),
        },
        "input_noise_spatial_lag1_observed": {
            "mean": float(np.mean(bank["input_noise_spatial_lag1_observed"], dtype=np.float64)),
            "min": float(np.min(bank["input_noise_spatial_lag1_observed"])),
            "max": float(np.max(bank["input_noise_spatial_lag1_observed"])),
        },
        "reference_noise_correlation_observed": {
            "pair_count": int(finite_inter_reference_values.size),
            "mean": float(np.mean(finite_inter_reference_values, dtype=np.float64))
            if finite_inter_reference_values.size
            else None,
            "min": float(np.min(finite_inter_reference_values)) if finite_inter_reference_values.size else None,
            "max": float(np.max(finite_inter_reference_values)) if finite_inter_reference_values.size else None,
        },
    }


def build_phase_l_role_arrays(
    role: str,
    *,
    reference_count: int,
    group_ids: Iterable[int] | None = None,
    include_reference_scenes: bool = False,
    conditions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ids = tuple(phase_l_group_ids(role) if group_ids is None else (int(value) for value in group_ids))
    if not ids:
        raise ValueError("group_ids 必须非空")
    if len(set(ids)) != len(ids):
        raise ValueError("group_ids 不得重复")
    allowed = set(phase_l_group_ids(role))
    if any(group_id not in allowed for group_id in ids):
        raise ValueError("group_ids 必须全部属于指定数据角色")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int) or reference_count < 1:
        raise ValueError("reference_count 必须为正整数")
    n = len(ids)
    references: dict[str, np.ndarray] = {
        "input_lr": np.empty((n, 1, 64, 64), dtype=np.float32),
        "clean_lr": np.empty((n, 1, 64, 64), dtype=np.float32),
        "clean_hr": np.empty((n, 1, 128, 128), dtype=np.float32),
        "noisy_reference_lr": np.empty((n, reference_count, 1, 64, 64), dtype=np.float32),
        "noisy_reference_hr": np.empty((n, reference_count, 1, 128, 128), dtype=np.float32),
    }
    if include_reference_scenes:
        references["reference_lr_clean"] = np.empty_like(references["noisy_reference_lr"])
        references["reference_hr_clean"] = np.empty_like(references["noisy_reference_hr"])
    scene_types = np.empty((n,), dtype="U40")
    condition_vectors = np.empty((n, 8), dtype=np.float32)
    conditions_per_group: list[dict[str, Any]] = []
    input_reference_correlations = np.empty((n,), dtype=np.float32)
    reference_correlations = np.empty((n,), dtype=np.float32)
    spatial_correlations = np.empty((n,), dtype=np.float32)
    for position, group_id in enumerate(ids):
        group_conditions: dict[str, Any] = {}
        for name, value in dict(conditions or {}).items():
            if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) > 0:
                if len(value) != n:
                    raise ValueError(f"每组条件 {name} 的长度必须等于 group_ids 数量")
                scalar = value[position]
                group_conditions[name] = scalar.item() if isinstance(scalar, np.generic) else scalar
            else:
                group_conditions[name] = value
        conditions_per_group.append(group_conditions)
        input_rho = float(group_conditions.get("input_reference_noise_correlation", 0.0))
        reference_rho_value = group_conditions.get("reference_noise_correlation")
        reference_rho = input_rho**2 if reference_rho_value is None else float(reference_rho_value)
        condition_vectors[position] = np.asarray(
            [
                float(group_conditions.get("looks", 4)) / 8.0,
                float(group_conditions.get("psf_sigma", 0.8)) / 1.2,
                (float(group_conditions.get("intensity_scale", 1.0)) - 0.6) / 0.8,
                float(group_conditions.get("input_noise_spatial_sigma", 0.0)) / 1.5,
                input_rho,
                reference_rho,
                float(group_conditions.get("shift_px", 0.0)),
                float(group_conditions.get("local_change_fraction", 0.0)) / 0.2,
            ],
            dtype=np.float32,
        )
        sample = make_phase_l_group(
            group_id,
            reference_count=reference_count,
            **group_conditions,
        )
        references["input_lr"][position, 0] = sample["input_lr"]
        references["clean_lr"][position, 0] = sample["clean_lr"]
        references["clean_hr"][position, 0] = sample["clean_hr"]
        references["noisy_reference_lr"][position, :, 0] = sample["noisy_reference_lr"]
        references["noisy_reference_hr"][position, :, 0] = sample["noisy_reference_hr"]
        if include_reference_scenes:
            references["reference_lr_clean"][position, :, 0] = sample["reference_lr_clean"]
            references["reference_hr_clean"][position, :, 0] = sample["reference_hr_clean"]
        scene_types[position] = sample["scene_type"]
        input_reference_correlations[position] = sample["input_reference_noise_correlation_observed"]
        reference_correlations[position] = sample["reference_noise_correlation_observed"]
        spatial_correlations[position] = sample["input_noise_spatial_lag1_observed"]
    result: dict[str, Any] = {
        "role": role,
        "conditions": dict(conditions or {}),
        "conditions_per_group": conditions_per_group,
        "condition_vectors": condition_vectors,
        "group_ids": np.asarray(ids, dtype=np.int64),
        "scene_types": scene_types,
        "input_reference_noise_correlation_observed": input_reference_correlations,
        "reference_noise_correlation_observed": reference_correlations,
        "input_noise_spatial_lag1_observed": spatial_correlations,
        **references,
    }
    result["array_sha256"] = {name: array_sha256(values) for name, values in references.items()}
    result["array_sha256"]["condition_vectors"] = array_sha256(condition_vectors)
    return result


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"不能序列化 Phase L 条件类型：{type(value).__name__}")


def _predict_numpy(
    model: nn.Module,
    inputs: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start : start + batch_size]).to(device)
            output = model(batch)
            prediction = getattr(output, "prediction", output)
            if not isinstance(prediction, torch.Tensor) or prediction.ndim != 4 or prediction.shape[1] != 1:
                raise ValueError("Phase L 模型输出必须是 [B,1,H,W] Tensor")
            if not torch.isfinite(prediction).all().item():
                raise FloatingPointError("DN→SR 中间预测含 NaN/Inf")
            outputs.append(prediction.float().cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def _stage_training(
    *,
    stage_dir: Path,
    model: nn.Module,
    train_inputs: np.ndarray,
    reference_bank: np.ndarray,
    selection_inputs: np.ndarray,
    selection_targets: np.ndarray,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    scale_factor: int,
    target_strategy: str = "single_reference",
    reference_count: int,
    training_target_role: str,
    selection_target_role: str,
    fingerprint: Mapping[str, Any],
    device: str,
    use_amp: bool,
    allow_negative_inputs: bool = False,
    training_pixel_mask: np.ndarray | None = None,
    train_condition_vectors: np.ndarray | None = None,
    selection_condition_vectors: np.ndarray | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    return train_phase_l_stage(
        run_dir=stage_dir,
        model=model,
        train_inputs=train_inputs,
        train_reference_bank=reference_bank,
        selection_inputs=selection_inputs,
        selection_targets=selection_targets,
        seed=seed,
        updates=updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        scale_factor=scale_factor,
        target_strategy=target_strategy,
        reference_count=reference_count,
        training_target_role=training_target_role,
        selection_target_role=selection_target_role,
        selection_every=max(1, min(500, updates // 10)),
        checkpoint_every=max(1, min(500, updates // 10)),
        log_every=max(1, min(100, updates // 100)),
        device=device,
        use_amp=use_amp,
        allow_negative_inputs=allow_negative_inputs,
        training_pixel_mask=training_pixel_mask,
        train_condition_vectors=train_condition_vectors,
        selection_condition_vectors=selection_condition_vectors,
        input_fingerprint=fingerprint,
        resume=resume,
    )


def _verified_completed_stage(
    stage_dir: Path,
    model: nn.Module,
    *,
    expected_input_fingerprint: Mapping[str, Any],
    expected_seed: int,
    expected_updates: int,
    expected_training_target_role: str,
    expected_selection_target_role: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = stage_dir / "manifest.json"
    config_path = stage_dir / "config.json"
    runtime_path = stage_dir / "runtime.json"
    checkpoint_path = stage_dir / "checkpoints/best.pt"
    if not all(path.is_file() for path in (manifest_path, config_path, runtime_path, checkpoint_path)):
        raise FileNotFoundError(f"已完成阶段缺少 manifest/config/runtime/checkpoint：{stage_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"阶段尚未 complete：{stage_dir}")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError(f"阶段 test flags 必须保持 false：{stage_dir}")
    expected_fingerprint = {
        **dict(expected_input_fingerprint),
        "training_pixel_mask_sha256": None,
        "train_condition_vectors_sha256": None,
        "selection_condition_vectors_sha256": None,
    }
    if (
        manifest.get("input_fingerprint") != expected_fingerprint
        or manifest.get("seed") != expected_seed
        or manifest.get("configured_updates") != expected_updates
        or manifest.get("training_target_role") != expected_training_target_role
        or manifest.get("selection_target_role") != expected_selection_target_role
    ):
        raise ValueError(f"已完成阶段的输入指纹、seed、预算或目标角色不匹配：{stage_dir}")
    if manifest.get("source_sha256") != _source_hashes():
        raise ValueError(f"已完成阶段的源码 SHA256 与当前实现不匹配：{stage_dir}")
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if config_sha != manifest.get("config_sha256"):
        raise ValueError(f"已完成阶段 config 哈希不匹配：{stage_dir}")
    if checkpoint_sha != manifest.get("checkpoint_sha256", {}).get("best.pt"):
        raise ValueError(f"已完成阶段 best checkpoint 哈希不匹配：{stage_dir}")
    load_phase_l_checkpoint(
        checkpoint_path,
        model,
        strict=True,
        expected_config_sha256=config_sha,
    )
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    if runtime.get("status") != "complete":
        raise ValueError(f"已完成阶段 runtime 状态不匹配：{stage_dir}")
    expected_freeze = {
        "run_id": stage_dir.name,
        "checkpoint": "checkpoints/best.pt",
        "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "config_sha256": config_sha,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    freeze_path = stage_dir / "checkpoint_freeze.json"
    if freeze_path.is_file():
        existing_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if existing_freeze != expected_freeze:
            raise ValueError(f"已冻结 checkpoint 的绑定信息不匹配：{stage_dir}")
        freeze = existing_freeze
    else:
        freeze = freeze_phase_l_checkpoint(stage_dir)
        if freeze != expected_freeze:
            raise ValueError(f"重新生成的 checkpoint freeze 不匹配：{stage_dir}")
    return runtime, freeze


def _train_or_resume_stage(
    *,
    stage_dir: Path,
    model: nn.Module,
    resume: bool,
    **training_arguments: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if stage_dir.is_dir():
        manifest_path = stage_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("status") == "complete":
                return _verified_completed_stage(
                    stage_dir,
                    model,
                    expected_input_fingerprint=training_arguments["fingerprint"],
                    expected_seed=training_arguments["seed"],
                    expected_updates=training_arguments["updates"],
                    expected_training_target_role=training_arguments["training_target_role"],
                    expected_selection_target_role=training_arguments["selection_target_role"],
                )
        if not resume:
            raise FileExistsError(f"阶段目录已存在；续跑需显式 resume：{stage_dir}")
    result = _stage_training(
        stage_dir=stage_dir,
        model=model,
        resume=stage_dir.exists(),
        **training_arguments,
    )
    freeze = freeze_phase_l_checkpoint(stage_dir)
    return result, freeze


def _run_single_arm(
    *,
    root: Path,
    arm_id: str,
    architecture: str,
    supervision: str,
    train: Mapping[str, Any],
    development: Mapping[str, Any],
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    features: int,
    blocks: int,
    device: str,
    use_amp: bool,
    resume: bool = False,
) -> dict[str, Any]:
    run_dir = root / "runs" / f"{arm_id.lower().replace('-', '_')}_s{seed}"
    train_target_key = "clean_hr" if supervision == "clean" else "noisy_reference_hr"
    train_reference_bank = train[train_target_key]
    if train_reference_bank.ndim == 4:
        train_reference_bank = train_reference_bank[:, None]
    reference_count = 1 if supervision == "clean" else 1
    common_fingerprint = {
        "dataset_roles": {"train": len(train["group_ids"]), "development": len(development["group_ids"])},
        "train_group_ids_sha256": array_sha256(train["group_ids"]),
        "development_group_ids_sha256": array_sha256(development["group_ids"]),
        "train_condition_vectors_sha256": train["array_sha256"]["condition_vectors"],
        "development_condition_vectors_sha256": development["array_sha256"]["condition_vectors"],
        "train_input_sha256": train["array_sha256"]["input_lr"],
        "development_input_sha256": development["array_sha256"]["input_lr"],
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "training_target_sha256": train["array_sha256"][train_target_key],
        "test_set_accessed": False,
        "test_set_used": False,
    }
    train_inputs = train["input_lr"]
    development_inputs = development["input_lr"]
    selection_targets = development["clean_hr"]
    _seed_arm_initialization(seed)
    if architecture != "DN→SR":
        model = build_phase_l_model(architecture, features=features, blocks=blocks)
        result, freeze = _train_or_resume_stage(
            stage_dir=run_dir,
            model=model,
            resume=resume,
            train_inputs=train_inputs,
            reference_bank=train_reference_bank,
            selection_inputs=development_inputs,
            selection_targets=selection_targets,
            seed=seed,
            updates=updates,
            batch_size=batch_size,
            learning_rate=learning_rate,
            scale_factor=2,
            reference_count=reference_count,
            training_target_role=f"{supervision}_hr_target",
            selection_target_role="clean_development_hr",
            fingerprint=common_fingerprint,
            device=device,
            use_amp=use_amp,
        )
        return {
            "arm_id": arm_id,
            "architecture": architecture,
            "supervision": supervision,
            "stage": result,
            "checkpoint_freeze": freeze,
        }

    stage_one_updates = updates // 2
    stage_two_updates = updates - stage_one_updates
    denoiser, super_resolver = build_dn_sr_stages(features=features, blocks=blocks)
    first_target_key = "clean_lr" if supervision == "clean" else "noisy_reference_lr"
    first_reference_bank = train[first_target_key]
    if first_reference_bank.ndim == 4:
        first_reference_bank = first_reference_bank[:, None]
    stage1_dir = run_dir / "stage1_denoiser"
    stage1_fingerprint = {
        **common_fingerprint,
        "clean_development_target_sha256": development["array_sha256"]["clean_lr"],
        "stage": "LR denoiser",
        "training_target_sha256": train["array_sha256"][first_target_key],
    }
    stage1, stage1_freeze = _train_or_resume_stage(
        stage_dir=stage1_dir,
        model=denoiser,
        resume=resume,
        train_inputs=train_inputs,
        reference_bank=first_reference_bank,
        selection_inputs=development_inputs,
        selection_targets=development["clean_lr"],
        seed=seed,
        updates=stage_one_updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        scale_factor=1,
        reference_count=1,
        training_target_role=f"{supervision}_lr_reference",
        selection_target_role="clean_development_lr",
        fingerprint=stage1_fingerprint,
        device=device,
        use_amp=use_amp,
    )
    load_phase_l_checkpoint(stage1_dir / "checkpoints/best.pt", denoiser, strict=True)
    train_denoised_lr = _predict_numpy(denoiser, train_inputs, batch_size=batch_size, device=torch.device(device))
    development_denoised_lr = _predict_numpy(
        denoiser,
        development_inputs,
        batch_size=batch_size,
        device=torch.device(device),
    )
    stage2_target_key = "clean_hr" if supervision == "clean" else "noisy_reference_hr"
    stage2_reference_bank = train[stage2_target_key]
    if stage2_reference_bank.ndim == 4:
        stage2_reference_bank = stage2_reference_bank[:, None]
    stage2_fingerprint = {
        **common_fingerprint,
        "stage": "HR super-resolution",
        "denoiser_best_checkpoint_sha256": hashlib.sha256(
            (stage1_dir / "checkpoints/best.pt").read_bytes()
        ).hexdigest(),
        "training_denoised_lr_sha256": array_sha256(train_denoised_lr),
        "development_denoised_lr_sha256": array_sha256(development_denoised_lr),
        "training_target_sha256": train["array_sha256"][stage2_target_key],
    }
    stage2, stage2_freeze = _train_or_resume_stage(
        stage_dir=run_dir / "stage2_super_resolution",
        model=super_resolver,
        resume=resume,
        train_inputs=train_denoised_lr,
        reference_bank=stage2_reference_bank,
        selection_inputs=development_denoised_lr,
        selection_targets=selection_targets,
        seed=seed + 1,
        updates=stage_two_updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        scale_factor=2,
        reference_count=1,
        training_target_role=f"{supervision}_hr_reference_after_frozen_denoiser",
        selection_target_role="clean_development_hr",
        fingerprint=stage2_fingerprint,
        device=device,
        use_amp=use_amp,
        allow_negative_inputs=True,
    )
    return {
        "arm_id": arm_id,
        "architecture": architecture,
        "supervision": supervision,
        "stage1": stage1,
        "stage2": stage2,
        "stage1_checkpoint_freeze": stage1_freeze,
        "stage2_checkpoint_freeze": stage2_freeze,
    }


def run_phase_l_l1_matrix(
    *,
    output_dir: str | Path,
    seed: int,
    updates_per_arm: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    arm_ids: Iterable[str] = tuple(L1_ARMS),
    train_group_ids: Iterable[int] | None = None,
    development_group_ids: Iterable[int] | None = None,
    training_conditions: Mapping[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    if isinstance(updates_per_arm, bool) or not isinstance(updates_per_arm, int) or updates_per_arm < 2:
        raise ValueError("updates_per_arm 必须至少为 2")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size 必须为正整数")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate 必须为正 finite")
    selected_arms = tuple(arm_ids)
    if not selected_arms or len(set(selected_arms)) != len(selected_arms) or any(
        arm not in L1_ARMS for arm in selected_arms
    ):
        raise ValueError("arm_ids 必须是非空且不重复的 L1-A 至 L1-F 子集")
    root = Path(output_dir)
    if resume and not root.is_dir():
        raise FileNotFoundError(f"找不到待续跑的 L1 矩阵目录：{root}")
    if not resume and root.exists():
        raise FileExistsError(root)

    train = build_phase_l_role_arrays(
        "train",
        reference_count=8,
        group_ids=train_group_ids,
        conditions=training_conditions,
    )
    development = build_phase_l_role_arrays(
        "development",
        reference_count=1,
        group_ids=development_group_ids,
    )
    dataset_manifest = {
        "roles": {"train": _dataset_role_manifest(train), "development": _dataset_role_manifest(development)},
        "training_conditions": _json_safe(dict(training_conditions or {})),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    run_config = {
        "seed": seed,
        "updates_per_arm": updates_per_arm,
        "cascade_stage_updates": [updates_per_arm // 2, updates_per_arm - updates_per_arm // 2],
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "use_amp": bool(use_amp and device.startswith("cuda")),
        "arms": list(selected_arms),
        "training_conditions": _json_safe(dict(training_conditions or {})),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    status_path = root / "matrix_status.json"

    if resume:
        for name, expected in (("dataset_manifest.json", dataset_manifest), ("matrix_config.json", run_config)):
            path = root / name
            if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
                raise ValueError(f"续跑时 {name} 与当前数据或配置不一致")
        if not status_path.is_file():
            raise FileNotFoundError("续跑矩阵缺少 matrix_status.json")
        saved_status = json.loads(status_path.read_text(encoding="utf-8"))
        if saved_status.get("status") == "complete":
            raise ValueError("L1 矩阵已经 complete，无需续跑")
        if saved_status.get("test_set_accessed") is not False or saved_status.get("test_set_used") is not False:
            raise ValueError("L1 矩阵 test flags 必须保持 false 才能续跑")
        completed_ids = saved_status.get("completed_arms", [])
        results = saved_status.get("completed_results", [])
        if completed_ids != list(selected_arms[: len(completed_ids)]) or len(results) != len(completed_ids):
            raise ValueError("续跑矩阵的已完成 arm 顺序或结果记录不完整")
        if [item.get("arm_id") for item in results] != completed_ids:
            raise ValueError("续跑矩阵的 completed_results 与 completed_arms 不匹配")
    else:
        root.mkdir(parents=True, exist_ok=False)
        (root / "runs").mkdir()
        (root / "dataset_manifest.json").write_text(
            json.dumps(dataset_manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        (root / "matrix_config.json").write_text(
            json.dumps(run_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        results = []
        status_path.write_text(
            json.dumps(
                {"status": "running", "completed_arms": [], "completed_results": [],
                 "test_set_accessed": False, "test_set_used": False},
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    try:
        for arm_id in selected_arms[len(results) :]:
            architecture, supervision = L1_ARMS[arm_id]
            result = _run_single_arm(
                root=root,
                arm_id=arm_id,
                architecture=architecture,
                supervision=supervision,
                train=train,
                development=development,
                seed=seed,
                updates=updates_per_arm,
                batch_size=batch_size,
                learning_rate=learning_rate,
                features=features,
                blocks=blocks,
                device=device,
                use_amp=use_amp,
                resume=resume,
            )
            results.append(result)
            status_path.write_text(
                json.dumps(
                    {"status": "running", "completed_arms": [item["arm_id"] for item in results],
                     "completed_results": results,
                     "test_set_accessed": False, "test_set_used": False},
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
    except Exception as exc:
        status_path.write_text(
            json.dumps(
                {"status": "failed", "completed_arms": [item["arm_id"] for item in results],
                 "completed_results": results,
                 "exception_type": type(exc).__name__, "exception": str(exc),
                 "test_set_accessed": False, "test_set_used": False},
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        raise
    status = {"status": "complete", "completed_arms": [item["arm_id"] for item in results],
              "test_set_accessed": False, "test_set_used": False}
    (root / "matrix_results.json").write_text(
        json.dumps(results, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    status_path.write_text(json.dumps(status, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return status


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 Phase L L1 六臂含噪监督筛选")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的唯一矩阵输出目录")
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--updates-per-arm", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true", help="在配置、数据指纹和 GPU 环境一致时续跑现有矩阵")
    parser.add_argument("--arm", action="append", choices=tuple(L1_ARMS), help="指定一个或多个 L1 arm；默认全六臂")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = run_phase_l_l1_matrix(
        output_dir=args.output_dir,
        seed=args.seed,
        updates_per_arm=args.updates_per_arm,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        features=args.features,
        blocks=args.blocks,
        device=args.device,
        use_amp=not args.no_amp,
        arm_ids=args.arm or tuple(L1_ARMS),
        resume=args.resume,
    )
    print(f"Phase L L1 矩阵完成：{args.output_dir}，arms={','.join(result['completed_arms'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
