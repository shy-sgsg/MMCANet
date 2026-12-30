"""Phase L6冻结三seed训练、一次性评价与stress队列编排。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from scripts.phase_l_data import make_phase_l_group, phase_l_group_ids
from scripts.phase_l_evaluation import _lee_filter
from scripts.phase_l_l4_combination_v3 import balanced_joint_factor_values, build_l4_combined_bank
from scripts.phase_l_l4_screen_v3 import _condition_vector
from scripts.phase_l_metrics import evaluate_restoration_metrics
from scripts.phase_l_models import build_dn_sr_stages, build_phase_l_conditioned_model, build_phase_l_model
from scripts.phase_k_models import estimate_convolution_macs, parameter_counts
from scripts.phase_l_runner import (
    L1_ARMS,
    _run_single_arm,
    _seed_arm_initialization,
    _stage_training,
    array_sha256,
    build_phase_l_role_arrays,
)
from scripts.phase_l_training import _source_hashes as _training_source_hashes
from scripts.phase_l_training import freeze_phase_l_checkpoint, load_phase_l_checkpoint


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/phase_l/phase_l_l6_formal_v1a.json"
OUTPUT_DIR = ROOT / "experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a"
METHOD_IDS = (
    "edsr_clean_m1",
    "edsr_noisy_m1",
    "dnsr_clean_m1",
    "dnsr_noisy_m1",
    "edsr_noisy_m8_fixed",
    "edsr_noisy_m8_randomized",
    "edsr_noisy_m8_conditioned",
)
LEGACY_L1_METHODS = {
    "edsr_clean_m1": "L1-C",
    "edsr_noisy_m1": "L1-D",
    "dnsr_clean_m1": "L1-E",
    "dnsr_noisy_m1": "L1-F",
}
M8_METHODS = (
    "edsr_noisy_m8_fixed",
    "edsr_noisy_m8_randomized",
    "edsr_noisy_m8_conditioned",
)
ELIGIBLE_STRESS_BASELINES = ("edsr_noisy_m1", "dnsr_noisy_m1", "edsr_noisy_m8_fixed")
RANDOMIZED_FACTORS = ("looks", "intensity_scale")
SELECTION_CONDITIONS = (
    ("nominal", 4, 1.0),
    ("looks_1", 1, 1.0),
    ("scale_0p6", 4, 0.6),
    ("looks_1_scale_0p6", 1, 0.6),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须是对象：{path}")
    return value


def _source_hashes() -> dict[str, str]:
    relative_paths = (
        "scripts/phase_l_l6_formal_v1.py",
        "scripts/phase_l_data.py",
        "scripts/phase_l_l4_screen_v3.py",
        "scripts/phase_l_l4_combination_v3.py",
        "scripts/phase_l_models.py",
        "scripts/phase_l_metrics.py",
        "scripts/phase_l_runner.py",
        "scripts/phase_l_training.py",
        "scripts/phase_l_evaluation.py",
        "scripts/phase_l_supervision.py",
        "scripts/phase_k_models.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py",
    )
    return {relative: _sha256(ROOT / relative) for relative in relative_paths}


def validate_protocol(protocol: Mapping[str, Any] | None = None) -> dict[str, Any]:
    selected = dict(protocol or _read_json(PROTOCOL_PATH))
    if selected.get("status") != "FROZEN_BEFORE_L6_DEVELOPMENT_AND_SEALED_COHORT_ACCESS":
        raise ValueError("L6 protocol尚未冻结")
    parent = selected.get("parent_protocol")
    if not isinstance(parent, Mapping) or not parent.get("path") or not parent.get("sha256"):
        raise ValueError("L6协议必须保留已冻结父协议路径与SHA256")
    parent_path = ROOT / str(parent["path"])
    if not parent_path.is_file() or _sha256(parent_path) != parent["sha256"]:
        raise ValueError("L6协议父版本文件或SHA256变化")
    seeds = selected["training"]["paired_seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3 or selected["training"]["paired_seed_count"] != 3:
        raise ValueError("L6必须恰含三个唯一paired seed")
    methods = selected["formal_methods"]
    if tuple(item["id"] for item in methods) != METHOD_IDS:
        raise ValueError("L6 protocol method IDs与runner不一致")
    strata = selected["stress_strata"]
    if len(strata) != 18 or len({item["id"] for item in strata}) != 18:
        raise ValueError("L6 stress cohort必须含18个唯一预登记stratum")
    for row in strata:
        rho = float(row["input_reference_noise_correlation"])
        rho_pair = float(row["reference_noise_correlation"])
        if not 0.0 <= rho <= 1.0 or rho * rho > rho_pair + 1e-12:
            raise ValueError(f"L6 stress相关参数违反协方差约束：{row['id']}")
        if not math.isclose(rho, 0.0, abs_tol=1e-12) or not math.isclose(rho_pair, 0.0, abs_tol=1e-12):
            raise ValueError("L6推理stress不能改变不会进入推理模型的reference-only噪声相关参数")
    if selected.get("sealed_access_flags") != {
        "development_l1_formal_accessed": False,
        "evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }:
        raise ValueError("L6 protocol冻结时sealed access flags必须全为false")
    return selected


def stress_assignments(*, seed: int = 20261221) -> tuple[tuple[int, ...], list[dict[str, Any]], list[int]]:
    """按冻结18-stratum设计给每个stress group分配唯一输入条件。"""
    protocol = validate_protocol()
    ids = tuple(phase_l_group_ids("stress"))
    strata = protocol["stress_strata"]
    base = np.tile(np.arange(len(strata), dtype=np.int64), int(math.ceil(len(ids) / len(strata))))[: len(ids)]
    np.random.default_rng(int(seed)).shuffle(base)
    assignments: list[dict[str, Any]] = []
    for stratum_index in base:
        item = dict(strata[int(stratum_index)])
        item.pop("id")
        assignments.append(item)
    counts = np.bincount(base, minlength=len(strata)).astype(int).tolist()
    if max(counts) - min(counts) > 1:
        raise AssertionError("balanced stress assignment组数差超过1")
    return ids, assignments, counts


def _l6_condition_vector(*, looks: int, scale: float) -> np.ndarray:
    values = np.zeros((8,), dtype=np.float32)
    values += _condition_vector("looks", looks)
    values += _condition_vector("intensity_scale", scale)
    return values


def _concat_selection_banks(banks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    required = ("input_lr", "clean_lr", "clean_hr", "group_ids", "condition_vectors")
    combined: dict[str, Any] = {}
    for name in required:
        combined[name] = np.concatenate([np.asarray(bank[name]) for bank in banks], axis=0)
    combined["role"] = "development_l1_formal"
    combined["conditions_per_group"] = [
        item for bank in banks for item in bank["conditions_per_group"]
    ]
    combined["scene_types"] = np.concatenate([np.asarray(bank["scene_types"]) for bank in banks])
    combined["array_sha256"] = {name: array_sha256(combined[name]) for name in required}
    combined["array_sha256"]["condition_vectors"] = array_sha256(combined["condition_vectors"])
    return combined


def build_selection_bank(*, group_ids: Sequence[int] | None = None) -> dict[str, Any]:
    """构造四条件等权selection bank；intensity_scale只作用于SAR LR输入。"""
    ids = tuple(int(x) for x in (
        phase_l_group_ids("development_l1_formal") if group_ids is None else group_ids
    ))
    if not ids or len(set(ids)) != len(ids) or any(x not in phase_l_group_ids("development_l1_formal") for x in ids):
        raise ValueError("selection group IDs必须是唯一development_l1_formal子集")
    banks: list[dict[str, Any]] = []
    for condition_id, looks, scale in SELECTION_CONDITIONS:
        bank = build_phase_l_role_arrays(
            "development_l1_formal",
            reference_count=1,
            group_ids=ids,
            conditions={"looks": looks, "psf_sigma": 0.8, "intensity_scale": 1.0},
        )
        # PSF/clean targets remain fixed; only the already degraded SAR input is rescaled.
        bank["input_lr"] = np.ascontiguousarray(bank["input_lr"] * np.float32(scale))
        bank["condition_vectors"] = np.stack(
            [_l6_condition_vector(looks=looks, scale=scale) for _ in ids], axis=0
        )
        bank["conditions_per_group"] = [
            {"condition_id": condition_id, "looks": looks, "intensity_scale": scale}
            for _ in ids
        ]
        banks.append(bank)
    return _concat_selection_banks(banks)


def _build_nominal_l1_train_bank() -> dict[str, Any]:
    return build_phase_l_role_arrays("train", reference_count=8)


def _build_m8_train_bank(*, randomized: bool) -> dict[str, Any]:
    ids = tuple(phase_l_group_ids("train"))
    factor_values = None
    if randomized:
        factor_values = balanced_joint_factor_values(
            "train", RANDOMIZED_FACTORS, seed=20261221, group_ids=ids
        )
    return build_l4_combined_bank(
        "train",
        factors=RANDOMIZED_FACTORS,
        factor_values_by_group=factor_values,
        condition_factors=RANDOMIZED_FACTORS,
        group_ids=ids,
    )


def _git_state() -> dict[str, Any]:
    result: dict[str, Any] = {"cwd": str(ROOT), "git_status": None, "commit": None}
    for key, command in (
        ("commit", ["git", "rev-parse", "HEAD"]),
        ("git_status", ["git", "status", "--short", "--untracked-files=all"]),
    ):
        try:
            completed = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True, timeout=10, check=True
            )
            result[key] = completed.stdout.strip()
        except (OSError, subprocess.SubprocessError) as error:
            result[key] = f"ERROR:{type(error).__name__}:{error}"
    return result


def _make_matrix_config(protocol: Mapping[str, Any], device: torch.device, *, batch_size: int,
                        updates: int, features: int, blocks: int, learning_rate: float,
                        use_amp: bool, source_hashes: Mapping[str, str]) -> dict[str, Any]:
    return {
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "source_sha256": dict(source_hashes),
        "paired_seeds": protocol["training"]["paired_seeds"],
        "methods": list(METHOD_IDS),
        "device": str(device),
        "batch_size": int(batch_size),
        "updates": int(updates),
        "features": int(features),
        "blocks": int(blocks),
        "learning_rate": float(learning_rate),
        "use_amp": bool(use_amp and device.type == "cuda"),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_accessed": False,
        "stress_accessed": False,
    }


def _run_dir_for(root: Path, method_id: str, seed: int) -> Path:
    if method_id in LEGACY_L1_METHODS:
        legacy = LEGACY_L1_METHODS[method_id]
        name = legacy.lower().replace("-", "_")
    else:
        name = method_id
    return root / "runs" / f"{name}_s{seed}"


def _m8_arm(
    *, root: Path, method_id: str, seed: int, train_bank: Mapping[str, Any],
    selection_bank: Mapping[str, Any], protocol_sha256: str, source_hashes: Mapping[str, str],
    updates: int, batch_size: int, learning_rate: float, features: int, blocks: int,
    device: str, use_amp: bool, resume: bool,
) -> dict[str, Any]:
    run_dir = _run_dir_for(root, method_id, seed)
    conditioned = method_id == "edsr_noisy_m8_conditioned"
    model = (
        build_phase_l_conditioned_model("EDSR-Joint", features=features, blocks=blocks)
        if conditioned else build_phase_l_model("EDSR-Joint", features=features, blocks=blocks)
    )
    fingerprint = {
        "protocol_sha256": protocol_sha256,
        "method_id": method_id,
        "seed": seed,
        "train_group_ids_sha256": train_bank["array_sha256"]["group_ids"],
        "selection_group_ids_sha256": array_sha256(selection_bank["group_ids"]),
        "train_input_sha256": train_bank["array_sha256"]["input_lr"],
        "train_clean_hr_sha256": train_bank["array_sha256"]["clean_hr"],
        "train_noisy_reference_hr_sha256": train_bank["array_sha256"]["noisy_reference_hr"],
        "selection_input_sha256": array_sha256(selection_bank["input_lr"]),
        "selection_clean_hr_sha256": array_sha256(selection_bank["clean_hr"]),
        "selection_condition_vectors_sha256": array_sha256(selection_bank["condition_vectors"]),
        "factor_assignments": train_bank["factor_values_by_group"],
        "source_sha256": dict(source_hashes),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    model_seed = int(seed)
    _seed_arm_initialization(model_seed)
    if run_dir.exists():
        if not resume:
            raise FileExistsError(f"L6 run目录已存在，需用--resume且完全匹配：{run_dir}")
        manifest_path = run_dir / "manifest.json"
        freeze_path = run_dir / "checkpoint_freeze.json"
        if manifest_path.is_file() and freeze_path.is_file() and _read_json(manifest_path).get("status") == "complete":
            manifest = _read_json(manifest_path)
            freeze = _read_json(freeze_path)
            checkpoint = run_dir / freeze["checkpoint"]
            if manifest.get("input_fingerprint") != {
                **fingerprint,
                "training_pixel_mask_sha256": None,
                "train_condition_vectors_sha256": array_sha256(train_bank["condition_vectors"]) if conditioned else None,
                "selection_condition_vectors_sha256": array_sha256(selection_bank["condition_vectors"]) if conditioned else None,
            }:
                raise ValueError(f"completed M8 run输入指纹变化：{run_dir}")
            if _sha256(checkpoint) != freeze.get("checkpoint_sha256"):
                raise ValueError(f"completed M8 checkpoint hash错误：{run_dir}")
            load_phase_l_checkpoint(checkpoint, model, strict=True, expected_config_sha256=freeze["config_sha256"])
            runtime = _read_json(run_dir / "runtime.json")
            return {"method_id": method_id, "seed": seed, "run_dir": str(run_dir),
                    "best_selection_psnr_db": runtime.get("best_selection_psnr_db"),
                    "checkpoint_freeze": freeze, "status": "complete"}
    if method_id == "edsr_noisy_m8_randomized":
        assignment_seed = 20261221
    else:
        assignment_seed = 20261221
    target_bank = train_bank["noisy_reference_hr"]
    condition_train = train_bank["condition_vectors"] if conditioned else None
    condition_selection = selection_bank["condition_vectors"] if conditioned else None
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
        target_strategy="fixed_reference_mean",
        reference_count=8,
        training_target_role="equal_fixed_mean_of_8_noisy_hr_references",
        selection_target_role="four_condition_group_balanced_clean_development_l1_formal",
        fingerprint={**fingerprint, "randomization_assignment_seed": assignment_seed},
        device=device,
        use_amp=use_amp,
        train_condition_vectors=condition_train,
        selection_condition_vectors=condition_selection,
        resume=run_dir.exists(),
    )
    freeze = freeze_phase_l_checkpoint(run_dir)
    load_phase_l_checkpoint(
        run_dir / freeze["checkpoint"], model, strict=True,
        expected_config_sha256=freeze["config_sha256"],
    )
    return {"method_id": method_id, "seed": seed, "run_dir": str(run_dir),
            "best_selection_psnr_db": training.get("best_selection_psnr_db"),
            "training": training, "checkpoint_freeze": freeze, "status": "complete"}


def train_l6_formal(
    *, output_dir: str | Path = OUTPUT_DIR, device: str = "cuda", batch_size: int = 64,
    updates: int = 20_000, learning_rate: float = 3e-4, features: int = 32,
    blocks: int = 8, use_amp: bool = True, resume: bool = False,
) -> dict[str, Any]:
    protocol = validate_protocol()
    if batch_size < 1 or updates < 1 or features < 4 or blocks < 1 or learning_rate <= 0:
        raise ValueError("L6训练超参数无效")
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("L6正式训练要求CUDA可见")
    if device_obj.type == "cuda":
        torch.cuda.init()
        gpu = torch.cuda.get_device_name(device_obj)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_obj)
    else:
        gpu, free_bytes, total_bytes = None, None, None
    root = Path(output_dir)
    source_hashes = _source_hashes()
    config = _make_matrix_config(
        protocol, device_obj, batch_size=batch_size, updates=updates, features=features,
        blocks=blocks, learning_rate=learning_rate, use_amp=use_amp, source_hashes=source_hashes,
    )
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if root.exists():
        if not resume:
            raise FileExistsError(f"L6输出目录已存在，拒绝覆盖：{root}")
        saved_config = _read_json(root / "training_config.json")
        manifest = _read_json(root / "training_manifest.json")
        if saved_config.get("config_sha256") != config_hash or manifest.get("protocol_sha256") != _sha256(PROTOCOL_PATH):
            raise ValueError("L6 resume protocol/config/source与现有run不匹配")
        if manifest.get("status") == "checkpoints_frozen":
            raise RuntimeError("L6训练已全部冻结；无需resume")
    else:
        if resume:
            raise FileNotFoundError(f"找不到L6待恢复run：{root}")
        root.mkdir(parents=True, exist_ok=False)
        (root / "runs").mkdir()
        disk = shutil.disk_usage(root.parent)
        _write_json(root / "training_config.json", {"config": config, "config_sha256": config_hash})
        _write_json(root / "environment.json", {
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "device": str(device_obj), "gpu": gpu,
            "cuda_free_preflight_bytes": free_bytes, "cuda_total_bytes": total_bytes,
            "disk_free_preflight_bytes": int(disk.free), "git_state": _git_state(),
        })
        manifest = {
            "status": "training", "protocol_sha256": _sha256(PROTOCOL_PATH),
            "config_sha256": config_hash, "source_sha256": source_hashes,
            "methods": list(METHOD_IDS), "paired_seeds": protocol["training"]["paired_seeds"],
            "completed_runs": [], "runs": {},
            "development_l1_formal_accessed": False, "evaluation_accessed": False,
            "stress_accessed": False, "test_set_accessed": False, "test_set_used": False,
        }
        _write_json(root / "training_manifest.json", manifest)
        (root / "command.txt").write_text(
            f"python -m scripts.phase_l_l6_formal_v1 train --device {device} --batch-size {batch_size} --updates {updates} --learning-rate {learning_rate} --features {features} --blocks {blocks}\n",
            encoding="utf-8",
        )
    if manifest.get("source_sha256") != source_hashes:
        raise ValueError("L6训练源码hash与冻结矩阵manifest不匹配")

    # 256个development组×4条件：首次L6 development像元访问发生在冻结协议与run config之后。
    selection_bank = build_selection_bank()
    selection_hashes = {name: array_sha256(selection_bank[name]) for name in (
        "input_lr", "clean_lr", "clean_hr", "group_ids", "condition_vectors"
    )}
    selection_manifest = {
        "role": "development_l1_formal", "condition_ids": [item[0] for item in SELECTION_CONDITIONS],
        "group_count": len(phase_l_group_ids("development_l1_formal")),
        "row_count": len(selection_bank["group_ids"]), "array_sha256": selection_hashes,
        "conditions_per_group": selection_bank["conditions_per_group"],
        "evaluation_accessed": False, "stress_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
    }
    selection_path = root / "development_selection_manifest.json"
    if selection_path.exists():
        if _read_json(selection_path) != selection_manifest:
            raise ValueError("L6 development selection manifest在resume时变化")
    else:
        _write_json(selection_path, selection_manifest)
    manifest["development_l1_formal_accessed"] = True
    manifest["development_selection_manifest_sha256"] = _sha256(selection_path)
    _write_json(root / "training_manifest.json", manifest)

    # L1 paired supervision/cascade screen models use the frozen single-reference recipe.
    nominal_train = _build_nominal_l1_train_bank()
    seed_to_run = [int(x) for x in protocol["training"]["paired_seeds"]]
    for seed in seed_to_run:
        for method_id, legacy_arm in LEGACY_L1_METHODS.items():
            run_key = f"{method_id}_s{seed}"
            if run_key in manifest["completed_runs"]:
                continue
            architecture, supervision = L1_ARMS[legacy_arm]
            result = _run_single_arm(
                root=root, arm_id=legacy_arm, architecture=architecture,
                supervision=supervision, train=nominal_train, development=selection_bank,
                seed=seed, updates=updates, batch_size=batch_size, learning_rate=learning_rate,
                features=features, blocks=blocks, device=str(device_obj), use_amp=use_amp,
                resume=resume,
            )
            run_dir = _run_dir_for(root, method_id, seed)
            record = {"method_id": method_id, "seed": seed, "run_dir": str(run_dir),
                      "status": "complete", "legacy_arm_id": legacy_arm,
                      "training_result": result}
            manifest["runs"][run_key] = record
            manifest["completed_runs"].append(run_key)
            _write_json(root / "training_manifest.json", manifest)
    del nominal_train

    fixed_m8 = _build_m8_train_bank(randomized=False)
    for seed in seed_to_run:
        method_id = "edsr_noisy_m8_fixed"
        run_key = f"{method_id}_s{seed}"
        if run_key in manifest["completed_runs"]:
            continue
        result = _m8_arm(
            root=root, method_id=method_id, seed=seed, train_bank=fixed_m8,
            selection_bank=selection_bank, protocol_sha256=_sha256(PROTOCOL_PATH),
            source_hashes=source_hashes, updates=updates, batch_size=batch_size,
            learning_rate=learning_rate, features=features, blocks=blocks,
            device=str(device_obj), use_amp=use_amp, resume=resume,
        )
        manifest["runs"][run_key] = result
        manifest["completed_runs"].append(run_key)
        _write_json(root / "training_manifest.json", manifest)
    del fixed_m8

    random_m8 = _build_m8_train_bank(randomized=True)
    for seed in seed_to_run:
        for method_id in ("edsr_noisy_m8_randomized", "edsr_noisy_m8_conditioned"):
            run_key = f"{method_id}_s{seed}"
            if run_key in manifest["completed_runs"]:
                continue
            result = _m8_arm(
                root=root, method_id=method_id, seed=seed, train_bank=random_m8,
                selection_bank=selection_bank, protocol_sha256=_sha256(PROTOCOL_PATH),
                source_hashes=source_hashes, updates=updates, batch_size=batch_size,
                learning_rate=learning_rate, features=features, blocks=blocks,
                device=str(device_obj), use_amp=use_amp, resume=resume,
            )
            manifest["runs"][run_key] = result
            manifest["completed_runs"].append(run_key)
            _write_json(root / "training_manifest.json", manifest)
    del random_m8, selection_bank

    expected_runs = {f"{method}_s{seed}" for seed in seed_to_run for method in METHOD_IDS}
    if set(manifest["completed_runs"]) != expected_runs:
        raise RuntimeError("L6 formal矩阵run覆盖不完整")
    final_checkpoint_hashes = _audit_all_checkpoints(root, manifest, source_hashes)
    _freeze_development_baseline_choice(root, seed_to_run)
    manifest.update({
        "status": "checkpoints_frozen", "all_checkpoints_sha256": final_checkpoint_hashes,
        "development_baseline_selection_sha256": _sha256(root / "development_baseline_selection.json"),
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evaluation_accessed": False, "stress_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
    })
    _write_json(root / "training_manifest.json", manifest)
    return {"status": manifest["status"], "completed_run_count": len(expected_runs),
            "protocol_sha256": manifest["protocol_sha256"], "manifest_sha256": _sha256(root / "training_manifest.json")}


def _audit_run_checkpoint(run_dir: Path, *, expected_source_hashes: Mapping[str, str]) -> list[dict[str, Any]]:
    stage_dirs = [run_dir]
    if (run_dir / "stage1_denoiser").is_dir() and (run_dir / "stage2_super_resolution").is_dir():
        stage_dirs = [run_dir / "stage1_denoiser", run_dir / "stage2_super_resolution"]
    records: list[dict[str, Any]] = []
    for stage_dir in stage_dirs:
        manifest = _read_json(stage_dir / "manifest.json")
        freeze = _read_json(stage_dir / "checkpoint_freeze.json")
        config = _read_json(stage_dir / "config.json")
        checkpoint = stage_dir / freeze["checkpoint"]
        manifest_path = stage_dir / "manifest.json"
        if manifest.get("status") != "complete":
            raise ValueError(f"L6 stage未complete：{stage_dir}")
        if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
            raise ValueError(f"L6 stage test flags错误：{stage_dir}")
        if _sha256(checkpoint) != freeze.get("checkpoint_sha256"):
            raise ValueError(f"L6 checkpoint freeze hash错误：{stage_dir}")
        if _sha256(manifest_path) != freeze.get("manifest_sha256"):
            raise ValueError(f"L6 frozen manifest hash错误：{stage_dir}")
        if _sha256(stage_dir / "config.json") != freeze.get("config_sha256"):
            raise ValueError(f"L6 checkpoint config hash错误：{stage_dir}")
        current_training_sources = _training_source_hashes()
        if manifest.get("source_sha256") != current_training_sources:
            raise ValueError(f"L6 stage source hash与正式矩阵不一致：{stage_dir}")
        if any(expected_source_hashes.get(name) != value for name, value in current_training_sources.items()):
            raise ValueError(f"L6 stage dependency source未绑定到外层矩阵manifest：{stage_dir}")
        records.append({"stage": stage_dir.name, "checkpoint_sha256": _sha256(checkpoint),
                        "config_sha256": freeze["config_sha256"], "manifest_sha256": freeze["manifest_sha256"]})
    return records


def _audit_all_checkpoints(root: Path, manifest: Mapping[str, Any], source_hashes: Mapping[str, str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for method_id in METHOD_IDS:
        for seed in manifest["paired_seeds"]:
            run_key = f"{method_id}_s{seed}"
            run_dir = _run_dir_for(root, method_id, int(seed))
            result[run_key] = _audit_run_checkpoint(run_dir, expected_source_hashes=source_hashes)
    return result


def _selection_score(run_dir: Path, method_id: str) -> float:
    final_stage = run_dir / "stage2_super_resolution" if method_id.startswith("dnsr_") else run_dir
    runtime = _read_json(final_stage / "runtime.json")
    score = float(runtime["best_selection_psnr_db"])
    if not math.isfinite(score):
        raise ValueError(f"development selection PSNR必须finite：{run_dir}")
    return score


def _freeze_development_baseline_choice(root: Path, seeds: Sequence[int]) -> dict[str, Any]:
    scores = {
        method_id: [_selection_score(_run_dir_for(root, method_id, int(seed)), method_id) for seed in seeds]
        for method_id in ELIGIBLE_STRESS_BASELINES
    }
    means = {method_id: float(np.mean(values, dtype=np.float64)) for method_id, values in scores.items()}
    selected = max(
        ELIGIBLE_STRESS_BASELINES,
        key=lambda method_id: (means[method_id], -ELIGIBLE_STRESS_BASELINES.index(method_id)),
    )
    selection = {
        "selected_method_id": selected,
        "eligible_method_ids": list(ELIGIBLE_STRESS_BASELINES),
        "mean_selection_psnr_db_by_method": means,
        "seed_selection_psnr_db_by_method": {key: [float(x) for x in value] for key, value in scores.items()},
        "selection_role": "development_l1_formal",
        "selection_rule": "三seed各自best checkpoint的四条件development PSNR均值，再按method等权比较；只在三个预登记同含噪监督baseline中选最大者。",
        "evaluation_accessed": False, "stress_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
    }
    path = root / "development_baseline_selection.json"
    if path.exists():
        if _read_json(path) != selection:
            raise ValueError("已有development baseline选择与冻结选择规则或得分不同")
    else:
        _write_json(path, selection)
    return selection


def build_evaluation_bank(role: str) -> dict[str, Any]:
    """只构造指定L6 role的输入与clean target；不保留无关reference数组。"""
    protocol = validate_protocol()
    if role not in {"evaluation", "stress"}:
        raise ValueError("L6最终评价只允许evaluation或stress")
    if role == "stress":
        ids, assignments, counts = stress_assignments()
        strata = protocol["stress_strata"]
        stratum_keys = [item["id"] for item in strata]
        stratum_indices = []
        for assignment in assignments:
            match = next(item for item in strata if all(
                float(item[key]) == float(assignment[key])
                for key in ("looks", "psf_sigma", "intensity_scale", "input_noise_spatial_sigma",
                            "input_reference_noise_correlation", "reference_noise_correlation")
            ))
            stratum_indices.append(stratum_keys.index(match["id"]))
    else:
        ids = tuple(phase_l_group_ids("evaluation"))
        nominal = dict(protocol["stress_strata"][0])
        nominal.pop("id")
        assignments = [dict(nominal) for _ in ids]
        counts = [len(ids)]
        stratum_keys = ["nominal"]
        stratum_indices = [0 for _ in ids]
    if not ids or len(ids) != len(set(ids)) or any(x not in phase_l_group_ids(role) for x in ids):
        raise ValueError(f"{role} group IDs无效")

    input_lr = np.empty((len(ids), 1, 64, 64), dtype=np.float32)
    clean_hr = np.empty((len(ids), 1, 128, 128), dtype=np.float32)
    condition_vectors = np.empty((len(ids), 8), dtype=np.float32)
    scene_types = np.empty((len(ids),), dtype="U40")
    conditions_per_group: list[dict[str, Any]] = []
    for position, (group_id, assignment, stratum_index) in enumerate(zip(ids, assignments, stratum_indices)):
        looks = int(assignment["looks"])
        psf_sigma = float(assignment["psf_sigma"])
        intensity_scale = float(assignment["intensity_scale"])
        spatial_sigma = float(assignment["input_noise_spatial_sigma"])
        input_reference_correlation = float(assignment["input_reference_noise_correlation"])
        reference_correlation = float(assignment["reference_noise_correlation"])
        sample = make_phase_l_group(
            int(group_id), looks=looks, reference_count=1, psf_sigma=psf_sigma,
            intensity_scale=1.0, input_noise_spatial_sigma=spatial_sigma,
            input_reference_noise_correlation=input_reference_correlation,
            reference_noise_correlation=reference_correlation,
        )
        input_lr[position, 0] = sample["input_lr"] * np.float32(intensity_scale)
        clean_hr[position, 0] = sample["clean_hr"]
        condition_vectors[position] = _l6_condition_vector(looks=looks, scale=intensity_scale)
        scene_types[position] = sample["scene_type"]
        conditions_per_group.append({
            "group_id": int(group_id), "stratum_id": stratum_keys[int(stratum_index)],
            **{key: float(value) if key != "looks" else int(value) for key, value in assignment.items()},
            "input_reference_noise_correlation_observed": float(sample["input_reference_noise_correlation_observed"]),
            "reference_noise_correlation_observed": (
                None if sample["reference_noise_correlation_observed"] is None
                else float(sample["reference_noise_correlation_observed"])
            ),
            "input_noise_spatial_lag1_observed": float(sample["input_noise_spatial_lag1_observed"]),
        })
    array_hashes = {
        "input_lr": array_sha256(input_lr),
        "clean_hr": array_sha256(clean_hr),
        "condition_vectors": array_sha256(condition_vectors),
        "group_ids": array_sha256(np.asarray(ids, dtype=np.int64)),
    }
    return {
        "role": role,
        "group_ids": np.asarray(ids, dtype=np.int64),
        "input_lr": input_lr,
        "clean_hr": clean_hr,
        "condition_vectors": condition_vectors,
        "scene_types": scene_types,
        "conditions_per_group": conditions_per_group,
        "stress_stratum_counts": counts,
        "array_sha256": array_hashes,
    }


def _freeze_for_stage(stage_dir: Path, model: torch.nn.Module, *, source_hashes: Mapping[str, str]) -> dict[str, Any]:
    records = _audit_run_checkpoint(stage_dir, expected_source_hashes=source_hashes)
    freeze = _read_json(stage_dir / "checkpoint_freeze.json")
    load_phase_l_checkpoint(
        stage_dir / freeze["checkpoint"], model, strict=True,
        expected_config_sha256=freeze["config_sha256"],
    )
    return records[0]


def _load_model_bundle(root: Path, method_id: str, seed: int, *, device: torch.device,
                       source_hashes: Mapping[str, str], features: int, blocks: int) -> dict[str, Any]:
    run_dir = _run_dir_for(root, method_id, seed)
    if method_id.startswith("dnsr_"):
        denoiser, super_resolver = build_dn_sr_stages(features=features, blocks=blocks)
        stage1 = run_dir / "stage1_denoiser"
        stage2 = run_dir / "stage2_super_resolution"
        _freeze_for_stage(stage1, denoiser, source_hashes=source_hashes)
        _freeze_for_stage(stage2, super_resolver, source_hashes=source_hashes)
        denoiser.to(device).eval()
        super_resolver.to(device).eval()
        total1, trainable1 = parameter_counts(denoiser)
        total2, trainable2 = parameter_counts(super_resolver)
        return {"kind": "dnsr", "denoiser": denoiser, "super_resolver": super_resolver,
                "parameter_count": total1 + total2, "trainable_parameter_count": trainable1 + trainable2,
                "checkpoint_sha256": {"stage1": _sha256(stage1 / "checkpoints/best.pt"),
                                      "stage2": _sha256(stage2 / "checkpoints/best.pt")}}
    conditioned = method_id == "edsr_noisy_m8_conditioned"
    model = (
        build_phase_l_conditioned_model("EDSR-Joint", features=features, blocks=blocks)
        if conditioned else build_phase_l_model("EDSR-Joint", features=features, blocks=blocks)
    )
    _freeze_for_stage(run_dir, model, source_hashes=source_hashes)
    model.to(device).eval()
    total, trainable = parameter_counts(model)
    freeze = _read_json(run_dir / "checkpoint_freeze.json")
    return {"kind": "conditioned" if conditioned else "direct", "model": model,
            "parameter_count": total, "trainable_parameter_count": trainable,
            "checkpoint_sha256": {"best": freeze["checkpoint_sha256"]}}


def _predict_batch(bundle: Mapping[str, Any], inputs: torch.Tensor,
                   conditions: torch.Tensor | None = None) -> torch.Tensor:
    if bundle["kind"] == "dnsr":
        intermediate = bundle["denoiser"](inputs)
        prediction = bundle["super_resolver"](intermediate)
    elif bundle["kind"] == "conditioned":
        if conditions is None:
            raise ValueError("conditioned model缺少输入条件向量")
        prediction = bundle["model"](inputs, conditions)
    else:
        prediction = bundle["model"](inputs)
    prediction = getattr(prediction, "prediction", prediction)
    if not isinstance(prediction, torch.Tensor) or prediction.shape != (
        inputs.shape[0], 1, inputs.shape[-2] * 2, inputs.shape[-1] * 2
    ):
        raise ValueError("L6模型输出shape必须严格为输入×2单通道")
    if not torch.isfinite(prediction).all().item():
        raise FloatingPointError("L6评价预测含NaN/Inf")
    return prediction.float()


def _baseline_batch(inputs: torch.Tensor, looks: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    bicubic = F.interpolate(inputs, scale_factor=2, mode="bicubic", align_corners=False)
    lee = _lee_filter(inputs, looks=torch.as_tensor(looks, dtype=torch.float32, device=inputs.device))
    lee_bicubic = F.interpolate(lee, scale_factor=2, mode="bicubic", align_corners=False)
    return bicubic.float(), lee_bicubic.float()


def _metric_dict(prediction: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    return evaluate_restoration_metrics(prediction, target)


def _evaluate_baselines(
    data: Mapping[str, Any], *, batch_size: int, device: torch.device,
) -> tuple[dict[int, dict[str, float]], list[dict[str, Any]], list[dict[str, Any]]]:
    inputs_array = np.asarray(data["input_lr"], dtype=np.float32)
    targets_array = np.asarray(data["clean_hr"], dtype=np.float32)
    group_ids = np.asarray(data["group_ids"], dtype=np.int64)
    conditions = data["conditions_per_group"]
    result: dict[int, dict[str, float]] = {}
    rows: list[dict[str, Any]] = []
    costs: list[dict[str, Any]] = []
    method_elapsed = {"bicubic": 0.0, "lee_bicubic": 0.0}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(group_ids), batch_size):
            stop = min(start + batch_size, len(group_ids))
            inputs = torch.from_numpy(inputs_array[start:stop]).to(device)
            looks = [int(conditions[i]["looks"]) for i in range(start, stop)]
            method_started = time.perf_counter()
            bicubic = F.interpolate(inputs, scale_factor=2, mode="bicubic", align_corners=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            method_elapsed["bicubic"] += time.perf_counter() - method_started
            method_started = time.perf_counter()
            lee = _lee_filter(inputs, looks=torch.as_tensor(looks, dtype=torch.float32, device=device))
            lee_bicubic = F.interpolate(lee, scale_factor=2, mode="bicubic", align_corners=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            method_elapsed["lee_bicubic"] += time.perf_counter() - method_started
            outputs = (
                bicubic.cpu().numpy().astype(np.float32, copy=False),
                lee_bicubic.cpu().numpy().astype(np.float32, copy=False),
            )
            for offset, index in enumerate(range(start, stop)):
                group_id = int(group_ids[index])
                common = {
                    "cohort": data["role"], "group_id": group_id,
                    "scene_type": str(data["scene_types"][index]),
                    "stratum_id": str(conditions[index]["stratum_id"]),
                    "looks": int(conditions[index]["looks"]),
                    "psf_sigma": float(conditions[index]["psf_sigma"]),
                    "intensity_scale": float(conditions[index]["intensity_scale"]),
                    "input_noise_spatial_sigma": float(conditions[index]["input_noise_spatial_sigma"]),
                    "input_reference_noise_correlation": float(conditions[index]["input_reference_noise_correlation"]),
                    "reference_noise_correlation": float(conditions[index]["reference_noise_correlation"]),
                    "seed": 0, "test_set_accessed": False, "test_set_used": False,
                }
                metrics_by_name = {
                    "bicubic": _metric_dict(outputs[0][offset, 0], targets_array[index, 0]),
                    "lee_bicubic": _metric_dict(outputs[1][offset, 0], targets_array[index, 0]),
                }
                result[group_id] = {}
                for method_id, metrics in metrics_by_name.items():
                    rows.append({**common, "method_id": method_id, **metrics})
                    result[group_id].update({f"{method_id}_{key}": float(value)
                                             for key, value in metrics.items()
                                             if isinstance(value, (int, float, np.number)) and math.isfinite(float(value))})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_allocated = peak_reserved = None
    elapsed = time.perf_counter() - started
    for method_id in ("bicubic", "lee_bicubic"):
        elapsed = method_elapsed[method_id]
        costs.append({
            "method_id": method_id, "seed": 0, "cohort": data["role"],
            "group_count": len(group_ids), "inference_elapsed_s": elapsed,
            "evaluation_elapsed_s": time.perf_counter() - started,
            "inference_latency_ms_per_group": elapsed * 1000.0 / len(group_ids),
            "peak_memory_allocated_bytes": peak_allocated,
            "peak_memory_reserved_bytes": peak_reserved,
            "parameter_count": 0, "trainable_parameter_count": 0,
            "convolution_macs": {"coverage": "non-neural resize/filter baseline; MAC estimate omitted"},
            "checkpoint_sha256": {},
        })
    return result, rows, costs


def _evaluate_bundle(
    *, bundle: Mapping[str, Any], data: Mapping[str, Any], method_id: str, seed: int,
    batch_size: int, device: torch.device, sample_positions: Sequence[int],
    baseline_metrics_by_group: Mapping[int, Mapping[str, float]],
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray]:
    inputs_array = np.asarray(data["input_lr"], dtype=np.float32)
    targets_array = np.asarray(data["clean_hr"], dtype=np.float32)
    condition_array = np.asarray(data["condition_vectors"], dtype=np.float32)
    group_ids = np.asarray(data["group_ids"], dtype=np.int64)
    conditions_per_group = data["conditions_per_group"]
    scene_types = np.asarray(data["scene_types"])
    if len(set(group_ids.tolist())) != len(group_ids):
        raise ValueError("L6评价group IDs必须唯一")
    rows: list[dict[str, Any]] = []
    sample_outputs: dict[int, np.ndarray] = {}
    model = bundle.get("model")
    if model is not None:
        macs_model = model.backbone if bundle["kind"] == "conditioned" else model
        macs = estimate_convolution_macs(macs_model, input_shape=(1, 1, 64, 64))
        if bundle["kind"] == "conditioned":
            macs["coverage"] = "backbone Conv2d only; conditioner Linear operations omitted"
            macs["total_model_macs_claimed"] = False
    else:
        macs1 = estimate_convolution_macs(bundle["denoiser"], input_shape=(1, 1, 64, 64))
        macs2 = estimate_convolution_macs(bundle["super_resolver"], input_shape=(1, 1, 64, 64))
        macs = {"convolution_macs": macs1["convolution_macs"] + macs2["convolution_macs"],
                "conv_calls_per_forward": macs1["conv_calls_per_forward"] + macs2["conv_calls_per_forward"],
                "coverage": "both stages; all Conv2d operations", "total_model_macs_claimed": False}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    inference_elapsed = 0.0
    with torch.inference_mode():
        for start in range(0, len(group_ids), batch_size):
            stop = min(start + batch_size, len(group_ids))
            inputs = torch.from_numpy(inputs_array[start:stop]).to(device)
            conditions = torch.from_numpy(condition_array[start:stop]).to(device)
            looks = [int(conditions_per_group[i]["looks"]) for i in range(start, stop)]
            forward_started = time.perf_counter()
            predictions = _predict_batch(
                bundle, inputs, conditions if bundle["kind"] == "conditioned" else None
            ).cpu().numpy().astype(np.float32, copy=False)
            inference_elapsed += time.perf_counter() - forward_started
            for offset, index in enumerate(range(start, stop)):
                target = targets_array[index, 0]
                condition = conditions_per_group[index]
                metrics = _metric_dict(predictions[offset, 0], target)
                baseline_metrics = baseline_metrics_by_group[int(group_ids[index])]
                row = {
                    "method_id": method_id, "seed": int(seed), "cohort": data["role"],
                    "group_id": int(group_ids[index]), "scene_type": str(scene_types[index]),
                    "stratum_id": str(condition["stratum_id"]),
                    "looks": int(condition["looks"]), "psf_sigma": float(condition["psf_sigma"]),
                    "intensity_scale": float(condition["intensity_scale"]),
                    "input_noise_spatial_sigma": float(condition["input_noise_spatial_sigma"]),
                    "input_reference_noise_correlation": float(condition["input_reference_noise_correlation"]),
                    "reference_noise_correlation": float(condition["reference_noise_correlation"]),
                    **metrics,
                    **baseline_metrics,
                    "test_set_accessed": False, "test_set_used": False,
                }
                rows.append(row)
                if index in sample_positions:
                    sample_outputs[int(group_ids[index])] = predictions[offset].copy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
    else:
        peak_allocated, peak_reserved = None, None
    elapsed = time.perf_counter() - started
    runtime = {
        "method_id": method_id, "seed": int(seed), "cohort": data["role"],
        "group_count": len(group_ids), "inference_elapsed_s": inference_elapsed,
        "evaluation_elapsed_s": elapsed,
        "inference_latency_ms_per_group": inference_elapsed * 1000.0 / len(group_ids),
        "peak_memory_allocated_bytes": peak_allocated,
        "peak_memory_reserved_bytes": peak_reserved,
        "parameter_count": int(bundle["parameter_count"]),
        "trainable_parameter_count": int(bundle["trainable_parameter_count"]),
        "convolution_macs": macs,
        "checkpoint_sha256": dict(bundle["checkpoint_sha256"]),
    }
    samples = (
        np.stack([sample_outputs[int(group_ids[index])] for index in sample_positions])
        if sample_positions else np.empty((0, 1, 128, 128), dtype=np.float32)
    )
    return rows, runtime, samples


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝写空CSV：{path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _save_cohort_bank(output: Path, bank: Mapping[str, Any]) -> dict[str, Any]:
    role = str(bank["role"])
    path = output / f"sealed_{role}_inputs.npz"
    metadata_path = output / f"sealed_{role}_manifest.json"
    arrays = {
        "group_ids": np.asarray(bank["group_ids"], dtype=np.int64),
        "input_lr": np.asarray(bank["input_lr"], dtype=np.float32),
        "clean_hr": np.asarray(bank["clean_hr"], dtype=np.float32),
        "condition_vectors": np.asarray(bank["condition_vectors"], dtype=np.float32),
        "scene_types": np.asarray(bank["scene_types"], dtype="U40"),
    }
    expected_hashes = {key: array_sha256(value) for key, value in arrays.items()}
    metadata = {
        "role": role, "protocol_sha256": _sha256(PROTOCOL_PATH),
        "array_sha256": expected_hashes, "group_count": len(arrays["group_ids"]),
        "conditions_per_group": bank["conditions_per_group"],
        "stress_stratum_counts": bank.get("stress_stratum_counts"),
        "test_set_accessed": False, "test_set_used": False,
    }
    if metadata_path.exists() and not path.exists():
        raise ValueError(f"sealed {role} manifest存在但NPZ缺失，保留失败证据")
    if path.exists() and not metadata_path.exists():
        with np.load(path, allow_pickle=False) as archive:
            loaded = {key: archive[key] for key in arrays}
        hashes = {key: array_sha256(value) for key, value in loaded.items()}
        if hashes != expected_hashes:
            raise ValueError(f"sealed {role}部分NPZ与确定性重建数据不一致")
        metadata["input_npz_sha256"] = _sha256(path)
        _write_json(metadata_path, metadata)
        return metadata
    if path.exists() and metadata_path.exists():
        saved = _read_json(metadata_path)
        if saved.get("protocol_sha256") != metadata["protocol_sha256"] or saved.get("role") != role:
            raise ValueError(f"sealed {role} protocol/role不匹配")
        if saved.get("input_npz_sha256") != _sha256(path):
            raise ValueError(f"sealed {role} NPZ hash与manifest不匹配")
        with np.load(path, allow_pickle=False) as archive:
            loaded = {key: archive[key] for key in arrays}
        hashes = {key: array_sha256(value) for key, value in loaded.items()}
        if hashes != saved.get("array_sha256") or hashes != expected_hashes:
            raise ValueError(f"sealed {role} arrays hash不匹配")
        if saved.get("conditions_per_group") != metadata["conditions_per_group"]:
            raise ValueError(f"sealed {role} condition manifest不匹配")
        return saved
    _write_npz(path, arrays)
    metadata["input_npz_sha256"] = _sha256(path)
    _write_json(metadata_path, metadata)
    return metadata


def _load_cohort_bank(output: Path, role: str) -> dict[str, Any]:
    path = output / f"sealed_{role}_inputs.npz"
    metadata_path = output / f"sealed_{role}_manifest.json"
    metadata = _read_json(metadata_path)
    if metadata.get("input_npz_sha256") != _sha256(path) or metadata.get("role") != role:
        raise ValueError(f"sealed {role}持久化输入hash/role异常")
    if metadata.get("protocol_sha256") != _sha256(PROTOCOL_PATH):
        raise ValueError(f"sealed {role}输入协议hash变化")
    if any(metadata.get(key) is not False for key in ("test_set_accessed", "test_set_used")):
        raise ValueError(f"sealed {role} test flags异常")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in ("group_ids", "input_lr", "clean_hr", "condition_vectors", "scene_types")}
    hashes = {key: array_sha256(value) for key, value in arrays.items()}
    if hashes != metadata.get("array_sha256"):
        raise ValueError(f"sealed {role}持久化array hash异常")
    if len(arrays["group_ids"]) != int(metadata["group_count"]):
        raise ValueError(f"sealed {role} group count异常")
    count = len(arrays["group_ids"])
    if len(set(arrays["group_ids"].tolist())) != count:
        raise ValueError(f"sealed {role} group IDs重复")
    if arrays["input_lr"].shape != (count, 1, 64, 64) or arrays["clean_hr"].shape != (count, 1, 128, 128):
        raise ValueError(f"sealed {role} SAR/target shape错误")
    if arrays["condition_vectors"].shape != (count, 8) or arrays["scene_types"].shape != (count,):
        raise ValueError(f"sealed {role} metadata array shape错误")
    if any(not np.isfinite(arrays[key]).all() for key in ("input_lr", "clean_hr", "condition_vectors")):
        raise ValueError(f"sealed {role} input/target/condition含NaN或Inf")
    if float(arrays["clean_hr"].min()) < 0.0 or float(arrays["clean_hr"].max()) > 1.0:
        raise ValueError(f"sealed {role} clean target越出固定[0,1]域")
    return {
        "role": role, **arrays,
        "conditions_per_group": metadata["conditions_per_group"],
        "stress_stratum_counts": metadata.get("stress_stratum_counts"),
        "array_sha256": hashes,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _validate_partial_bundle(output: Path, method_id: str, seed: int, cohort: Mapping[str, Any],
                             checkpoint_hashes: Mapping[str, str], *,
                             sample_group_ids: Sequence[int]) -> tuple[list[dict[str, str]], dict[str, Any], np.ndarray | None]:
    key = f"{method_id}_s{seed}_{cohort['role']}"
    partial_dir = output / "partial"
    csv_path = partial_dir / f"{key}.csv"
    runtime_path = partial_dir / f"{key}.runtime.json"
    manifest_path = partial_dir / f"{key}.manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("metrics_sha256") != _sha256(csv_path) or manifest.get("runtime_sha256") != _sha256(runtime_path):
        raise ValueError(f"L6 partial result hash不匹配：{key}")
    if any(manifest.get(flag) is not False for flag in ("test_set_accessed", "test_set_used")):
        raise ValueError(f"L6 partial test flags异常：{key}")
    if manifest.get("cohort_input_sha256") != cohort["array_sha256"] or manifest.get("checkpoint_sha256") != dict(checkpoint_hashes):
        raise ValueError(f"L6 partial输入/checkpoint绑定变化：{key}")
    rows = _read_csv(csv_path)
    expected_ids = set(int(x) for x in cohort["group_ids"])
    if len(rows) != len(expected_ids) or {int(row["group_id"]) for row in rows} != expected_ids:
        raise ValueError(f"L6 partial逐组覆盖不完整：{key}")
    if any(row.get("method_id") != method_id or int(row["seed"]) != seed or row.get("cohort") != cohort["role"] for row in rows):
        raise ValueError(f"L6 partial method/seed/cohort不匹配：{key}")
    runtime = _read_json(runtime_path)
    sample_array = None
    if cohort["role"] == "evaluation":
        sample_path = partial_dir / f"{key}.samples.npz"
        if manifest.get("samples_sha256") != _sha256(sample_path):
            raise ValueError(f"L6 partial qualitative预测hash不匹配：{key}")
        with np.load(sample_path, allow_pickle=False) as archive:
            saved_ids = archive["group_ids"].astype(np.int64, copy=False)
            sample_array = archive["prediction"].astype(np.float32, copy=False)
        if saved_ids.tolist() != [int(x) for x in sample_group_ids] or sample_array.shape != (len(sample_group_ids), 1, 128, 128):
            raise ValueError(f"L6 partial qualitative样本ID/shape异常：{key}")
    return rows, runtime, sample_array


def _write_partial_bundle(output: Path, method_id: str, seed: int, cohort: Mapping[str, Any],
                          rows: Sequence[Mapping[str, Any]], runtime: Mapping[str, Any],
                          sample_predictions: np.ndarray | None,
                          sample_group_ids: Sequence[int]) -> str:
    key = f"{method_id}_s{seed}_{cohort['role']}"
    partial_dir = output / "partial"
    partial_dir.mkdir(exist_ok=True)
    csv_path = partial_dir / f"{key}.csv"
    runtime_path = partial_dir / f"{key}.runtime.json"
    manifest_path = partial_dir / f"{key}.manifest.json"
    sample_path = partial_dir / f"{key}.samples.npz"
    _write_csv(csv_path, rows)
    _write_json(runtime_path, dict(runtime))
    sample_hash = None
    if cohort["role"] == "evaluation":
        if sample_predictions is None:
            raise ValueError(f"evaluation partial缺少qualitative prediction：{key}")
        if sample_predictions.shape != (len(sample_group_ids), 1, 128, 128):
            raise ValueError(f"evaluation partial qualitative prediction shape异常：{key}")
        _write_npz(sample_path, {
            "group_ids": np.asarray(sample_group_ids, dtype=np.int64),
            "prediction": np.asarray(sample_predictions, dtype=np.float32),
        })
        sample_hash = _sha256(sample_path)
    elif sample_predictions is not None:
        raise ValueError(f"stress partial不应保存qualitative prediction：{key}")
    partial_manifest = {
        "method_id": method_id, "seed": int(seed), "cohort": cohort["role"],
        "cohort_input_sha256": dict(cohort["array_sha256"]),
        "checkpoint_sha256": dict(runtime["checkpoint_sha256"]),
        "metrics_sha256": _sha256(csv_path), "runtime_sha256": _sha256(runtime_path),
        "samples_sha256": sample_hash, "group_count": len(rows),
        "test_set_accessed": False, "test_set_used": False,
    }
    _write_json(manifest_path, partial_manifest)
    return key


def evaluate_l6_formal(*, training_dir: str | Path = OUTPUT_DIR, device: str = "cuda",
                       batch_size: int = 64, resume: bool = False) -> dict[str, Any]:
    root = Path(training_dir)
    protocol = validate_protocol()
    manifest_path = root / "training_manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("status") != "checkpoints_frozen":
        raise ValueError("L6 evaluation要求全部方法与seed的checkpoint已冻结")
    output = root / "evaluation_l6_once"
    if any(manifest.get(key) is not False for key in (
        "evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used"
    )):
        status_path = output / "evaluation_status.json"
        finalized_state = _read_json(status_path) if resume and status_path.is_file() else {}
        if not (
            finalized_state.get("status") == "evaluation_complete"
            and manifest.get("evaluation_accessed") is True
            and manifest.get("stress_accessed") is True
            and manifest.get("test_set_accessed") is False
            and manifest.get("test_set_used") is False
        ):
            raise ValueError("L6 training manifest sealed-role flags异常")
    source_hashes = _source_hashes()
    if manifest.get("source_sha256") != source_hashes:
        raise ValueError("L6 evaluation源码hash与训练freeze manifest不匹配")
    selection_path = root / "development_baseline_selection.json"
    selection = _read_json(selection_path)
    if manifest.get("development_baseline_selection_sha256") != _sha256(selection_path):
        raise ValueError("L6 development baseline选择未绑定至checkpoint freeze manifest")
    if selection.get("selected_method_id") not in ELIGIBLE_STRESS_BASELINES or any(
        selection.get(key) is not False for key in ("evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used")
    ):
        raise ValueError("L6 development baseline选择或sealed flags异常")
    _audit_all_checkpoints(root, manifest, source_hashes)
    if batch_size < 1:
        raise ValueError("L6 evaluation batch_size必须为正整数")
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("L6 evaluation请求CUDA但不可见")
    if output.exists():
        if not resume:
            raise FileExistsError("L6一次性evaluation目录已存在；中断续跑须显式传入resume")
        status = _read_json(output / "evaluation_status.json")
        if status.get("status") == "evaluation_complete":
            summary_path = output / "evaluation_summary.json"
            summary = _read_json(summary_path)
            if (status.get("evaluation_summary_sha256") != _sha256(summary_path)
                    or summary.get("test_set_accessed") is not False
                    or summary.get("test_set_used") is not False
                    or summary.get("per_group_metrics_sha256") != _sha256(output / "per_group_metrics.csv")):
                raise ValueError("L6已完成evaluation的终态hash/flags不一致")
            original_manifest_hash = status.get("training_manifest_sha256")
            current_manifest_hash = _sha256(manifest_path)
            if current_manifest_hash != original_manifest_hash:
                if (summary.get("training_manifest_sha256") != original_manifest_hash
                        or manifest.get("evaluation_accessed") is not True
                        or manifest.get("stress_accessed") is not True
                        or manifest.get("evaluation_summary_sha256") != _sha256(summary_path)):
                    raise ValueError("L6 evaluation终态与training freeze manifest不匹配")
                return summary
            # Recover the narrow crash window after evaluation_status became complete
            # but before the training manifest received the completed-access flags.
            manifest["evaluation_accessed"] = True
            manifest["stress_accessed"] = True
            manifest["evaluation_summary_sha256"] = _sha256(summary_path)
            _write_json(manifest_path, manifest)
            return summary
        expected_freeze_hash = status.get("training_manifest_sha256")
        if expected_freeze_hash != _sha256(manifest_path):
            raise ValueError("L6 training freeze manifest在evaluation恢复时变化")
        if status.get("protocol_sha256") != _sha256(PROTOCOL_PATH):
            raise ValueError("L6 protocol在evaluation恢复时变化")
        if status.get("development_baseline_selection_sha256") != _sha256(selection_path):
            raise ValueError("L6 baseline selection在evaluation恢复时变化")
        if status.get("test_set_accessed") is not False or status.get("test_set_used") is not False:
            raise ValueError("L6 evaluation resume test flags异常")
    else:
        if resume:
            raise FileNotFoundError(f"找不到可恢复的L6 evaluation目录：{output}")
        output.mkdir(parents=True, exist_ok=False)
        status = {
            "status": "sealed_access_started",
            "evaluation_accessed": True,
            "stress_accessed": True,
            "test_set_accessed": False,
            "test_set_used": False,
            "protocol_sha256": _sha256(PROTOCOL_PATH),
            "training_manifest_sha256": _sha256(manifest_path),
            "development_baseline_selection_sha256": _sha256(selection_path),
            "selected_same_supervision_stress_baseline": selection["selected_method_id"],
            "expected_method_count": len(METHOD_IDS),
            "paired_seed_count": len(protocol["training"]["paired_seeds"]),
            "completed_bundle_cohorts": {},
        }
        _write_json(output / "evaluation_status.json", status)

    # Persist each deterministic cohort immediately. If a later stage stops, resume uses
    # these exact, hash-checked tensors rather than reassigning any cohort condition.
    cohort_banks: dict[str, dict[str, Any]] = {}
    cohort_manifests: dict[str, dict[str, Any]] = {}
    for role in ("evaluation", "stress"):
        input_path = output / f"sealed_{role}_inputs.npz"
        manifest_role_path = output / f"sealed_{role}_manifest.json"
        if input_path.is_file() and manifest_role_path.is_file():
            cohort_banks[role] = _load_cohort_bank(output, role)
            cohort_manifests[role] = _read_json(manifest_role_path)
        else:
            built = build_evaluation_bank(role)
            cohort_manifests[role] = _save_cohort_bank(output, built)
            cohort_banks[role] = _load_cohort_bank(output, role)
        status[f"{role}_input_manifest_sha256"] = _sha256(manifest_role_path)
        _write_json(output / "evaluation_status.json", status)
    evaluation_bank = cohort_banks["evaluation"]
    stress_bank = cohort_banks["stress"]
    data_manifest = {
        "evaluation": cohort_manifests["evaluation"],
        "stress": cohort_manifests["stress"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "evaluation_accessed": True, "stress_accessed": True,
        "test_set_accessed": False, "test_set_used": False,
    }
    sealed_manifest_path = output / "sealed_input_manifest.json"
    if sealed_manifest_path.exists():
        if _read_json(sealed_manifest_path) != data_manifest:
            raise ValueError("sealed_input_manifest恢复内容不匹配")
    else:
        _write_json(sealed_manifest_path, data_manifest)
    eval_sample_positions: list[int] = []
    for scene_type in sorted(set(str(x) for x in evaluation_bank["scene_types"])):
        matches = np.flatnonzero(evaluation_bank["scene_types"] == scene_type)
        if len(matches):
            eval_sample_positions.append(int(matches[0]))
    if len(eval_sample_positions) != 8:
        raise ValueError("qualitative sample rule必须在evaluation中覆盖8个预登记scene type")
    qualitative_ids = [int(evaluation_bank["group_ids"][i]) for i in eval_sample_positions]
    all_rows: list[dict[str, Any]] = []
    cost_rows: list[dict[str, Any]] = []
    baseline_by_role: dict[str, dict[int, dict[str, float]]] = {}
    baseline_path = output / "baseline_per_group_metrics.csv"
    baseline_cost_path = output / "baseline_runtime_and_cost.json"
    if baseline_path.is_file() and baseline_cost_path.is_file():
        baseline_rows = _read_csv(baseline_path)
        baseline_costs = _read_json(baseline_cost_path)["rows"]
        expected_baseline_rows = 2 * (len(evaluation_bank["group_ids"]) + len(stress_bank["group_ids"]))
        if len(baseline_rows) != expected_baseline_rows:
            raise ValueError("baseline逐组评价行数不完整")
        expected_baseline_keys = {
            (str(bank["role"]), int(group_id), method_id)
            for bank in (evaluation_bank, stress_bank)
            for group_id in bank["group_ids"]
            for method_id in ("bicubic", "lee_bicubic")
        }
        actual_baseline_keys = {
            (row["cohort"], int(row["group_id"]), row["method_id"]) for row in baseline_rows
        }
        if actual_baseline_keys != expected_baseline_keys:
            raise ValueError("baseline逐组cohort/group/method覆盖不一致")
        if status.get("baseline_per_group_metrics_sha256") not in (None, _sha256(baseline_path)):
            raise ValueError("baseline逐组评价hash不匹配")
        baseline_runtime_manifest = _read_json(baseline_cost_path)
        if baseline_runtime_manifest.get("test_set_accessed") is not False or baseline_runtime_manifest.get("test_set_used") is not False:
            raise ValueError("baseline runtime test flags异常")
        if status.get("baseline_runtime_and_cost_sha256") not in (None, _sha256(baseline_cost_path)):
            raise ValueError("baseline runtime/cost hash不匹配")
        status["baseline_per_group_metrics_sha256"] = _sha256(baseline_path)
        status["baseline_runtime_and_cost_sha256"] = _sha256(baseline_cost_path)
        _write_json(output / "evaluation_status.json", status)
    else:
        baseline_rows = []
        baseline_costs = []
        for cohort_bank in (evaluation_bank, stress_bank):
            baseline_map, current_rows, current_costs = _evaluate_baselines(
                cohort_bank, batch_size=batch_size, device=device_obj,
            )
            baseline_by_role[str(cohort_bank["role"])] = baseline_map
            baseline_rows.extend(current_rows)
            baseline_costs.extend(current_costs)
        _write_csv(baseline_path, baseline_rows)
        _write_json(baseline_cost_path, {"rows": baseline_costs, "test_set_accessed": False, "test_set_used": False})
        status["baseline_per_group_metrics_sha256"] = _sha256(baseline_path)
        status["baseline_runtime_and_cost_sha256"] = _sha256(baseline_cost_path)
        _write_json(output / "evaluation_status.json", status)
    if not baseline_by_role:
        for role in ("evaluation", "stress"):
            baseline_by_role[role] = {}
        for row in baseline_rows:
            if row.get("method_id") not in {"bicubic", "lee_bicubic"}:
                continue
            target = baseline_by_role[str(row["cohort"])].setdefault(int(row["group_id"]), {})
            for field, value in row.items():
                if field in {"psnr_db", "ssim", "rmse", "mae", "radiometric_bias", "homogeneous_residual_std",
                             "edge_position_error_px", "edge_amplitude_mae", "edge_width_abs_error_px",
                             "edge_direction_alignment", "edge_missing_fraction", "spurious_edge_fraction",
                             "peak_region_mae", "peak_max_abs_error", "bright_integral_abs_error",
                             "bright_integral_relative_error", "false_bright_fraction"} and value not in (None, ""):
                    target[f"{row['method_id']}_{field}"] = float(value)
        if any(len(baseline_by_role[role]) != len(bank["group_ids"]) for role, bank in
               (("evaluation", evaluation_bank), ("stress", stress_bank))):
            raise ValueError("从baseline逐组CSV恢复baseline字段失败")
    cost_rows.extend(baseline_costs)
    predictions: dict[str, np.ndarray] = {}
    for method_id in METHOD_IDS:
        for seed in protocol["training"]["paired_seeds"]:
            run_key = f"{method_id}_s{seed}"
            run_dir = _run_dir_for(root, method_id, int(seed))
            if method_id.startswith("dnsr_"):
                checkpoint_hashes = {
                    "stage1": _sha256(run_dir / "stage1_denoiser/checkpoints/best.pt"),
                    "stage2": _sha256(run_dir / "stage2_super_resolution/checkpoints/best.pt"),
                }
            else:
                checkpoint_hashes = {"best": _sha256(run_dir / "checkpoints/best.pt")}
            missing_roles = []
            for cohort_bank in (evaluation_bank, stress_bank):
                partial_manifest = output / "partial" / f"{method_id}_s{seed}_{cohort_bank['role']}.manifest.json"
                if partial_manifest.is_file():
                    partial_rows, partial_cost, sample_array = _validate_partial_bundle(
                        output, method_id, int(seed), cohort_bank, checkpoint_hashes,
                        sample_group_ids=qualitative_ids,
                    )
                    all_rows.extend(partial_rows)
                    cost_rows.append(partial_cost)
                    if cohort_bank["role"] == "evaluation":
                        predictions[f"{method_id}_s{seed}"] = sample_array
                    status.setdefault("completed_bundle_cohorts", {})[f"{run_key}:{cohort_bank['role']}"] = _sha256(partial_manifest)
                else:
                    missing_roles.append(cohort_bank["role"])
            if not missing_roles:
                continue
            bundle = _load_model_bundle(
                root, method_id, int(seed), device=device_obj, source_hashes=source_hashes,
                features=int(protocol["training"]["architecture"]["features"]),
                blocks=int(protocol["training"]["architecture"]["residual_blocks"]),
            )
            for cohort_bank in (evaluation_bank, stress_bank):
                if cohort_bank["role"] not in missing_roles:
                    continue
                rows, runtime, samples = _evaluate_bundle(
                    bundle=bundle, data=cohort_bank, method_id=method_id, seed=int(seed),
                    batch_size=batch_size, device=device_obj,
                    sample_positions=eval_sample_positions if cohort_bank["role"] == "evaluation" else (),
                    baseline_metrics_by_group=baseline_by_role[str(cohort_bank["role"])],
                )
                key = _write_partial_bundle(
                    output, method_id, int(seed), cohort_bank, rows, runtime,
                    samples if cohort_bank["role"] == "evaluation" else None,
                    qualitative_ids if cohort_bank["role"] == "evaluation" else (),
                )
                partial_manifest = output / "partial" / f"{key}.manifest.json"
                status.setdefault("completed_bundle_cohorts", {})[f"{run_key}:{cohort_bank['role']}"] = _sha256(partial_manifest)
                _write_json(output / "evaluation_status.json", status)
                all_rows.extend(rows)
                cost_rows.append(runtime)
                if cohort_bank["role"] == "evaluation":
                    predictions[f"{method_id}_s{seed}"] = samples
            del bundle
            if device_obj.type == "cuda":
                torch.cuda.empty_cache()
    _write_csv(output / "per_group_metrics.csv", all_rows)
    _write_csv(output / "baseline_per_group_metrics.csv", baseline_rows)
    _write_csv(output / "runtime_and_cost.csv", cost_rows)
    qualitative_ids = [int(evaluation_bank["group_ids"][i]) for i in eval_sample_positions]
    sample_arrays: dict[str, Any] = {
        "group_ids": np.asarray(qualitative_ids, dtype=np.int64),
        "scene_types": evaluation_bank["scene_types"][eval_sample_positions],
        "input_lr": evaluation_bank["input_lr"][eval_sample_positions],
        "clean_hr": evaluation_bank["clean_hr"][eval_sample_positions],
    }
    sample_arrays.update(predictions)
    sample_path = output / "qualitative_predictions.npz"
    _write_npz(sample_path, sample_arrays)
    _write_json(output / "qualitative_manifest.json", {
        "rule": protocol["qualitative_samples"]["rule"],
        "group_ids": qualitative_ids,
        "scene_types": [str(evaluation_bank["scene_types"][i]) for i in eval_sample_positions],
        "prediction_keys": sorted(predictions),
        "npz_sha256": _sha256(sample_path),
        "test_set_accessed": False, "test_set_used": False,
    })
    summary = {
        "status": "evaluation_complete",
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "training_manifest_sha256": _sha256(manifest_path),
        "development_baseline_selection_sha256": _sha256(selection_path),
        "selected_same_supervision_stress_baseline": selection["selected_method_id"],
        "sealed_input_manifest_sha256": _sha256(output / "sealed_input_manifest.json"),
        "per_group_metrics_sha256": _sha256(output / "per_group_metrics.csv"),
        "baseline_per_group_metrics_sha256": _sha256(output / "baseline_per_group_metrics.csv"),
        "runtime_and_cost_sha256": _sha256(output / "runtime_and_cost.csv"),
        "qualitative_manifest_sha256": _sha256(output / "qualitative_manifest.json"),
        "evaluation_group_count": len(evaluation_bank["group_ids"]),
        "stress_group_count": len(stress_bank["group_ids"]),
        "method_count": len(METHOD_IDS),
        "paired_seed_count": len(protocol["training"]["paired_seeds"]),
        "test_set_accessed": False, "test_set_used": False,
    }
    _write_json(output / "evaluation_summary.json", summary)
    status.update({
        "status": "evaluation_complete",
        "per_group_metrics_sha256": summary["per_group_metrics_sha256"],
        "evaluation_summary_sha256": _sha256(output / "evaluation_summary.json"),
        "test_set_accessed": False, "test_set_used": False,
    })
    _write_json(output / "evaluation_status.json", status)
    manifest["evaluation_accessed"] = True
    manifest["stress_accessed"] = True
    manifest["evaluation_summary_sha256"] = _sha256(output / "evaluation_summary.json")
    _write_json(manifest_path, manifest)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train", help="执行冻结L6三seed正式训练")
    train_parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--updates", type=int, default=20_000)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--features", type=int, default=32)
    train_parser.add_argument("--blocks", type=int, default=8)
    train_parser.add_argument("--no-amp", action="store_true")
    train_parser.add_argument("--resume", action="store_true")
    evaluate_parser = subparsers.add_parser("evaluate", help="冻结后一次性读取evaluation与stress")
    evaluate_parser.add_argument("--training-dir", type=Path, default=OUTPUT_DIR)
    evaluate_parser.add_argument("--device", default="cuda")
    evaluate_parser.add_argument("--batch-size", type=int, default=64)
    evaluate_parser.add_argument("--resume", action="store_true", help="从已哈希的sealed cohort/partial结果继续同一次评价")
    args = parser.parse_args()
    if args.command == "train":
        result = train_l6_formal(
            output_dir=args.output_dir, device=args.device, batch_size=args.batch_size,
            updates=args.updates, learning_rate=args.learning_rate, features=args.features,
            blocks=args.blocks, use_amp=not args.no_amp, resume=args.resume,
        )
        print("L6 checkpoint矩阵已冻结：" + json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        try:
            result = evaluate_l6_formal(
                training_dir=args.training_dir, device=args.device, batch_size=args.batch_size,
                resume=args.resume,
            )
        except Exception as error:
            status_path = args.training_dir / "evaluation_l6_once/evaluation_status.json"
            if status_path.is_file():
                status = _read_json(status_path)
                if status.get("status") != "evaluation_complete":
                    status["status"] = "evaluation_failed_resumable"
                    status["last_failure"] = {
                        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "exception_type": type(error).__name__, "message": str(error),
                    }
                    _write_json(status_path, status)
            raise
        print("L6 evaluation与stress一次性评价完成：" + json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
