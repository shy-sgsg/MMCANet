"""Phase L L4 v3单因素筛选后的组合训练与一次性evaluation_l4确认。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage

from scripts.phase_l_data import (
    HR_SIZE,
    LR_SIZE,
    SCALE,
    _normal_to_gamma,
    derive_seed,
    make_phase_l_group,
    phase_l_group_ids,
)
from scripts.phase_l_l4_screen_v3 import (
    CONDITIONABLE_FACTORS,
    FACTOR_LEVELS,
    INPUT_FACTORS,
    NOMINAL,
    PROTOCOL_PATH,
    REFERENCE_COUNT,
    REFERENCE_LOOKS,
    _condition_vector,
    _metric_rows,
    _observed_noise_correlations,
    _rrns_target_and_mask,
    _sha256_file,
    _write_json,
    _write_metrics_csv,
    build_l4_bank,
)
from scripts.phase_l_metrics import evaluate_restoration_metrics, make_homogeneous_mask
from scripts.phase_l_models import build_phase_l_conditioned_model, build_phase_l_model
from scripts.phase_l_runner import _stage_training, array_sha256
from scripts.phase_l_training import freeze_phase_l_checkpoint, load_phase_l_checkpoint


ROOT = Path(__file__).resolve().parents[1]
AMENDMENT_PATH = ROOT / "protocols/phase_l/phase_l_l4_combination_amendment_v3a.json"
SCREEN_PROTOCOL_ID = "phase-l-l4-single-factor-and-combination-v3"
METHODS = ("fixed", "random", "conditioned", "rrns")
BOOTSTRAP_REPLICATES = 2_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_selected_factors(selected_factors: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if not 1 <= len(selected_factors) <= 2:
        raise ValueError("L4组合确认必须选1至2个development筛选因素")
    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for item in selected_factors:
        factor = str(item.get("factor", ""))
        if factor not in FACTOR_LEVELS or factor in names:
            raise ValueError(f"L4组合因素未知或重复：{factor}")
        level = item.get("level")
        if factor == "looks":
            if isinstance(level, bool) or int(level) != float(level) or int(level) not in FACTOR_LEVELS[factor]:
                raise ValueError("looks组合level不在冻结协议中")
            level = int(level)
        else:
            level = float(level)
            if not math.isfinite(level) or not any(math.isclose(level, float(x), abs_tol=1e-9)
                                                   for x in FACTOR_LEVELS[factor]):
                raise ValueError(f"{factor}组合level不在冻结协议中")
        expected_side = "input" if factor in INPUT_FACTORS else "reference_supervision"
        if item.get("side") != expected_side:
            raise ValueError(f"{factor}因素side与冻结protocol不一致")
        normalized.append({
            "factor": factor,
            "side": expected_side,
            "level": level,
            "qualifies_for_combination": bool(item.get("qualifies_for_combination", False)),
        })
        names.add(factor)
    selected = {item["factor"]: float(item["level"]) for item in normalized}
    if "input_reference_noise_correlation" in selected:
        rho = selected["input_reference_noise_correlation"]
        rho_pair = selected.get("reference_noise_correlation", 0.36)
        if rho * rho > rho_pair + 1e-12:
            raise ValueError("所选输入—参考和参考间噪声相关level不满足协方差可行条件")
    return normalized


def balanced_joint_factor_values(
    role: str,
    factors: Sequence[str],
    *,
    seed: int,
    group_ids: Sequence[int] | None = None,
) -> list[dict[str, float | int]]:
    ids = tuple(int(x) for x in (phase_l_group_ids(role) if group_ids is None else group_ids))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("group_ids必须非空且不重复")
    if any(f not in FACTOR_LEVELS for f in factors) or len(set(factors)) != len(factors):
        raise ValueError("组合分配factor必须有效且不重复")
    allowed_ids = set(phase_l_group_ids(role))
    if any(group_id not in allowed_ids for group_id in ids):
        raise ValueError(f"group_ids必须全部属于{role}")
    if not factors:
        return [{} for _ in ids]

    combinations = list(itertools.product(*(FACTOR_LEVELS[factor] for factor in factors)))
    feasible: list[tuple[float | int, ...]] = []
    for values in combinations:
        mapping = {factor: float(value) for factor, value in zip(factors, values)}
        rho = mapping.get("input_reference_noise_correlation")
        rho_pair = mapping.get(
            "reference_noise_correlation",
            0.36 if rho is not None else 0.0,
        )
        if rho is None or rho * rho <= rho_pair + 1e-12:
            feasible.append(values)
    if not feasible:
        raise ValueError("所选factor level不存在满足噪声协方差约束的联合训练条件")
    repeats = (len(ids) + len(feasible) - 1) // len(feasible)
    assignments = (feasible * repeats)[: len(ids)]
    rng = np.random.default_rng(derive_seed(f"phase-l:l4-v3a:joint-assignment:{role}:{seed}:{','.join(factors)}"))
    rng.shuffle(assignments)
    return [
        {
            factor: int(value) if factor == "looks" else float(value)
            for factor, value in zip(factors, assignment)
        }
        for assignment in assignments
    ]


def _correlated_reference_noise(
    reference_scenes: np.ndarray,
    *,
    group_id: int,
    input_noise_spatial_sigma: float,
    input_reference_noise_correlation: float,
    reference_noise_correlation: float,
) -> tuple[np.ndarray, np.ndarray]:
    """以固定4-look参考Gamma边缘分布生成可行的Gaussian-copula相关噪声。"""
    shared_lr = np.random.default_rng(
        derive_seed(f"phase-l:noise:v1:{group_id}:input-shared")
    ).standard_normal((LR_SIZE, LR_SIZE)).astype(np.float64)
    if input_noise_spatial_sigma > 0.0:
        shared_lr = ndimage.gaussian_filter(
            shared_lr, sigma=float(input_noise_spatial_sigma), mode="reflect"
        )
        shared_lr = (shared_lr - shared_lr.mean()) / max(float(shared_lr.std()), 1e-12)
    shared_hr = np.repeat(np.repeat(shared_lr, SCALE, axis=0), SCALE, axis=1)
    common_hr = np.random.default_rng(
        derive_seed(f"phase-l:noise:v2:{group_id}:reference-common")
    ).standard_normal((HR_SIZE, HR_SIZE))
    common_weight = math.sqrt(max(
        0.0,
        reference_noise_correlation - input_reference_noise_correlation**2,
    ))
    private_weight = math.sqrt(max(0.0, 1.0 - reference_noise_correlation))
    multipliers = []
    noisy = []
    for reference_index, scene in enumerate(reference_scenes):
        private_hr = np.random.default_rng(
            derive_seed(f"phase-l:noise:v1:{group_id}:reference:{reference_index}")
        ).standard_normal((HR_SIZE, HR_SIZE))
        latent = (
            input_reference_noise_correlation * shared_hr
            + common_weight * common_hr
            + private_weight * private_hr
        )
        multiplier = _normal_to_gamma(latent, REFERENCE_LOOKS)
        multipliers.append(multiplier)
        noisy.append(scene * multiplier)
    return np.stack(noisy).astype(np.float32), np.stack(multipliers).astype(np.float32)


def build_l4_combined_bank(
    role: str,
    *,
    factors: Sequence[str] = (),
    factor_values_by_group: Sequence[Mapping[str, float | int]] | None = None,
    condition_factors: Sequence[str] = (),
    group_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """构造多因素组合数据；评价端只传入input侧因素，避免改变clean目标。"""
    ids = tuple(int(x) for x in (phase_l_group_ids(role) if group_ids is None else group_ids))
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("group_ids必须非空且不重复")
    if any(group_id not in phase_l_group_ids(role) for group_id in ids):
        raise ValueError(f"group_ids必须全部属于{role}")
    if len(set(factors)) != len(factors) or any(factor not in FACTOR_LEVELS for factor in factors):
        raise ValueError("factors必须有效且不重复")
    if any(factor not in factors or factor not in INPUT_FACTORS for factor in condition_factors):
        raise ValueError("condition_factors只能包含所选input factors")
    if factor_values_by_group is None:
        assignments = [{factor: NOMINAL[factor] for factor in factors} for _ in ids]
    else:
        if len(factor_values_by_group) != len(ids):
            raise ValueError("factor_values_by_group长度必须与group_ids相同")
        assignments = []
        for row in factor_values_by_group:
            if set(row) != set(factors):
                raise ValueError("每个group的factor assignment必须与factors完全一致")
            assignments.append(dict(row))

    n = len(ids)
    input_lr = np.empty((n, 1, LR_SIZE, LR_SIZE), dtype=np.float32)
    clean_hr = np.empty((n, 1, HR_SIZE, HR_SIZE), dtype=np.float32)
    reference_hr_clean = np.empty((n, REFERENCE_COUNT, 1, HR_SIZE, HR_SIZE), dtype=np.float32)
    noisy_reference_hr = np.empty_like(reference_hr_clean)
    condition_vectors = np.zeros((n, 8), dtype=np.float32)
    condition_rows: list[dict[str, Any]] = []
    scene_types: list[str] = []
    input_reference_observed: list[float] = []
    reference_pair_observed: list[float] = []
    input_spatial_observed: list[float] = []

    for position, (group_id, assignment) in enumerate(zip(ids, assignments)):
        values: dict[str, float | int] = {}
        for factor, value in assignment.items():
            if factor == "looks":
                numeric = float(value)
                if numeric not in FACTOR_LEVELS[factor]:
                    raise ValueError("looks assignment无效")
                values[factor] = int(numeric)
            else:
                numeric = float(value)
                if not math.isfinite(numeric) or not any(
                    math.isclose(numeric, float(level), abs_tol=1e-9)
                    for level in FACTOR_LEVELS[factor]
                ):
                    raise ValueError(f"{factor} assignment无效")
                values[factor] = numeric

        input_rho = float(values.get("input_reference_noise_correlation", 0.0))
        reference_pair_rho = float(values.get(
            "reference_noise_correlation",
            0.36 if "input_reference_noise_correlation" in values else 0.0,
        ))
        if input_rho * input_rho > reference_pair_rho + 1e-12:
            raise ValueError("组合噪声相关超出可行协方差范围")
        looks = int(values.get("looks", NOMINAL["looks"]))
        psf_sigma = float(values.get("psf_sigma", NOMINAL["psf_sigma"]))
        intensity_scale = float(values.get("intensity_scale", NOMINAL["intensity_scale"]))
        spatial_sigma = float(values.get(
            "input_noise_spatial_sigma", NOMINAL["input_noise_spatial_sigma"]
        ))
        shift_px = float(values.get("shift_px", NOMINAL["shift_px"]))
        local_change = float(values.get("local_change_fraction", NOMINAL["local_change_fraction"]))
        sample = make_phase_l_group(
            group_id,
            looks=looks,
            reference_count=REFERENCE_COUNT,
            psf_sigma=psf_sigma,
            intensity_scale=1.0,
            input_noise_spatial_sigma=spatial_sigma,
            input_reference_noise_correlation=input_rho,
            reference_noise_correlation=reference_pair_rho,
            shift_px=shift_px,
            local_change_fraction=local_change,
        )
        noisy_refs, multipliers = _correlated_reference_noise(
            sample["reference_hr_clean"],
            group_id=group_id,
            input_noise_spatial_sigma=spatial_sigma,
            input_reference_noise_correlation=input_rho,
            reference_noise_correlation=reference_pair_rho,
        )
        scaled_input = sample["input_lr"] * np.float32(intensity_scale)
        input_lr[position, 0] = scaled_input
        clean_hr[position, 0] = sample["clean_hr"]
        reference_hr_clean[position, :, 0] = sample["reference_hr_clean"]
        noisy_reference_hr[position, :, 0] = noisy_refs
        for factor in condition_factors:
            condition_vectors[position] += _condition_vector(
                factor, values.get(factor, NOMINAL[factor])
            )
        observed_rho, observed_pair = _observed_noise_correlations(
            sample["input_noise_multiplier_lr"], multipliers
        )
        input_reference_observed.append(observed_rho)
        reference_pair_observed.append(observed_pair)
        input_spatial_observed.append(float(sample["input_noise_spatial_lag1_observed"]))
        scene_types.append(str(sample["scene_type"]))
        condition_rows.append({
            "group_id": group_id,
            "factor_values": {factor: values[factor] for factor in factors},
            "input_looks": looks,
            "reference_looks": REFERENCE_LOOKS,
            "psf_sigma": psf_sigma,
            "input_intensity_scale": intensity_scale,
            "input_noise_spatial_sigma": spatial_sigma,
            "input_reference_noise_correlation_requested": input_rho,
            "reference_noise_correlation_requested": reference_pair_rho,
            "input_reference_noise_correlation_observed": observed_rho,
            "reference_noise_correlation_observed": observed_pair,
            "input_noise_spatial_lag1_observed": float(sample["input_noise_spatial_lag1_observed"]),
            "shift_px": shift_px,
            "local_change_fraction": local_change,
        })

    arrays = {
        "input_lr": input_lr,
        "clean_hr": clean_hr,
        "reference_hr_clean": reference_hr_clean,
        "noisy_reference_hr": noisy_reference_hr,
        "condition_vectors": condition_vectors,
        "group_ids": np.asarray(ids, dtype=np.int64),
    }
    hashes = {name: array_sha256(value) for name, value in arrays.items()}
    return {
        "role": role,
        "factors": list(factors),
        "factor_values_by_group": [
            {factor: values[factor] for factor in factors} for values in assignments
        ],
        "conditions_per_group": condition_rows,
        "scene_types": np.asarray(scene_types, dtype="U40"),
        "input_reference_noise_correlation_observed": np.asarray(input_reference_observed, dtype=np.float32),
        "reference_noise_correlation_observed": np.asarray(reference_pair_observed, dtype=np.float32),
        "input_noise_spatial_lag1_observed": np.asarray(input_spatial_observed, dtype=np.float32),
        "array_sha256": hashes,
        **arrays,
    }


def _balanced_counts(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for row in values:
        key = json.dumps(row, sort_keys=True, separators=(",", ":"))
        counts[key] = counts.get(key, 0) + 1
    return [{"assignment": json.loads(key), "group_count": count}
            for key, count in sorted(counts.items())]


def _training_arm(
    *,
    root: Path,
    mode: str,
    train_bank: Mapping[str, Any],
    selection_bank: Mapping[str, Any],
    factor_decision_sha256: str,
    protocol_sha256: str,
    amendment_sha256: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    features: int,
    blocks: int,
    device: str,
    use_amp: bool,
) -> dict[str, Any]:
    run_id = f"{mode}_s{seed}"
    run_dir = root / "runs" / run_id
    conditioned = mode == "conditioned"
    model = (
        build_phase_l_conditioned_model("EDSR-Joint", features=features, blocks=blocks)
        if conditioned else build_phase_l_model("EDSR-Joint", features=features, blocks=blocks)
    )
    mask = None
    if mode == "rrns":
        target_bank, mask = _rrns_target_and_mask(train_bank["noisy_reference_hr"])
        target_count = 1
        target_role = "rrns_weighted_8_noisy_hr_references_with_change_mask"
    else:
        target_bank = train_bank["noisy_reference_hr"]
        target_count = REFERENCE_COUNT
        target_role = "equal_fixed_mean_of_8_noisy_hr_references"
    fingerprint = {
        "protocol": SCREEN_PROTOCOL_ID,
        "protocol_sha256": protocol_sha256,
        "combination_amendment_sha256": amendment_sha256,
        "combination_runner_sha256": _sha256_file(Path(__file__).resolve()),
        "factor_decision_sha256": factor_decision_sha256,
        "mode": mode,
        "factors": train_bank["factors"],
        "train_role": train_bank["role"],
        "selection_role": selection_bank["role"],
        "train_group_ids_sha256": train_bank["array_sha256"]["group_ids"],
        "selection_group_ids_sha256": selection_bank["array_sha256"]["group_ids"],
        "train_input_sha256": train_bank["array_sha256"]["input_lr"],
        "selection_input_sha256": selection_bank["array_sha256"]["input_lr"],
        "selection_clean_hr_sha256": selection_bank["array_sha256"]["clean_hr"],
        "train_noisy_reference_hr_sha256": train_bank["array_sha256"]["noisy_reference_hr"],
        "training_target_sha256": array_sha256(target_bank),
        "factor_values_by_group": train_bank["factor_values_by_group"],
        "conditioned_information_policy": "input_metadata_only" if conditioned else None,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    torch.manual_seed(seed)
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
        reference_count=target_count,
        training_target_role=target_role,
        selection_target_role="clean_development_l4_nominal_hr",
        fingerprint=fingerprint,
        device=device,
        use_amp=use_amp,
        training_pixel_mask=mask,
        train_condition_vectors=train_bank["condition_vectors"] if conditioned else None,
        selection_condition_vectors=selection_bank["condition_vectors"] if conditioned else None,
        resume=run_dir.exists(),
    )
    freeze = freeze_phase_l_checkpoint(run_dir)
    load_phase_l_checkpoint(
        run_dir / freeze["checkpoint"],
        model,
        strict=True,
        expected_config_sha256=freeze["config_sha256"],
    )
    return {
        "run_id": run_id,
        "mode": mode,
        "training": training,
        "checkpoint_freeze": freeze,
        "fingerprint_sha256": training.get("input_fingerprint_sha256"),
    }


def _validate_screen_inputs(
    *,
    matrix_dir: Path,
    analysis_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], str, str, str]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    amendment = json.loads(AMENDMENT_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_L4_V3_SCREEN":
        raise ValueError("L4 v3单因素protocol未冻结")
    if amendment.get("status") != "FROZEN_BEFORE_L4_V3_MODEL_RUNS":
        raise ValueError("L4组合补充protocol未冻结")
    protocol_sha = _sha256(PROTOCOL_PATH)
    amendment_sha = _sha256(AMENDMENT_PATH)
    status_path = matrix_dir / "matrix_status.json"
    results_path = matrix_dir / "matrix_results.json"
    dataset_path = matrix_dir / "dataset_manifest.json"
    metrics_path = matrix_dir / "development_factor_screen/per_group_metrics.csv"
    target_path = matrix_dir / "development_factor_screen/reference_target_diagnostics.csv"
    decision_path = analysis_dir / "l4_factor_decision.json"
    analysis_manifest_path = analysis_dir / "analysis_manifest.json"
    if not all(path.is_file() for path in (
        status_path, results_path, dataset_path, decision_path, analysis_manifest_path
    )):
        raise FileNotFoundError("L4 screen/analysis缺少冻结结果、decision或manifest")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    analysis_manifest = json.loads(analysis_manifest_path.read_text(encoding="utf-8"))
    sealed = ("test_set_accessed", "test_set_used", "evaluation_l4_accessed",
              "l6_evaluation_accessed", "stress_accessed")
    if status.get("status") != "development_screen_complete_combination_unselected":
        raise ValueError("L4单因素development screen尚未完整结束")
    if results.get("status") != "development_screen_complete_combination_unselected":
        raise ValueError("L4 screen结果文件状态不完整")
    if analysis_manifest.get("status") != "complete":
        raise ValueError("L4因素分析manifest不完整")
    for record in (status, results, dataset, decision, analysis_manifest):
        if any(record.get(field) is not False for field in sealed):
            raise ValueError("screen或analysis的sealed-role flags并非全部false")
    if results.get("protocol_sha256") != protocol_sha or decision.get("protocol_sha256") != protocol_sha:
        raise ValueError("L4 screen/analysis protocol SHA256不一致")
    if decision.get("matrix_dir") != str(matrix_dir.resolve()):
        raise ValueError("factor decision没有指向传入的L4 screen目录")
    expected_inputs = {
        "matrix_status_sha256": _sha256(status_path),
        "matrix_results_sha256": _sha256(results_path),
        "dataset_manifest_sha256": _sha256(dataset_path),
        "per_group_metrics_sha256": _sha256(metrics_path),
        "reference_target_diagnostics_sha256": _sha256(target_path),
        "protocol_sha256": protocol_sha,
    }
    actual_inputs = analysis_manifest.get("input_hashes", {})
    for key, value in expected_inputs.items():
        if actual_inputs.get(key) != value:
            raise ValueError(f"analysis输入hash不匹配：{key}")
    for key, path in (
        ("matrix_results_sha256", results_path),
        ("development_metrics_sha256", metrics_path),
        ("reference_target_diagnostics_sha256", target_path),
    ):
        if decision.get(key) != _sha256(path):
            raise ValueError(f"factor decision输入hash不匹配：{key}")
    if analysis_manifest.get("outputs", {}).get("l4_factor_decision.json") != _sha256(decision_path):
        raise ValueError("analysis manifest未绑定factor decision SHA256")
    if results.get("development_per_group_metrics_sha256") != _sha256(metrics_path):
        raise ValueError("screen results的development metrics SHA256不匹配")
    if results.get("reference_target_diagnostics_sha256") != _sha256(target_path):
        raise ValueError("screen results的reference diagnostics SHA256不匹配")
    train_ids = dataset.get("training_fixed_anchor", {}).get("group_ids")
    development_ids = dataset.get("selection_development_l4_nominal", {}).get("group_ids")
    if not isinstance(train_ids, list) or not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("screen dataset manifest的train group IDs无效")
    if not isinstance(development_ids, list) or not development_ids or len(development_ids) != len(set(development_ids)):
        raise ValueError("screen dataset manifest的development_l4 group IDs无效")
    if decision.get("development_group_count") != len(development_ids):
        raise ValueError("factor decision的development group数量与dataset manifest不一致")
    factors = _validate_selected_factors(decision.get("selected_factors", []))
    selected_sha = _sha256(decision_path)
    return protocol, {
        "decision": decision,
        "selected_factors": factors,
        "train_group_ids": tuple(int(x) for x in train_ids),
        "development_group_ids": tuple(int(x) for x in development_ids),
    }, protocol_sha, amendment_sha, selected_sha


def train_l4_combination_v3(
    *,
    screen_matrix_dir: str | Path,
    analysis_dir: str | Path,
    output_dir: str | Path,
    seed: int = 20261220,
    updates: int = 20_000,
    batch_size: int = 64,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    train_group_ids: Sequence[int] | None = None,
    development_group_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(f"组合输出目录已存在：{root}")
    if updates < 1 or batch_size < 1 or features < 4 or blocks < 1:
        raise ValueError("updates、batch_size、features或blocks配置无效")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA，但CUDA当前不可用")
    protocol, analysis, protocol_sha, amendment_sha, decision_sha = _validate_screen_inputs(
        matrix_dir=Path(screen_matrix_dir), analysis_dir=Path(analysis_dir)
    )
    selected = analysis["selected_factors"]
    factor_names = [item["factor"] for item in selected]
    condition_factors = [factor for factor in factor_names if factor in CONDITIONABLE_FACTORS]
    train_ids = tuple(int(x) for x in (
        phase_l_group_ids("train") if train_group_ids is None else train_group_ids
    ))
    development_ids = tuple(int(x) for x in (
        phase_l_group_ids("development_l4") if development_group_ids is None else development_group_ids
    ))
    if not train_ids or len(set(train_ids)) != len(train_ids):
        raise ValueError("train group IDs必须非空且不重复")
    if not development_ids or len(set(development_ids)) != len(development_ids):
        raise ValueError("development_l4 group IDs必须非空且不重复")
    if any(x not in phase_l_group_ids("train") for x in train_ids):
        raise ValueError("train group IDs越界")
    if any(x not in phase_l_group_ids("development_l4") for x in development_ids):
        raise ValueError("development_l4 group IDs越界")
    if train_ids != analysis["train_group_ids"]:
        raise ValueError("组合train group IDs必须与单因素screen完全一致")
    if development_ids != analysis["development_group_ids"]:
        raise ValueError("组合development_l4 group IDs必须与单因素screen完全一致")

    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    command = {
        "entrypoint": "python -m scripts.phase_l_l4_combination_v3 train",
        "protocol_sha256": protocol_sha,
        "combination_amendment_sha256": amendment_sha,
        "factor_decision_sha256": decision_sha,
        "seed": seed,
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(root / "command.json", command)
    _write_json(root / "combination_config.json", {
        **command,
        "selected_factors": selected,
        "factor_assignment_rule": "uniform feasible Cartesian combinations; per-combination counts differ by at most one",
        "reference_looks": REFERENCE_LOOKS,
        "evaluation_l4_accessed": False,
    })
    train_assignments = balanced_joint_factor_values(
        "train", factor_names, seed=seed, group_ids=train_ids
    )
    fixed_train = build_l4_combined_bank(
        "train", factors=factor_names, condition_factors=condition_factors, group_ids=train_ids
    )
    randomized_train = build_l4_combined_bank(
        "train", factors=factor_names, factor_values_by_group=train_assignments,
        condition_factors=condition_factors, group_ids=train_ids
    )
    selection_bank = build_l4_combined_bank(
        "development_l4", factors=factor_names, condition_factors=condition_factors,
        group_ids=development_ids
    )
    _write_json(root / "dataset_manifest.json", {
        "train_group_ids": list(train_ids),
        "development_l4_group_ids": list(development_ids),
        "train_group_ids_sha256": array_sha256(fixed_train["group_ids"]),
        "development_l4_group_ids_sha256": array_sha256(selection_bank["group_ids"]),
        "fixed_train_arrays_sha256": fixed_train["array_sha256"],
        "randomized_train_arrays_sha256": randomized_train["array_sha256"],
        "development_l4_nominal_arrays_sha256": selection_bank["array_sha256"],
        "randomized_factor_assignment_counts": _balanced_counts(train_assignments),
        "conditions_per_group_sha256": _sha256_file(AMENDMENT_PATH),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    status_path = root / "training_status.json"
    status: dict[str, Any] = {
        "status": "running",
        "completed_arms": [],
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(status_path, status)
    arm_results: list[dict[str, Any]] = []
    start_time = time.time()
    try:
        for mode in METHODS:
            bank = fixed_train if mode == "fixed" else randomized_train
            result = _training_arm(
                root=root,
                mode=mode,
                train_bank=bank,
                selection_bank=selection_bank,
                factor_decision_sha256=decision_sha,
                protocol_sha256=protocol_sha,
                amendment_sha256=amendment_sha,
                seed=seed,
                updates=updates,
                batch_size=batch_size,
                learning_rate=learning_rate,
                features=features,
                blocks=blocks,
                device=device,
                use_amp=use_amp,
            )
            arm_results.append(result)
            status["completed_arms"].append(mode)
            _write_json(status_path, status)
        matrix_results = {
            "status": "training_complete_evaluation_pending",
            "protocol_sha256": protocol_sha,
            "combination_amendment_sha256": amendment_sha,
            "factor_decision_sha256": decision_sha,
            "selected_factors": selected,
            "factors": factor_names,
            "arms": [
                {
                    "run_id": item["run_id"],
                    "mode": item["mode"],
                    "best_step": item["training"].get("best_step"),
                    "best_selection_psnr_db": item["training"].get("best_selection_psnr_db"),
                    "checkpoint_freeze": item["checkpoint_freeze"],
                }
                for item in arm_results
            ],
            "wall_time_s": time.time() - start_time,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        }
        _write_json(root / "combination_results.json", matrix_results)
        status.update({
            "status": "training_complete_evaluation_pending",
            "combination_results_sha256": _sha256(root / "combination_results.json"),
        })
        _write_json(root / "training_status.json", status)
        _write_json(root / "training_manifest.json", {
            "status": status["status"],
            "protocol_sha256": protocol_sha,
            "combination_amendment_sha256": amendment_sha,
            "factor_decision_sha256": decision_sha,
            "combination_config_sha256": _sha256(root / "combination_config.json"),
            "dataset_manifest_sha256": _sha256(root / "dataset_manifest.json"),
            "combination_results_sha256": _sha256(root / "combination_results.json"),
            "combination_runner_sha256": _sha256_file(Path(__file__).resolve()),
            "selected_factors": selected,
            "arms": [item["run_id"] for item in arm_results],
            "seed": seed,
            "updates": updates,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        })
        return status
    except Exception as exc:
        status.update({
            "status": "failed",
            "exception_type": type(exc).__name__,
            "exception": str(exc),
        })
        _write_json(status_path, status)
        raise


def _verify_frozen_arms(root: Path, training_manifest: Mapping[str, Any]) -> dict[str, Path]:
    arms: dict[str, Path] = {}
    expected_modes = set(METHODS)
    results = json.loads((root / "combination_results.json").read_text(encoding="utf-8"))
    if results.get("status") != "training_complete_evaluation_pending":
        raise ValueError("L4组合训练结果状态并非evaluation待执行")
    for field in ("protocol_sha256", "combination_amendment_sha256", "factor_decision_sha256"):
        if results.get(field) != training_manifest.get(field):
            raise ValueError(f"组合results的{field}与training manifest不匹配")
    if {item["mode"] for item in results.get("arms", [])} != expected_modes:
        raise ValueError("L4组合确认未包含全部四个冻结方法")
    if set(training_manifest.get("arms", [])) != {str(item["run_id"]) for item in results["arms"]}:
        raise ValueError("training manifest与组合results arm集合不一致")
    config = json.loads((root / "combination_config.json").read_text(encoding="utf-8"))
    for item in results["arms"]:
        mode = str(item["mode"])
        run_dir = root / "runs" / str(item["run_id"])
        freeze_path = run_dir / "checkpoint_freeze.json"
        manifest_path = run_dir / "manifest.json"
        config_path = run_dir / "config.json"
        checkpoint_path = run_dir / "checkpoints/best.pt"
        if not all(path.is_file() for path in (freeze_path, manifest_path, config_path, checkpoint_path)):
            raise FileNotFoundError(f"{mode}组合run缺少checkpoint冻结文件")
        freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            raise ValueError(f"{mode}组合run尚未complete")
        if manifest.get("configured_updates") != config.get("updates"):
            raise ValueError(f"{mode}组合run updates与冻结config不一致")
        for field in ("test_set_accessed", "test_set_used"):
            if manifest.get(field) is not False:
                raise ValueError(f"{mode}组合run的{field}必须为false")
        fingerprint = manifest.get("input_fingerprint", {})
        for field in ("test_set_accessed", "test_set_used", "evaluation_l4_accessed",
                      "l6_evaluation_accessed", "stress_accessed"):
            if fingerprint.get(field) is not False:
                raise ValueError(f"{mode}组合run input fingerprint的{field}必须为false")
        for field in (
            "protocol_sha256",
            "combination_amendment_sha256",
            "combination_runner_sha256",
            "factor_decision_sha256",
        ):
            expected = training_manifest.get(field)
            if fingerprint.get(field) != expected:
                raise ValueError(f"{mode}组合run input fingerprint的{field}不匹配")
        checkpoint_sha = _sha256(checkpoint_path)
        config_sha = _sha256(config_path)
        manifest_sha = _sha256(manifest_path)
        if (
            freeze.get("checkpoint_sha256") != checkpoint_sha
            or manifest.get("checkpoint_sha256", {}).get("best.pt") != checkpoint_sha
            or freeze.get("config_sha256") != config_sha
            or manifest.get("config_sha256") != config_sha
            or freeze.get("manifest_sha256") != manifest_sha
        ):
            raise ValueError(f"{mode}组合run冻结SHA256不一致")
        arms[mode] = checkpoint_path
    if len(arms) != 4:
        raise ValueError("L4组合冻结run数量必须为四")
    return arms


def _paired_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_key: dict[tuple[str, str, int], Mapping[str, Any]] = {}
    for row in rows:
        key = (str(row["condition"]), str(row["mode"]), int(row["group_id"]))
        if key in by_key:
            raise ValueError(f"组合evaluation重复结果：{key}")
        by_key[key] = row
    output: dict[str, Any] = {}
    metrics = ("psnr_db", "ssim", "rmse", "mae", "radiometric_bias")
    for condition in ("nominal", "selected_combined_input"):
        reference_ids = {
            group_id for cond, mode, group_id in by_key if cond == condition and mode == "fixed"
        }
        if not reference_ids:
            raise ValueError(f"{condition}缺少fixed group结果")
        condition_rows: dict[str, Any] = {}
        for mode in METHODS:
            ids = {group_id for cond, selected_mode, group_id in by_key
                   if cond == condition and selected_mode == mode}
            if ids != reference_ids:
                raise ValueError(f"{condition}/{mode} group coverage不一致")
            condition_rows[mode] = {
                metric: float(np.mean([float(by_key[(condition, mode, group)][metric])
                                       for group in sorted(ids)], dtype=np.float64))
                for metric in metrics
            }
        paired: dict[str, Any] = {}
        for mode_index, mode in enumerate(METHODS[1:], start=1):
            paired[mode] = {}
            for metric in metrics:
                deltas = np.asarray([
                    float(by_key[(condition, mode, group)][metric])
                    - float(by_key[(condition, "fixed", group)][metric])
                    for group in sorted(reference_ids)
                ], dtype=np.float64)
                rng = np.random.default_rng(
                    derive_seed(f"phase-l:l4-v3a-eval:{condition}:{mode}:{metric}:{20261220 + mode_index}")
                )
                sampled = rng.integers(0, len(deltas), size=(BOOTSTRAP_REPLICATES, len(deltas)))
                means = deltas[sampled].mean(axis=1, dtype=np.float64)
                low, high = np.quantile(means, [0.025, 0.975])
                paired[mode][metric] = {
                    "mean_delta_vs_fixed": float(deltas.mean(dtype=np.float64)),
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "paired_group_count": len(deltas),
                }
        output[condition] = {
            "group_count": len(reference_ids),
            "method_means": condition_rows,
            "paired_deltas_vs_fixed": paired,
        }
    return output


def evaluate_l4_combination_v3(
    *,
    training_dir: str | Path,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    root = Path(training_dir)
    status_path = root / "training_status.json"
    manifest_path = root / "training_manifest.json"
    results_path = root / "combination_results.json"
    config_path = root / "combination_config.json"
    if not all(path.is_file() for path in (status_path, manifest_path, results_path, config_path)):
        raise FileNotFoundError("组合训练缺少status、manifest、results或config")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    training_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if status.get("status") != "training_complete_evaluation_pending":
        raise ValueError("仅完整冻结组合训练可进入evaluation_l4")
    sealed = ("test_set_accessed", "test_set_used", "evaluation_l4_accessed",
              "l6_evaluation_accessed", "stress_accessed")
    if any(status.get(field) is not False for field in sealed):
        raise ValueError("evaluation前训练状态sealed-role flags必须为false")
    if any(training_manifest.get(field) is not False for field in sealed):
        raise ValueError("evaluation前training manifest sealed-role flags必须为false")
    if results.get("status") != "training_complete_evaluation_pending":
        raise ValueError("组合训练results状态不允许评价")
    if training_manifest.get("combination_results_sha256") != _sha256(results_path):
        raise ValueError("组合训练results SHA256与training manifest不匹配")
    if training_manifest.get("combination_config_sha256") != _sha256(config_path):
        raise ValueError("组合config SHA256与training manifest不匹配")
    if config.get("protocol_sha256") != training_manifest.get("protocol_sha256"):
        raise ValueError("组合protocol SHA256不匹配")
    if config.get("combination_amendment_sha256") != training_manifest.get("combination_amendment_sha256"):
        raise ValueError("组合amendment SHA256不匹配")
    if _sha256(PROTOCOL_PATH) != training_manifest.get("protocol_sha256"):
        raise ValueError("当前L4 protocol与训练冻结版本不一致")
    if _sha256(AMENDMENT_PATH) != training_manifest.get("combination_amendment_sha256"):
        raise ValueError("当前L4组合补充与训练冻结版本不一致")
    if _sha256_file(Path(__file__).resolve()) != training_manifest.get("combination_runner_sha256"):
        raise ValueError("组合评价代码与训练冻结版本不一致")
    if config.get("selected_factors") != training_manifest.get("selected_factors"):
        raise ValueError("组合config因素选择与training manifest不一致")
    selected = _validate_selected_factors(training_manifest.get("selected_factors", []))
    arms = _verify_frozen_arms(root, training_manifest)
    if batch_size < 1:
        raise ValueError("batch_size必须为正整数")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("请求CUDA，但CUDA当前不可用")
    eval_ids = phase_l_group_ids("evaluation_l4")
    selected_input = [item for item in selected if item["factor"] in INPUT_FACTORS]
    input_names = [item["factor"] for item in selected_input]
    output_dir = root / "evaluation_l4_once"
    if output_dir.exists():
        raise FileExistsError(f"evaluation_l4已运行或已开始，拒绝重复访问：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=False)
    access_status = {
        "status": "evaluation_started",
        "evaluation_l4_accessed": True,
        "evaluation_l4_group_count": len(eval_ids),
        "evaluation_l4_group_ids_sha256": array_sha256(np.asarray(eval_ids, dtype=np.int64)),
        "test_set_accessed": False,
        "test_set_used": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(output_dir / "evaluation_status.json", access_status)

    # 到此处才首次读取evaluation_l4 group cohort；四个checkpoint已逐项验SHA。
    nominal_bank = build_l4_combined_bank(
        "evaluation_l4",
        factors=input_names,
        condition_factors=input_names,
        group_ids=eval_ids,
    ) if input_names else build_l4_bank("evaluation_l4", group_ids=eval_ids)
    if input_names:
        stress_values = [{
            item["factor"]: item["level"] for item in selected_input
        } for _ in eval_ids]
        stress_bank = build_l4_combined_bank(
            "evaluation_l4",
            factors=input_names,
            factor_values_by_group=stress_values,
            condition_factors=input_names,
            group_ids=eval_ids,
        )
    else:
        # 仅参考监督因素时，第二条件按冻结协议保持名义SAR输入。
        stress_bank = nominal_bank
    _write_json(output_dir / "evaluation_inputs_manifest.json", {
        "nominal_arrays_sha256": nominal_bank["array_sha256"],
        "combined_input_arrays_sha256": stress_bank["array_sha256"],
        "nominal_conditions_per_group": nominal_bank.get("conditions_per_group"),
        "combined_conditions_per_group": stress_bank.get("conditions_per_group"),
        "input_factors_in_combined_evaluation": input_names,
        "test_set_accessed": False,
        "test_set_used": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    device_obj = torch.device(device)
    rows: list[dict[str, Any]] = []
    for mode in METHODS:
        run_dir = root / "runs" / f"{mode}_s{config['seed']}"
        model = (
            build_phase_l_conditioned_model(
                "EDSR-Joint", features=int(config["features"]), blocks=int(config["blocks"])
            )
            if mode == "conditioned"
            else build_phase_l_model(
                "EDSR-Joint", features=int(config["features"]), blocks=int(config["blocks"])
            )
        )
        config_sha = _sha256(run_dir / "config.json")
        load_phase_l_checkpoint(
            arms[mode], model, strict=True, expected_config_sha256=config_sha
        )
        for condition, bank in (("nominal", nominal_bank), ("selected_combined_input", stress_bank)):
            evaluated = _metric_rows(
                model,
                bank,
                mode=mode,
                factor="combined",
                level=condition,
                batch_size=batch_size,
                device=device_obj,
            )
            for row in evaluated:
                rows.append({
                    "condition": condition,
                    **row,
                    "test_set_accessed": False,
                    "test_set_used": False,
                    "l6_evaluation_accessed": False,
                    "stress_accessed": False,
                })
        del model
    metrics_path = output_dir / "per_group_metrics.csv"
    _write_metrics_csv(metrics_path, rows)
    summary = _paired_summary(rows)
    summary_document = {
        "status": "evaluation_complete",
        "protocol_sha256": training_manifest["protocol_sha256"],
        "combination_amendment_sha256": training_manifest["combination_amendment_sha256"],
        "factor_decision_sha256": training_manifest["factor_decision_sha256"],
        "training_manifest_sha256": _sha256(manifest_path),
        "combination_runner_sha256": _sha256_file(Path(__file__).resolve()),
        "checkpoint_sha256": {mode: _sha256(arms[mode]) for mode in METHODS},
        "evaluation_inputs_manifest_sha256": _sha256(output_dir / "evaluation_inputs_manifest.json"),
        "selected_factors": selected,
        "group_count": len(eval_ids),
        "per_group_metrics_sha256": _sha256(metrics_path),
        "summary": summary,
        "test_set_accessed": False,
        "test_set_used": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(output_dir / "summary.json", summary_document)
    access_status.update({
        "status": "evaluation_complete",
        "per_group_metrics_sha256": _sha256(metrics_path),
        "summary_sha256": _sha256(output_dir / "summary.json"),
        "test_set_accessed": False,
        "test_set_used": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    _write_json(output_dir / "evaluation_status.json", access_status)
    status.update({
        "status": "evaluation_complete",
        "evaluation_l4_accessed": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    _write_json(status_path, status)
    return {"status": "evaluation_complete", "group_count": len(eval_ids), "summary": summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="运行L4 v3组合训练或一次性evaluation_l4确认")
    subparsers = parser.add_subparsers(dest="action", required=True)
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--screen-matrix-dir", required=True)
    train_parser.add_argument("--analysis-dir", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--seed", type=int, default=20261220)
    train_parser.add_argument("--updates", type=int, default=20_000)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--features", type=int, default=32)
    train_parser.add_argument("--blocks", type=int, default=8)
    train_parser.add_argument("--no-amp", action="store_true")
    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--training-dir", required=True)
    eval_parser.add_argument("--device", default="cuda")
    eval_parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.action == "train":
        result = train_l4_combination_v3(
            screen_matrix_dir=args.screen_matrix_dir,
            analysis_dir=args.analysis_dir,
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
    else:
        result = evaluate_l4_combination_v3(
            training_dir=args.training_dir,
            device=args.device,
            batch_size=args.batch_size,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
