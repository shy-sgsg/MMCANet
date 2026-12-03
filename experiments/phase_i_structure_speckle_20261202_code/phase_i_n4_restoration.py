"""将观测驱动 looks 估计器接入冻结 N3 恢复器并完成 Screen 评价。"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import group_role, torch_forward_operator
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    environment_record,
    git_record,
    sha256_file,
    verify_frozen_protocol,
    write_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i3_protocol import (
    OUTPUT_PROTOCOL as I3_PROTOCOL_PATH,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import evaluate_recovery
from experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_estimator import (
    FEATURE_NAMES,
    LookEstimator,
    extract_features,
    screen_noise_input_files,
    validate_screen_noise_manifest,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import _load_model


REPO = Path(__file__).resolve().parents[2]
N4_PROTOCOL_PATH = REPO / "protocols/mmcanet_phase_i/phase_i_n4_look_estimator_v6.json"
PROTOCOL_PATH = REPO / "protocols/mmcanet_phase_i/phase_i_n4_blind_restoration_screen_v2.json"
OUTPUT_DIR = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_blind_restoration_screen_v2"
N4_RUN_DIR = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_look_estimator_v6"
LOOKS = (1, 2, 3, 4, 6, 8)
WRONG_LOOK = {1: 8, 2: 4, 3: 8, 4: 2, 6: 1, 8: 1}
METHODS = ("N3_oracle", "N4_estimated", "N3_fixed_l4", "N3_wrong")
METRICS = (
    "psnr_db", "ssim", "rmse", "mae", "edge_amplitude_mae",
    "edge_position_error_px", "edge_width_abs_error_px", "flat_region_mae",
    "flat_residual_noise_energy", "bright_point_pixel_mae", "bright_peak_abs_error",
    "false_bright_structure_rate", "residual_high_frequency_energy",
    "high_frequency_structure_correlation",
)
BOOTSTRAP_METRICS = (
    "psnr_db", "edge_amplitude_mae", "bright_point_pixel_mae",
    "flat_residual_noise_energy", "false_bright_structure_rate",
)
SOURCE_PATHS = (
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_governance.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_n4_estimator.py"),
    Path(__file__).with_name("phase_i_protocol_evaluator.py"),
    Path(__file__).with_name("phase_i_training.py"),
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def serializable_model_file_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """将模型产物记录转换为可序列化且不含本机绝对路径的清单值。"""
    result = dict(record)
    run_dir = result.get("run_dir")
    if isinstance(run_dir, Path):
        result["run_dir"] = run_dir.resolve().relative_to(REPO.resolve()).as_posix()
    elif isinstance(run_dir, str):
        path = Path(run_dir)
        if path.is_absolute():
            result["run_dir"] = path.resolve().relative_to(REPO.resolve()).as_posix()
    return result


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else REPO / value


def _false_flags(record: Mapping[str, Any], label: str) -> None:
    required_flags = (
        "test_set_accessed", "test_set_used",
        "historical_confirmation_payload_accessed", "historical_confirmation_payload_used",
    )
    optional_history_flags = (
        "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used",
    )
    for flag in required_flags:
        if record.get(flag) is not False:
            raise ValueError(f"{label} must set {flag}=false")
    for flag in optional_history_flags:
        if flag in record and record.get(flag) is not False:
            raise ValueError(f"{label} must set {flag}=false when present")


def conditioned_batch_predictions(
    restoration_model: torch.nn.Module,
    look_estimator: torch.nn.Module,
    observation: torch.Tensor,
    true_looks: torch.Tensor,
    feature_mean: torch.Tensor,
    feature_std: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """基于同一观测生成 Oracle、估计、固定及错误条件预测。"""
    if observation.ndim != 4 or observation.shape[1] != 1 or not observation.is_floating_point():
        raise ValueError("observation must be floating [B,1,H,W]")
    batch = observation.shape[0]
    if true_looks.shape not in {(batch,), (batch, 1)} or not torch.isfinite(true_looks).all() or torch.any(true_looks <= 0):
        raise ValueError("true_looks must contain one finite positive value per image")
    if feature_mean.shape != (len(FEATURE_NAMES),) or not torch.isfinite(feature_mean).all():
        raise ValueError("feature_mean must be a finite vector matching N4 features")
    if feature_std.shape != (len(FEATURE_NAMES),) or not torch.isfinite(feature_std).all() or torch.any(feature_std <= 0):
        raise ValueError("feature_std must be a positive finite vector matching N4 features")
    true_looks = true_looks.reshape(batch).to(device=observation.device, dtype=observation.dtype)
    feature_mean = feature_mean.to(device=observation.device, dtype=observation.dtype)
    feature_std = feature_std.to(device=observation.device, dtype=observation.dtype)
    features = extract_features(observation)
    estimated_log_looks = look_estimator((features - feature_mean) / feature_std)
    if estimated_log_looks.shape != (batch,) or not torch.isfinite(estimated_log_looks).all():
        raise ValueError("look estimator must return one finite log-L estimate per observation")
    estimated_looks = torch.exp(estimated_log_looks.clamp(0.0, math.log(8.0)))
    fixed_looks = torch.full_like(true_looks, 4.0)
    wrong_values = []
    for value in true_looks.detach().cpu().tolist():
        look = int(round(float(value)))
        if look not in WRONG_LOOK or abs(float(value) - look) > 1e-6:
            raise ValueError(f"wrong-condition mapping is undefined for L={value}")
        wrong_values.append(float(WRONG_LOOK[look]))
    wrong_looks = torch.tensor(wrong_values, dtype=observation.dtype, device=observation.device)
    outputs = {
        "N3_oracle": restoration_model(observation, true_looks),
        "N4_estimated": restoration_model(observation, estimated_looks),
        "N3_fixed_l4": restoration_model(observation, fixed_looks),
        "N3_wrong": restoration_model(observation, wrong_looks),
    }
    expected_shape = (batch, 1, observation.shape[-2] * 2, observation.shape[-1] * 2)
    for method, prediction in outputs.items():
        if prediction.shape != expected_shape or not torch.isfinite(prediction).all():
            raise ValueError(f"{method} prediction violates finite x2 output contract")
    return outputs, estimated_looks


def freeze_protocol() -> dict[str, Any]:
    if PROTOCOL_PATH.exists():
        raise FileExistsError(PROTOCOL_PATH)
    n4_protocol = verify_frozen_protocol(N4_PROTOCOL_PATH)
    i3_protocol = verify_frozen_protocol(I3_PROTOCOL_PATH)
    n4_manifest_path = N4_RUN_DIR / "manifest.json"
    n4_runtime_path = N4_RUN_DIR / "runtime.json"
    n4_checkpoint_path = N4_RUN_DIR / "best.pt"
    n4_manifest = _read_json(n4_manifest_path)
    n4_runtime = _read_json(n4_runtime_path)
    _false_flags(n4_protocol, "N4 estimator protocol")
    _false_flags(n4_manifest, "N4 estimator manifest")
    if n4_protocol["protocol_sha256"] != "a5eb631a226639ebb645e232ee1fd06a1f523f57a46098a8e9f970f68efc63f3":
        raise ValueError("N4 estimator protocol differs from the trained estimator")
    if n4_manifest.get("protocol_sha256") != n4_protocol["protocol_sha256"]:
        raise ValueError("N4 estimator run manifest/protocol mismatch")
    if n4_manifest.get("outputs", {}).get("best.pt") != sha256_file(n4_checkpoint_path):
        raise ValueError("N4 estimator checkpoint hash differs from its manifest")
    if n4_runtime.get("test_set_accessed") is not False or n4_runtime.get("test_set_used") is not False:
        raise ValueError("N4 estimator runtime must not access test")
    n3_entries = [entry for entry in i3_protocol["models"] if entry.get("model_id") == "N3"]
    if len(n3_entries) != 1:
        raise ValueError("I3 frozen evaluation protocol must contain exactly one N3 model")
    dataset = dict(n4_protocol["screen_data"])
    cohort = _read_json(_resolve(dataset["cohort_manifest"]))
    screen_role = cohort.get("roles", {}).get("i1_screen_v2", {})
    scene_manifest = _read_json(_resolve(dataset["scene_manifest"]))
    group_ids = [int(record["group_id"]) for record in scene_manifest.get("records", [])]
    if len(group_ids) != 512 or len(set(group_ids)) != 512 or any(group_role(value) != "i1_screen_v2" for value in group_ids):
        raise ValueError("N4 restoration must use exactly the registered 512-group Screen role")
    if screen_role.get("group_count") != len(group_ids) or any(record.get("role") != "i1_screen_v2" for record in scene_manifest.get("records", [])):
        raise ValueError("N4 restoration Screen role metadata mismatch")
    if cohort.get("test_set_accessed") is not False or cohort.get("test_set_used") is not False:
        raise ValueError("I5 cohort manifest must set test flags to false")
    _false_flags(scene_manifest, "N4 Screen scene manifest")
    dataset["group_ids"] = group_ids
    for path_key, hash_key in (("scene_bank", "scene_bank_sha256"), ("scene_manifest", "scene_manifest_sha256"), ("cohort_manifest", "cohort_manifest_sha256")):
        if sha256_file(_resolve(dataset[path_key])) != dataset[hash_key]:
            raise ValueError(f"N4 Screen {path_key} hash mismatch")
    for index, replicate in enumerate(dataset["noise_replicates"], start=1):
        if sha256_file(_resolve(replicate["bank_path"])) != replicate["bank_sha256"] or sha256_file(_resolve(replicate["manifest_path"])) != replicate["manifest_sha256"]:
            raise ValueError(f"N4 Screen noise replicate {index} hash mismatch")
    sources = {path.name: sha256_file(REPO / path.relative_to(REPO)) for path in SOURCE_PATHS}
    protocol = {
        "schema_version": 1,
        "protocol_id": "phase_i_n4_blind_restoration_screen_v2",
        "phase": "I3-N4-BLIND-RESTORATION",
        "status": "FROZEN_BEFORE_EVALUATION",
        "objective": "将观测驱动的连续 looks 估计接入 N3 条件 EDSR，并在同一固定 Screen 输入上与 oracle、固定 L4、错误条件比较。",
        "claims_boundary": "单个 N3 恢复 seed 与单个 N4 估计器；同一 512 组 Screen 已用于筛选且不是独立确认。结果仅为合成归一化强度域描述，不代表真实 SAR 盲恢复。",
        "device": "cuda",
        "batch_size": 8,
        "dataset": dataset,
        "models": {
            "restoration": n3_entries[0],
            "look_estimator": {
                "protocol_path": N4_PROTOCOL_PATH.relative_to(REPO).as_posix(),
                "protocol_sha256": n4_protocol["protocol_sha256"],
                "run_dir": N4_RUN_DIR.relative_to(REPO).as_posix(),
                "manifest_sha256": sha256_file(n4_manifest_path),
                "runtime_sha256": sha256_file(n4_runtime_path),
                "checkpoint_sha256": sha256_file(n4_checkpoint_path),
                "estimator_output_sha256": n4_manifest.get("outputs", {}).get("screen_estimator_eval.csv"),
            },
        },
        "evaluation_rule": {
            "methods": list(METHODS),
            "condition_estimator_inputs": "only the current noisy LR observation; true look is used only to label the row and build explicit oracle/fixed/wrong comparators",
            "looks": list(LOOKS),
            "noise_replicates": 3,
            "aggregation_unit": "average three noise draws within each base scene group, then group bootstrap",
            "metrics": list(METRICS),
            "paired_bootstrap_metrics": list(BOOTSTRAP_METRICS),
            "bootstrap": {"method": "paired percentile bootstrap over base scene groups", "resamples": 10000, "seed_base": 20261231, "interval": "95%"},
            "selection_or_model_choice": True,
            "final_role_accessed": False,
        },
        "input_protocol_sha256": {"n4_estimator": n4_protocol["protocol_sha256"], "i3_conditioned_restoration": i3_protocol["protocol_sha256"]},
        "source_sha256": sources,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "session_access_disclosure": {"historical_phase_g_or_h_evaluation_text_scanned": True, "phase_h_values_used_for_phase_i_model_selection_or_analysis": False},
        "output_root": OUTPUT_DIR.relative_to(REPO).as_posix(),
    }
    write_frozen_protocol(PROTOCOL_PATH, protocol)
    return verify_frozen_protocol(PROTOCOL_PATH)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty result: {path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _load_estimator(protocol: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, torch.Tensor, torch.Tensor]:
    entry = protocol["models"]["look_estimator"]
    run_dir = _resolve(entry["run_dir"])
    manifest = _read_json(run_dir / "manifest.json")
    if sha256_file(run_dir / "manifest.json") != entry["manifest_sha256"] or sha256_file(run_dir / "runtime.json") != entry["runtime_sha256"]:
        raise ValueError("N4 estimator manifest/runtime hash mismatch")
    checkpoint_path = run_dir / "best.pt"
    if sha256_file(checkpoint_path) != entry["checkpoint_sha256"] or manifest.get("outputs", {}).get("best.pt") != entry["checkpoint_sha256"]:
        raise ValueError("N4 estimator checkpoint hash mismatch")
    checkpoint = _load_numpy_checkpoint_weights_only(checkpoint_path)
    if tuple(checkpoint.get("feature_names", ())) != FEATURE_NAMES:
        raise ValueError("N4 estimator checkpoint feature contract mismatch")
    estimator = LookEstimator().to(device)
    estimator.load_state_dict(checkpoint["state_dict"], strict=True)
    estimator.eval()
    feature_mean = torch.as_tensor(checkpoint["feature_mean"], device=device, dtype=torch.float32)
    feature_std = torch.as_tensor(checkpoint["feature_std"], device=device, dtype=torch.float32)
    if feature_mean.shape != (len(FEATURE_NAMES),) or feature_std.shape != feature_mean.shape or not torch.isfinite(feature_mean).all() or not torch.isfinite(feature_std).all() or torch.any(feature_std <= 0):
        raise ValueError("N4 estimator checkpoint normalization invalid")
    return estimator, feature_mean, feature_std


def _load_numpy_checkpoint_weights_only(path: str | Path) -> dict[str, Any]:
    """安全加载本项目 N4 checkpoint 中保存的 numpy 统计量与 tensor。"""
    multiarray = getattr(getattr(np, "_core", None), "multiarray", None)
    if multiarray is None:
        multiarray = np.core.multiarray
    safe_types = [multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.float32))]
    with torch.serialization.safe_globals(safe_types):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("N4 estimator checkpoint must contain a state dictionary")
    return checkpoint


def _load_screen(protocol: dict[str, Any]) -> tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray]]:
    data = protocol["dataset"]
    scenes = np.load(_resolve(data["scene_bank"]), mmap_mode="r")
    manifest = _read_json(_resolve(data["scene_manifest"]))
    if sha256_file(_resolve(data["scene_bank"])) != data["scene_bank_sha256"] or sha256_file(_resolve(data["scene_manifest"])) != data["scene_manifest_sha256"]:
        raise ValueError("N4 Screen scene inputs changed after protocol freeze")
    records = manifest.get("records", [])
    group_ids = [int(row["group_id"]) for row in records]
    if group_ids != data["group_ids"] or scenes.shape != (512, 1, 128, 128) or any(record.get("role") != "i1_screen_v2" for record in records):
        raise ValueError("N4 Screen scene bank role/order/shape mismatch")
    _false_flags(manifest, "N4 Screen scene manifest")
    noise_banks: list[np.ndarray] = []
    for replicate_index, replicate in enumerate(data["noise_replicates"], start=1):
        noise_path = _resolve(replicate["bank_path"])
        manifest_path = _resolve(replicate["manifest_path"])
        if sha256_file(noise_path) != replicate["bank_sha256"] or sha256_file(manifest_path) != replicate["manifest_sha256"]:
            raise ValueError(f"N4 Screen noise replicate {replicate_index} hash mismatch")
        noise_manifest = _read_json(manifest_path)
        validate_screen_noise_manifest(noise_manifest, replicate, replicate_index, group_ids, list(data["looks"]))
        noise_bank = np.load(noise_path, mmap_mode="r")
        if noise_bank.shape != (512, len(LOOKS), 1, 64, 64) or not np.isfinite(noise_bank).all():
            raise ValueError(f"N4 Screen noise replicate {replicate_index} shape/value mismatch")
        noise_banks.append(noise_bank)
    return scenes, records, noise_banks


def _aggregate_rows(rows: list[dict[str, Any]], bootstrap_seed_base: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    indexed: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        indexed.setdefault((row["method"], row["group_id"], row["look"]), []).append(row)
    group_rows: list[dict[str, Any]] = []
    for (method, group_id, look), records in sorted(indexed.items()):
        if len(records) != 3 or {int(row["noise_replicate"]) for row in records} != {1, 2, 3}:
            raise ValueError("N4 restoration group/look must contain three fixed noise replicates")
        out: dict[str, Any] = {"method": method, "group_id": group_id, "look": look, "noise_replicates_averaged": 3, "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False}
        out["scene_type"] = records[0]["scene_type"]
        out["generator_mode"] = records[0]["generator_mode"]
        if any(row["scene_type"] != out["scene_type"] or row["generator_mode"] != out["generator_mode"] for row in records):
            raise ValueError("N4 restoration scene metadata differs across noise replicates")
        for metric in METRICS:
            values = [row[metric] for row in records]
            valid = [float(value) for value in values if value is not None]
            if valid and len(valid) != len(values):
                raise ValueError(f"N4 restoration metric applicability differs across noise replicates: {metric}")
            out[metric] = float(np.mean(valid, dtype=np.float64)) if valid else None
        estimates = [float(row["estimated_looks"]) for row in records]
        out["estimated_looks_mean"] = float(np.mean(estimates, dtype=np.float64))
        group_rows.append(out)
    summary_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for look in LOOKS:
            subset = [row for row in group_rows if row["method"] == method and row["look"] == look]
            if len(subset) != 512:
                raise ValueError(f"N4 restoration method/look coverage mismatch: {method}/L{look}")
            item: dict[str, Any] = {"method": method, "look": look, "n_groups": len(subset), "noise_replicates_averaged_per_group": 3, "n_restoration_seeds": 1, "uncertainty_scope": "descriptive group bootstrap conditional on one N3 seed and one N4 estimator; Screen reused for selection"}
            for metric in (*METRICS, "estimated_looks_mean"):
                values = [float(row[metric]) for row in subset if row.get(metric) is not None]
                item[f"mean_{metric}"] = float(np.mean(values, dtype=np.float64)) if values else None
                item[f"group_sd_{metric}"] = float(np.std(values, ddof=1, dtype=np.float64)) if len(values) > 1 else None
                item[f"n_{metric}"] = len(values)
            summary_rows.append(item)
    group_index = {(row["method"], row["group_id"], row["look"]): row for row in group_rows}
    expected_group_ids = sorted({int(row["group_id"]) for row in group_rows})
    bootstrap_rows: list[dict[str, Any]] = []
    pair_index = 0
    for look in LOOKS:
        for comparator in ("N3_oracle", "N3_fixed_l4", "N3_wrong"):
            for metric in BOOTSTRAP_METRICS:
                pairs = []
                for group_id in expected_group_ids:
                    candidate = group_index[("N4_estimated", group_id, look)].get(metric)
                    baseline = group_index[(comparator, group_id, look)].get(metric)
                    if candidate is not None and baseline is not None:
                        pairs.append((float(candidate), float(baseline)))
                if not pairs:
                    continue
                difference = np.asarray([candidate - baseline for candidate, baseline in pairs], dtype=np.float64)
                rng = np.random.default_rng(bootstrap_seed_base + pair_index)
                samples = np.empty(10000, dtype=np.float64)
                for sample_index in range(len(samples)):
                    draw = rng.integers(0, len(difference), size=len(difference))
                    samples[sample_index] = float(np.mean(difference[draw], dtype=np.float64))
                bootstrap_rows.append({
                    "candidate": "N4_estimated", "comparator": comparator, "look": look,
                    "metric": metric, "mean_delta": float(np.mean(difference, dtype=np.float64)),
                    "ci95_low": float(np.quantile(samples, 0.025)), "ci95_high": float(np.quantile(samples, 0.975)),
                    "n_groups": len(difference), "resampling_unit": "paired base scene group after averaging three noise replicates",
                    "interval_scope": "conditional on one N3 training seed and one N4 estimator; consumed Screen only",
                    "multiple_comparisons_adjustment": "none; exploratory descriptive analysis",
                    "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False,
                })
                pair_index += 1
    return group_rows, summary_rows, bootstrap_rows


def run(protocol_path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    protocol = verify_frozen_protocol(protocol_file)
    if protocol["protocol_id"] != "phase_i_n4_blind_restoration_screen_v2":
        raise ValueError("wrong N4 restoration protocol")
    if {path.name: sha256_file(REPO / path.relative_to(REPO)) for path in SOURCE_PATHS} != protocol.get("source_sha256"):
        raise ValueError("N4 restoration source hashes differ from frozen protocol")
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    if not torch.cuda.is_available():
        raise RuntimeError("frozen N4 restoration Screen protocol requires CUDA")
    if protocol.get("device") != "cuda" or protocol.get("evaluation_rule", {}).get("selection_or_model_choice") is not True:
        raise ValueError("N4 restoration protocol must declare CUDA and consumed Screen selection")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
        if protocol.get(flag) is not False:
            raise ValueError(f"N4 restoration protocol must set {flag}=false")
    device = torch.device("cuda")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUTPUT_DIR / "protocol.json").write_bytes(protocol_file.read_bytes())
    (OUTPUT_DIR / "command.txt").write_text("CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPYCACHEPREFIX=/tmp/jdsr-phasei-pycache conda run --no-capture-output -n AISAR python -m experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_restoration\n", encoding="utf-8")
    started = time.perf_counter()
    try:
        restoration_entry = protocol["models"]["restoration"]
        restoration, _, restoration_files = _load_model(restoration_entry, device)
        estimator, feature_mean, feature_std = _load_estimator(protocol, device)
        scenes, scene_records, noise_banks = _load_screen(protocol)
        group_ids = [int(record["group_id"]) for record in scene_records]
        metadata = {int(record["group_id"]): record for record in scene_records}
        rows: list[dict[str, Any]] = []
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            for replicate_index, noise_bank in enumerate(noise_banks, start=1):
                for look_index, look in enumerate(LOOKS):
                    for start in range(0, len(group_ids), 8):
                        end = min(start + 8, len(group_ids))
                        hr = torch.as_tensor(np.array(scenes[start:end], copy=True), device=device, dtype=torch.float32)
                        speckle = torch.as_tensor(np.array(noise_bank[start:end, look_index], copy=True), device=device, dtype=torch.float32)
                        observations = torch_forward_operator(hr) * speckle
                        true_looks = torch.full((end - start,), float(look), dtype=torch.float32, device=device)
                        predictions, estimated_looks = conditioned_batch_predictions(restoration, estimator, observations, true_looks, feature_mean, feature_std)
                        for local_index, group_id in enumerate(group_ids[start:end]):
                            record = metadata[group_id]
                            for method, batch_prediction in predictions.items():
                                metrics = evaluate_recovery(
                                    batch_prediction[local_index, 0].detach().cpu().numpy(),
                                    np.asarray(scenes[start + local_index, 0], dtype=np.float32),
                                    bright_regions=record.get("bright_regions", ()),
                                )
                                condition_looks = float(estimated_looks[local_index].cpu()) if method == "N4_estimated" else (float(look) if method == "N3_oracle" else (4.0 if method == "N3_fixed_l4" else float(WRONG_LOOK[look])))
                                rows.append({
                                    "method": method, "group_id": group_id, "scene_type": record["scene_type"],
                                    "generator_mode": record["generator_mode"], "look": look,
                                    "true_looks_label_only_for_estimator": look, "condition_looks": condition_looks,
                                    "estimated_looks": float(estimated_looks[local_index].cpu()),
                                    "noise_replicate": replicate_index, "restoration_seed": 20261205,
                                    "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False,
                                    **metrics,
                                })
        group_rows, summary_rows, bootstrap_rows = _aggregate_rows(rows, int(protocol["evaluation_rule"]["bootstrap"]["seed_base"]))
        _write_csv(OUTPUT_DIR / "per_group_draw_metrics.csv", rows)
        _write_csv(OUTPUT_DIR / "per_group_metrics.csv", group_rows)
        _write_csv(OUTPUT_DIR / "summary_by_method_look.csv", summary_rows)
        _write_csv(OUTPUT_DIR / "paired_group_bootstrap.csv", bootstrap_rows)
        runtime = {
            "elapsed_s": time.perf_counter() - started,
            "gpu_name": torch.cuda.get_device_name(device),
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
            "groups": len(group_ids), "looks": list(LOOKS), "noise_replicates": len(noise_banks),
            "methods": list(METHODS), "rows": len(rows), "group_rows": len(group_rows),
            "test_set_accessed": False, "test_set_used": False,
        }
        (OUTPUT_DIR / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        outputs = ("per_group_draw_metrics.csv", "per_group_metrics.csv", "summary_by_method_look.csv", "paired_group_bootstrap.csv", "runtime.json")
        manifest = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "protocol_path": protocol_file.relative_to(REPO).as_posix(), "protocol_sha256": protocol["protocol_sha256"],
            "source_sha256": protocol["source_sha256"], "environment": environment_record(), "git": git_record(),
            "n3_restoration_files": serializable_model_file_record(restoration_files),
            "n4_estimator": protocol["models"]["look_estimator"],
            "input_files": {
                "scene_bank": {"path": protocol["dataset"]["scene_bank"], "sha256": protocol["dataset"]["scene_bank_sha256"]},
                "scene_manifest": {"path": protocol["dataset"]["scene_manifest"], "sha256": protocol["dataset"]["scene_manifest_sha256"]},
                "cohort_manifest": {"path": protocol["dataset"]["cohort_manifest"], "sha256": protocol["dataset"]["cohort_manifest_sha256"]},
                **screen_noise_input_files(protocol["dataset"]["noise_replicates"]),
            },
            "outputs": {name: sha256_file(OUTPUT_DIR / name) for name in outputs},
            "groups": group_ids, "looks": list(LOOKS), "methods": list(METHODS),
            "selection_or_model_choice": True, "historical_phase_g_or_h_evaluation_text_scanned": True,
            "phase_h_values_used_for_phase_i_model_selection_or_analysis": False,
            "test_set_accessed": False, "test_set_used": False,
            "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
        }
        (OUTPUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return manifest
    except Exception as error:
        failure = {
            "error_type": type(error).__name__, "error": str(error),
            "test_set_accessed": False, "test_set_used": False,
            "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
        }
        (OUTPUT_DIR / "failure.json").write_text(json.dumps(failure, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    if not PROTOCOL_PATH.exists():
        frozen = freeze_protocol()
        print(json.dumps({"protocol": PROTOCOL_PATH.relative_to(REPO).as_posix(), "protocol_sha256": frozen["protocol_sha256"], "status": "FROZEN_BEFORE_EVALUATION"}, ensure_ascii=False))
    else:
        result = run()
        runtime = _read_json(OUTPUT_DIR / "runtime.json")
        print(json.dumps({"输出目录": OUTPUT_DIR.relative_to(REPO).as_posix(), "记录数": runtime["rows"], "协议SHA256": result["protocol_sha256"]}, ensure_ascii=False))
