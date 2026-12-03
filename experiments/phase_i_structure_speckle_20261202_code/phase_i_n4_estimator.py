"""Train and evaluate an observation-only continuous Gamma-look estimator."""
from __future__ import annotations

import csv
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import LOOKS_LEVELS, group_role, torch_forward_operator
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import environment_record, git_record, sha256_file, verify_frozen_protocol, write_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_n4_look_estimator_v6.json"
RUN_DIR = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_look_estimator_v6"
TRAIN_SCENE = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/train_v2_scenes.npy"
TRAIN_SCENE_MANIFEST = Path(str(TRAIN_SCENE) + ".manifest.json")
TRAIN_NOISE = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/train_v2_fixed_speckle.npy"
TRAIN_NOISE_MANIFEST = Path(str(TRAIN_NOISE) + ".manifest.json")
COHORT_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/phase_i_i5_cohorts_v1"
COHORT_MANIFEST = COHORT_ROOT / "cohort_manifest.json"
SEED = 20261209
BATCH_SCENES = 128
BATCH_EXAMPLES = 512
FEATURE_NAMES = ("log1p_cv2_q25_low_gradient", "log1p_cv2_q50_low_gradient", "log1p_cv2_q75_low_gradient", "log1p_cv2_q90_low_gradient", "log1p_cv2_median_all", "log1p_cv2_mean_low_gradient", "log1p_gradient_q50_low_gradient", "median_local_mean_low_gradient")


class LookEstimator(nn.Module):
    def __init__(self, input_size: int = 8, hidden_size: int = 16):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def extract_features(observation: torch.Tensor) -> torch.Tensor:
    if observation.ndim != 4 or observation.shape[1] != 1 or not observation.is_floating_point():
        raise ValueError("observation must be floating [B,1,H,W]")
    if not torch.isfinite(observation).all() or min(observation.shape[-2:]) < 8:
        raise ValueError("observation must be finite and at least 8x8")
    padded = F.pad(observation, (3, 3, 3, 3), mode="reflect")
    local_mean = F.avg_pool2d(padded, 7, stride=1).clamp_min(1e-4)
    local_second = F.avg_pool2d(F.pad(observation.square(), (3, 3, 3, 3), mode="reflect"), 7, stride=1)
    cv2 = (local_second - local_mean.square()).clamp_min(1e-8) / local_mean.square()
    dx = F.pad(observation[..., 1:] - observation[..., :-1], (0, 1, 0, 0), mode="replicate")
    dy = F.pad(observation[..., 1:, :] - observation[..., :-1, :], (0, 0, 0, 1), mode="replicate")
    gradient = F.avg_pool2d(F.pad(dx.square() + dy.square(), (3, 3, 3, 3), mode="reflect"), 7, stride=1) / local_mean.square()
    batch = observation.shape[0]
    cv_flat = cv2.flatten(1)
    grad_flat = gradient.flatten(1)
    mean_flat = local_mean.flatten(1)
    keep = max(1, int(cv_flat.shape[1] * 0.25))
    low_indices = torch.argsort(grad_flat, dim=1)[:, :keep]
    cv_low = cv_flat.gather(1, low_indices)
    grad_low = grad_flat.gather(1, low_indices)
    mean_low = mean_flat.gather(1, low_indices)
    quantiles = torch.quantile(cv_low, torch.tensor([0.25, 0.5, 0.75, 0.9], device=observation.device, dtype=observation.dtype), dim=1).transpose(0, 1)
    features = torch.cat((
        torch.log1p(quantiles),
        torch.log1p(torch.quantile(cv_flat, 0.5, dim=1)[:, None]),
        torch.log1p(cv_low.mean(dim=1, keepdim=True)),
        torch.log1p(torch.quantile(grad_low, 0.5, dim=1)[:, None]),
        torch.quantile(mean_low, 0.5, dim=1)[:, None],
    ), dim=1)
    if features.shape != (batch, len(FEATURE_NAMES)) or not torch.isfinite(features).all():
        raise RuntimeError("look feature extraction returned invalid values")
    return features


def freeze_protocol() -> dict[str, Any]:
    if PROTOCOL.exists():
        raise FileExistsError(PROTOCOL)
    training_scene_manifest = json.loads(TRAIN_SCENE_MANIFEST.read_text(encoding="utf-8"))
    training_noise_manifest = json.loads(TRAIN_NOISE_MANIFEST.read_text(encoding="utf-8"))
    cohort_manifest = json.loads(COHORT_MANIFEST.read_text(encoding="utf-8"))
    screen = cohort_manifest["roles"]["i1_screen_v2"]
    source = Path(__file__)
    protocol = {
        "schema_version": 1,
        "protocol_id": "phase_i_n4_look_estimator_v6",
        "phase": "I3-N4",
        "status": "FROZEN_BEFORE_ESTIMATOR_TRAINING",
        "objective": "仅从含噪 LR 观测特征估计连续 L；训练在 I1 train 内按场景组拆分，独立 Screen 评价估计误差。",
        "claims_boundary": "估计器只利用 Gamma 合成、固定 PSF/下采样及当前生成器分布；不宣称对真实 SAR 或未知退化有效。",
        "features": {"names": list(FEATURE_NAMES), "window": 7, "homogeneous_selection": "per image lowest 25% normalized local gradient-energy windows", "statistics": "local coefficient-of-variation squared and normalized gradient derived only from observation", "target": "continuous log(L); inference Lhat=exp(prediction) clipped to [1,8]"},
        "training": {"train_group_count": 8192, "look_levels": list(LOOKS_LEVELS), "scene_group_split": "80/20 deterministic split by base group before expanding looks", "seed": SEED, "split_seed": SEED, "hidden_size": 16, "optimizer": "Adam", "learning_rate": 0.01, "batch_examples": BATCH_EXAMPLES, "epochs_max": 100, "early_stopping_patience": 10, "selection_metric": "validation log-L RMSE", "device": "cuda", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
        "train_data": {"scene_bank": TRAIN_SCENE.relative_to(REPO).as_posix(), "scene_bank_sha256": sha256_file(TRAIN_SCENE), "scene_manifest": TRAIN_SCENE_MANIFEST.relative_to(REPO).as_posix(), "scene_manifest_sha256": sha256_file(TRAIN_SCENE_MANIFEST), "noise_bank": TRAIN_NOISE.relative_to(REPO).as_posix(), "noise_bank_sha256": sha256_file(TRAIN_NOISE), "noise_manifest": TRAIN_NOISE_MANIFEST.relative_to(REPO).as_posix(), "noise_manifest_sha256": sha256_file(TRAIN_NOISE_MANIFEST), "scene_manifest_role": training_scene_manifest.get("role"), "noise_model": training_noise_manifest.get("noise_model")},
        "screen_data": {"role": "i1_screen_v2", "cohort_manifest": COHORT_MANIFEST.relative_to(REPO).as_posix(), "cohort_manifest_sha256": sha256_file(COHORT_MANIFEST), "scene_bank": screen["scene_bank"], "scene_bank_sha256": screen["scene_bank_sha256"], "scene_manifest": screen["scene_manifest"], "scene_manifest_sha256": screen["scene_manifest_sha256"], "noise_replicates": screen["noise_replicates"], "looks": [1, 2, 3, 4, 6, 8]},
        "determinism": {"torch_use_deterministic_algorithms": True, "cublas_workspace_config": ":4096:8"},
        "outputs": {"run_dir": RUN_DIR.relative_to(REPO).as_posix()},
        "evaluation_rule": {"screen_is_selection_data": True, "final_role_accessed": False, "report_by_true_L_and_noise_replicate": True, "metrics": ["logL_RMSE", "logL_MAE", "L_absolute_error", "L_relative_error", "exact_training_level_accuracy_for_seen_L", "nearest_training_logL_quantization_error"], "no_promotion_from_estimator_fit_or_selection_accuracy_alone": True, "statistical_unit": "base scene group after averaging three noise replicates within each true L", "bootstrap": {"method": "paired group bootstrap with replacement", "resamples": 10000, "seed": 20261210, "interval": "percentile 95% CI"}},
        "test_set_accessed": False, "test_set_used": False,
        "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
        "source_sha256": {"phase_i_n4_estimator.py": sha256_file(source), "phase_i_data.py": sha256_file(REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py"), "phase_i_governance.py": sha256_file(REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py")},
    }
    write_frozen_protocol(PROTOCOL, protocol)
    return verify_frozen_protocol(PROTOCOL)


def _require_false_flags(record: dict[str, Any], label: str) -> None:
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used"):
        if record.get(flag) is not False:
            raise ValueError(f"{label} must set {flag}=false")


def validate_screen_noise_manifest(
    manifest: dict[str, Any],
    protocol_record: dict[str, Any],
    expected_replicate: int,
    group_ids: list[int],
    looks: list[int],
) -> None:
    _require_false_flags(manifest, "I5 Screen noise manifest")
    if manifest.get("role") != "i1_screen_v2":
        raise ValueError("I5 Screen noise role mismatch")
    if manifest.get("bank_path") != protocol_record.get("bank_path") or manifest.get("bank_sha256") != protocol_record.get("bank_sha256"):
        raise ValueError("I5 Screen noise bank path/hash mismatch")
    if int(manifest.get("replicate", -1)) != int(expected_replicate):
        raise ValueError("I5 Screen noise replicate mismatch")
    if manifest.get("group_ids") != group_ids or manifest.get("looks_levels") != looks:
        raise ValueError("I5 Screen noise group/look mismatch")


def screen_noise_input_files(replicates: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for index, record in enumerate(replicates, start=1):
        result[f"screen_noise_rep{index:02d}_bank"] = {"path": record["bank_path"], "sha256": record["bank_sha256"]}
        result[f"screen_noise_rep{index:02d}_manifest"] = {"path": record["manifest_path"], "sha256": record["manifest_sha256"]}
    return result


def _load_bank(path: Path, expected_hash: str, shape: tuple[int, ...]) -> np.ndarray:
    if sha256_file(path) != expected_hash:
        raise ValueError(f"input bank hash mismatch: {path}")
    values = np.load(path, mmap_mode="r")
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"invalid input bank: {path}")
    return values


def _collect_train_features(protocol: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray, list[int]]:
    data = protocol["train_data"]
    scenes = _load_bank(REPO / data["scene_bank"], data["scene_bank_sha256"], (8192, 1, 128, 128))
    noise = _load_bank(REPO / data["noise_bank"], data["noise_bank_sha256"], (8192, 4, 1, 64, 64))
    scene_manifest_path = REPO / data["scene_manifest"]
    noise_manifest_path = REPO / data["noise_manifest"]
    if sha256_file(scene_manifest_path) != data["scene_manifest_sha256"] or sha256_file(noise_manifest_path) != data["noise_manifest_sha256"]:
        raise ValueError("N4 estimator training data manifest hash mismatch")
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    noise_manifest = json.loads(noise_manifest_path.read_text(encoding="utf-8"))
    _require_false_flags(scene_manifest, "training scene manifest")
    _require_false_flags(noise_manifest, "training noise manifest")
    group_ids = [int(record["group_id"]) for record in scene_manifest["records"]]
    if len(group_ids) != 8192 or len(set(group_ids)) != 8192 or any(group_role(value) != "i1_train_v2" for value in group_ids) or noise_manifest.get("group_ids") != group_ids or noise_manifest.get("looks_levels") != list(LOOKS_LEVELS):
        raise ValueError("N4 estimator training role/group/look mismatch")
    features = np.empty((8192 * 4, len(FEATURE_NAMES)), dtype=np.float32)
    labels = np.tile(np.log(np.asarray(LOOKS_LEVELS, dtype=np.float32)), 8192)
    cursor = 0
    for start in range(0, 8192, BATCH_SCENES):
        end = min(start + BATCH_SCENES, 8192)
        hr = torch.as_tensor(np.array(scenes[start:end], copy=True), device=device, dtype=torch.float32)
        speckle = torch.as_tensor(np.array(noise[start:end], copy=True), device=device, dtype=torch.float32)
        clean_lr = torch_forward_operator(hr)
        observations = (clean_lr[:, None] * speckle).reshape(-1, 1, 64, 64)
        with torch.inference_mode():
            current = extract_features(observations).cpu().numpy()
        features[cursor:cursor + len(current)] = current
        cursor += len(current)
    if cursor != len(features) or not np.isfinite(features).all():
        raise RuntimeError("N4 estimator training feature coverage failure")
    return features, labels, group_ids


def _screen_estimator(protocol: dict[str, Any], model: LookEstimator, mean_tensor: torch.Tensor, std_tensor: torch.Tensor, device: torch.device) -> list[dict[str, Any]]:
    data = protocol["screen_data"]
    scene = REPO / data["scene_bank"]
    scenes = _load_bank(scene, data["scene_bank_sha256"], (512, 1, 128, 128))
    cohort_manifest_path = REPO / data["cohort_manifest"]
    scene_manifest_path = REPO / data["scene_manifest"]
    if sha256_file(cohort_manifest_path) != data["cohort_manifest_sha256"] or sha256_file(scene_manifest_path) != data["scene_manifest_sha256"]:
        raise ValueError("I5 Screen cohort/scene manifest hash mismatch")
    cohort_manifest = json.loads(cohort_manifest_path.read_text(encoding="utf-8"))
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    for flag in ("test_set_accessed", "test_set_used"):
        if cohort_manifest.get(flag) is not False:
            raise ValueError(f"I5 cohort manifest must set {flag}=false")
    _require_false_flags(scene_manifest, "I5 Screen scene manifest")
    group_ids = [int(record["group_id"]) for record in scene_manifest["records"]]
    if len(group_ids) != 512 or any(group_role(group_id) != "i1_screen_v2" for group_id in group_ids):
        raise ValueError("I5 Screen group role/count mismatch")
    meta = {int(row["group_id"]): row for row in scene_manifest["records"]}
    rows: list[dict[str, Any]] = []
    levels = data["looks"]
    model.eval()
    with torch.inference_mode():
        for replicate_index, replicate in enumerate(data["noise_replicates"], start=1):
            noise_path = REPO / replicate["bank_path"]
            noise_manifest_path = REPO / replicate["manifest_path"]
            if sha256_file(noise_manifest_path) != replicate["manifest_sha256"]:
                raise ValueError("I5 Screen noise manifest hash mismatch")
            noise_manifest = json.loads(noise_manifest_path.read_text(encoding="utf-8"))
            validate_screen_noise_manifest(noise_manifest, replicate, replicate_index, group_ids, levels)
            noise = _load_bank(noise_path, replicate["bank_sha256"], (512, 6, 1, 64, 64))
            for start in range(0, 512, BATCH_SCENES):
                end = min(start + BATCH_SCENES, 512)
                hr = torch.as_tensor(np.array(scenes[start:end], copy=True), device=device, dtype=torch.float32)
                speckle = torch.as_tensor(np.array(noise[start:end], copy=True), device=device, dtype=torch.float32)
                clean_lr = torch_forward_operator(hr)
                observations = (clean_lr[:, None] * speckle).reshape(-1, 1, 64, 64)
                feature = extract_features(observations)
                predicted_log = model((feature - mean_tensor) / std_tensor).clamp(0.0, math.log(8.0))
                estimated_looks = torch.exp(predicted_log).cpu().numpy().reshape(end - start, len(levels))
                for local_index, group_id in enumerate(scene_manifest["records"][start:end]):
                    group = int(group_id["group_id"])
                    for look_index, look in enumerate(levels):
                        estimate = float(estimated_looks[local_index, look_index])
                        nearest = min(LOOKS_LEVELS, key=lambda level: abs(math.log(level) - math.log(estimate)))
                        rows.append({"group_id": group, "scene_type": meta[group]["scene_type"], "generator_mode": meta[group]["generator_mode"], "noise_replicate": replicate_index, "true_looks": int(look), "estimated_looks": estimate, "logL_error": math.log(estimate) - math.log(look), "absolute_logL_error": abs(math.log(estimate) - math.log(look)), "absolute_L_error": abs(estimate - look), "relative_L_error": abs(estimate - look) / look, "nearest_training_level": int(nearest), "nearest_training_logL_distance": abs(math.log(nearest) - math.log(look)), "exact_training_level_match": int(nearest == look) if look in LOOKS_LEVELS else None, "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False})
    return rows


def run() -> dict[str, Any]:
    protocol = verify_frozen_protocol(PROTOCOL)
    if protocol["source_sha256"].get("phase_i_n4_estimator.py") != sha256_file(Path(__file__)):
        raise ValueError("N4 estimator source hash differs from protocol")
    if RUN_DIR.exists():
        raise FileExistsError(RUN_DIR)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("N4 deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 before process start")
    if not torch.cuda.is_available():
        raise RuntimeError("N4 estimator protocol requires CUDA")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    started = time.perf_counter()
    RUN_DIR.mkdir(parents=True)
    (RUN_DIR / "protocol.json").write_bytes(PROTOCOL.read_bytes())
    (RUN_DIR / "command.txt").write_text("CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n AISAR python -m experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_estimator\n", encoding="utf-8")
    features, labels, group_ids = _collect_train_features(protocol, device)
    permutation = np.random.default_rng(SEED).permutation(len(group_ids))
    split = int(len(group_ids) * 0.8)
    train_groups = sorted(int(value) for value in permutation[:split])
    valid_groups = sorted(int(value) for value in permutation[split:])
    train_rows = np.asarray([group * 4 + look for group in train_groups for look in range(4)], dtype=np.int64)
    valid_rows = np.asarray([group * 4 + look for group in valid_groups for look in range(4)], dtype=np.int64)
    feature_mean = features[train_rows].mean(axis=0, dtype=np.float64).astype(np.float32)
    feature_std = features[train_rows].std(axis=0, dtype=np.float64).astype(np.float32).clip(1e-6)
    scaled = (features - feature_mean) / feature_std
    x = torch.as_tensor(scaled, device=device)
    y = torch.as_tensor(labels, device=device)
    model = LookEstimator().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rng = np.random.default_rng(SEED + 1)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    log_rows = []
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, 101):
        model.train()
        order = rng.permutation(train_rows)
        train_losses = []
        for start in range(0, len(order), BATCH_EXAMPLES):
            indices = torch.as_tensor(order[start:start + BATCH_EXAMPLES], device=device)
            prediction = model(x[indices])
            loss = torch.mean((prediction - y[indices]) ** 2)
            if not torch.isfinite(loss):
                raise FloatingPointError("N4 estimator training produced nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.inference_mode():
            valid_index = torch.as_tensor(valid_rows, device=device)
            valid_prediction = model(x[valid_index])
            valid_error = valid_prediction - y[valid_index]
            valid_loss = float(torch.mean(valid_error.square()).cpu())
            valid_mae = float(torch.mean(valid_error.abs()).cpu())
        log_rows.append({"epoch": epoch, "train_mse": float(np.mean(train_losses)), "validation_logL_mse": valid_loss, "validation_logL_mae": valid_mae, "elapsed_s": time.perf_counter() - started})
        if valid_loss < best_loss - 1e-8:
            best_loss = valid_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= 10:
            break
    if best_state is None:
        raise RuntimeError("N4 estimator did not produce a finite validation checkpoint")
    model.load_state_dict(best_state, strict=True)
    mean_tensor = torch.as_tensor(feature_mean, device=device)
    std_tensor = torch.as_tensor(feature_std, device=device)
    checkpoint_path = RUN_DIR / "best.pt"
    torch.save({"state_dict": best_state, "feature_mean": feature_mean, "feature_std": feature_std, "best_epoch": best_epoch, "seed": SEED, "feature_names": FEATURE_NAMES}, checkpoint_path)
    with (RUN_DIR / "train_log.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(log_rows[0]))
        writer.writeheader()
        writer.writerows(log_rows)
    screen_rows = _screen_estimator(protocol, model, mean_tensor, std_tensor, device)
    with (RUN_DIR / "screen_estimator_eval.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(screen_rows[0]))
        writer.writeheader()
        writer.writerows(screen_rows)
    runtime = {"seed": SEED, "train_groups": len(train_groups), "validation_groups": len(valid_groups), "training_examples": len(train_rows), "validation_examples": len(valid_rows), "best_epoch": best_epoch, "best_validation_logL_rmse": math.sqrt(best_loss), "elapsed_s": time.perf_counter() - started, "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device), "checkpoint_sha256": sha256_file(checkpoint_path), "screen_rows": len(screen_rows), "screen_groups": 512, "screen_noise_replicates": 3, "screen_looks": [1, 2, 3, 4, 6, 8], "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"], "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False}
    (RUN_DIR / "runtime.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {"validation_by_true_looks": {}, "screen_by_true_looks": {}}
    with torch.inference_mode():
        valid_predictions = model(torch.as_tensor(scaled[valid_rows], device=device)).clamp(0.0, math.log(8.0)).cpu().numpy()
    validation_rows = [dict(true_looks=int(round(math.exp(float(labels[index])))), estimated_looks=float(math.exp(prediction))) for index, prediction in zip(valid_rows, valid_predictions)]
    for role, source_rows in (("validation_by_true_looks", validation_rows), ("screen_by_true_looks", screen_rows)):
        for look in sorted({int(row["true_looks"]) for row in source_rows}):
            subset = [row for row in source_rows if int(row["true_looks"]) == look]
            if role == "validation_by_true_looks":
                errors = [math.log(row["estimated_looks"]) - math.log(look) for row in subset]
                l_errors = [row["estimated_looks"] - look for row in subset]
                summary[role][str(look)] = {"n": len(subset), "logL_rmse": math.sqrt(float(np.mean(np.square(errors)))), "logL_mae": float(np.mean(np.abs(errors))), "L_mae": float(np.mean(np.abs(l_errors)))}
            else:
                errors = [float(row["logL_error"]) for row in subset]
                summary[role][str(look)] = {"n": len(subset), "logL_rmse": math.sqrt(float(np.mean(np.square(errors)))), "logL_mae": float(np.mean(np.abs(errors))), "L_mae": float(np.mean([float(row["absolute_L_error"]) for row in subset])), "exact_training_level_accuracy": float(np.mean([int(row["exact_training_level_match"]) for row in subset])) if look in LOOKS_LEVELS else None, "nearest_training_logL_distance_mean": float(np.mean([float(row["nearest_training_logL_distance"]) for row in subset]))}
    (RUN_DIR / "estimator_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol_path": PROTOCOL.relative_to(REPO).as_posix(), "protocol_sha256": protocol["protocol_sha256"],
        "environment": environment_record(), "git": git_record(),
        "input_files": {"train_scene_bank": {"path": protocol["train_data"]["scene_bank"], "sha256": protocol["train_data"]["scene_bank_sha256"]}, "train_scene_manifest": {"path": protocol["train_data"]["scene_manifest"], "sha256": protocol["train_data"]["scene_manifest_sha256"]}, "train_noise_bank": {"path": protocol["train_data"]["noise_bank"], "sha256": protocol["train_data"]["noise_bank_sha256"]}, "train_noise_manifest": {"path": protocol["train_data"]["noise_manifest"], "sha256": protocol["train_data"]["noise_manifest_sha256"]}, "screen_scene_bank": {"path": protocol["screen_data"]["scene_bank"], "sha256": protocol["screen_data"]["scene_bank_sha256"]}, "cohort_manifest": {"path": protocol["screen_data"]["cohort_manifest"], "sha256": protocol["screen_data"]["cohort_manifest_sha256"]}, **screen_noise_input_files(protocol["screen_data"]["noise_replicates"])},
        "outputs": {name: sha256_file(RUN_DIR / name) for name in ("best.pt", "train_log.csv", "runtime.json", "screen_estimator_eval.csv", "estimator_summary.json")},
        "source_sha256": protocol["source_sha256"],
        "train_group_ids": [int(group_ids[index]) for index in train_groups], "validation_group_ids": [int(group_ids[index]) for index in valid_groups],
        "screen_group_count": 512, "screen_selection_data": True,
        "test_set_accessed": False, "test_set_used": False,
        "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    (RUN_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return {"runtime": runtime, "summary": summary, "manifest_sha256": sha256_file(RUN_DIR / "manifest.json")}


if __name__ == "__main__":
    protocol = freeze_protocol() if not PROTOCOL.exists() else verify_frozen_protocol(PROTOCOL)
    try:
        result = run()
    except Exception as error:
        if RUN_DIR.exists() and not (RUN_DIR / "failure.json").exists():
            (RUN_DIR / "failure.json").write_text(json.dumps({"status": "FAILED", "exception_type": type(error).__name__, "exception_message": str(error), "traceback": traceback.format_exc(), "test_set_accessed": False, "test_set_used": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    print(json.dumps({"protocol_sha256": protocol["protocol_sha256"], **result}, ensure_ascii=False))
