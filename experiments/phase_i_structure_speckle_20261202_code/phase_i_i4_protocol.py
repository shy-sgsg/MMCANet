"""预注册 I4 容量匹配 SSDC 结构筛选及其训练配置。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import group_role
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol, write_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import count_parameters, estimate_conv_macs
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i4_structure_design_v1.json"
CONFIG_ROOT = REPO / "configs/phase_i/i4_v1"
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02"
DATA_ROOT = RUN_ROOT / "data"
COHORT_ROOT = DATA_ROOT / "phase_i_i5_cohorts_v1"
SCREEN_ROOT = COHORT_ROOT / "i1_screen_v2"
VARIANTS = (
    {"model_id": "C0", "run_name": "i4_c0_edsr_capacity_7k_s20261206", "model_name": "edsr", "channels": 32, "blocks": 8, "multiscale": False, "dual_branch": False, "conditioned": False, "mechanism": "容量匹配普通 EDSR"},
    {"model_id": "C1", "run_name": "i4_c1_multiscale_only_7k_s20261206", "model_name": "ssdc", "channels": 35, "blocks": 8, "multiscale": True, "dual_branch": False, "conditioned": False, "mechanism": "多尺度结构分支"},
    {"model_id": "C2", "run_name": "i4_c2_dual_branch_7k_s20261206", "model_name": "ssdc", "channels": 33, "blocks": 8, "multiscale": False, "dual_branch": True, "conditioned": False, "mechanism": "双分支结构与观测统计量交互"},
    {"model_id": "C3", "run_name": "i4_c3_dual_branch_oracle_7k_s20261206", "model_name": "ssdc", "channels": 33, "blocks": 8, "multiscale": False, "dual_branch": True, "conditioned": True, "mechanism": "双分支及 oracle log-L 输入"},
)
SOURCE_PATHS = (
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_i4_protocol.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_runner.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_training.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_models.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_metrics.py",
    "experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py",
)


def _require_false(record: dict[str, Any], label: str, flags: tuple[str, ...]) -> None:
    for flag in flags:
        if record.get(flag) is not False:
            raise ValueError(f"{label} must set {flag}=false")


def _manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_preflight(spec: dict[str, Any]) -> dict[str, int]:
    model = make_model(
        spec["model_name"], conditioned=spec["conditioned"], channels=spec["channels"], blocks=spec["blocks"],
        multiscale=spec["multiscale"], dual_branch=spec["dual_branch"],
    ).eval()
    parameters = count_parameters(model)
    with torch.inference_mode():
        image = torch.zeros(1, 1, 64, 64)
        output = model(image, torch.tensor([4.0])) if spec["conditioned"] else model(image)
    if output.shape != (1, 1, 128, 128) or not torch.isfinite(output).all():
        raise RuntimeError(f"{spec['model_id']} failed the ×2 finite-output preflight")
    macs = estimate_conv_macs(model, (1, 1, 64, 64), torch.device("cpu"))
    return {**parameters, "macs_lr64_forward": macs}


def _create_config(spec: dict[str, Any], protocol_sha256: str) -> dict[str, Any]:
    return {
        "name": spec["run_name"],
        "purpose": "i4_capacity_matched_structure_screen",
        "protocol_path": PROTOCOL.relative_to(REPO).as_posix(),
        "protocol_sha256": protocol_sha256,
        "run_root": RUN_ROOT.relative_to(REPO).as_posix(),
        "data_root": DATA_ROOT.relative_to(REPO).as_posix(),
        "train_role": "i1_train_v2",
        "train_count": 8192,
        "data_files": {
            "train_scenes": "train_v2_scenes.npy",
            "train_fixed_noise": "train_v2_fixed_speckle.npy",
            "selection_scenes": "selection_v2_scenes.npy",
            "selection_fixed_noise": "selection_v2_fixed_speckle.npy",
        },
        "model_name": spec["model_name"],
        "channels": spec["channels"],
        "blocks": spec["blocks"],
        "multiscale": spec["multiscale"],
        "dual_branch": spec["dual_branch"],
        "conditioned": spec["conditioned"],
        "embed_dim": 32,
        "seed": 20261206,
        "updates": 7000,
        "batch_size": 8,
        "learning_rate": 0.0003,
        "schedule_horizon_updates": 7000,
        "warmup_updates": 500,
        "selection_every": 500,
        "look_levels": [1, 2, 4, 8],
        "online_noise": True,
        "loss_name": "pixel",
        "loss_weights": {},
        "gradient_diagnostic_steps": [3500, 7000],
        "amp": True,
        "amp_initial_scale": 32768,
        "amp_growth_interval": 7000,
        "test_set_accessed": False,
        "test_set_used": False,
    }


def freeze_and_create_configs() -> dict[str, Any]:
    if PROTOCOL.exists():
        raise FileExistsError(PROTOCOL)
    if CONFIG_ROOT.exists() and any(CONFIG_ROOT.iterdir()):
        raise FileExistsError(f"I4 config directory is not empty: {CONFIG_ROOT}")
    train_scene = DATA_ROOT / "train_v2_scenes.npy"
    selection_scene = DATA_ROOT / "selection_v2_scenes.npy"
    selection_noise = DATA_ROOT / "selection_v2_fixed_speckle.npy"
    data_paths = (train_scene, selection_scene, selection_noise)
    if any(not path.is_file() for path in data_paths):
        raise FileNotFoundError("I4 train/selection inputs are incomplete")
    train_manifest_path = train_scene.with_suffix(train_scene.suffix + ".manifest.json")
    selection_manifest_path = selection_scene.with_suffix(selection_scene.suffix + ".manifest.json")
    selection_noise_manifest_path = selection_noise.with_suffix(selection_noise.suffix + ".manifest.json")
    train_manifest, selection_manifest, selection_noise_manifest = map(_manifest, (train_manifest_path, selection_manifest_path, selection_noise_manifest_path))
    history_flags = ("historical_confirmation_payload_accessed", "historical_confirmation_payload_used")
    for label, record in (("I4 train scene manifest", train_manifest), ("I4 Selection scene manifest", selection_manifest), ("I4 Selection noise manifest", selection_noise_manifest)):
        _require_false(record, label, ("test_set_accessed", "test_set_used", *history_flags))
    train_ids = [int(record["group_id"]) for record in train_manifest["records"]]
    selection_ids = [int(record["group_id"]) for record in selection_manifest["records"]]
    if len(train_ids) != 8192 or len(set(train_ids)) != 8192 or any(group_role(value) != "i1_train_v2" for value in train_ids):
        raise ValueError("I4 train role/count mismatch")
    if len(selection_ids) != 256 or len(set(selection_ids)) != 256 or any(group_role(value) != "i1_selection_v2" for value in selection_ids):
        raise ValueError("I4 Selection role/count mismatch")
    if set(train_ids) & set(selection_ids):
        raise ValueError("I4 train and Selection groups overlap")
    if train_manifest.get("bank_sha256") != sha256_file(train_scene) or selection_manifest.get("bank_sha256") != sha256_file(selection_scene) or selection_noise_manifest.get("bank_sha256") != sha256_file(selection_noise):
        raise ValueError("I4 train/Selection manifest hash mismatch")

    cohort_manifest_path = COHORT_ROOT / "cohort_manifest.json"
    cohort_manifest = _manifest(cohort_manifest_path)
    _require_false(cohort_manifest, "I4 Screen cohort manifest", ("test_set_accessed", "test_set_used"))
    screen = cohort_manifest["roles"]["i1_screen_v2"]
    screen_scene_manifest_path = REPO / screen["scene_manifest"]
    screen_scene_manifest = _manifest(screen_scene_manifest_path)
    _require_false(screen_scene_manifest, "I4 Screen scene manifest", ("test_set_accessed", "test_set_used", *history_flags))
    screen_ids = [int(record["group_id"]) for record in screen_scene_manifest["records"]]
    if len(screen_ids) != 512 or len(set(screen_ids)) != 512 or any(group_role(value) != "i1_screen_v2" for value in screen_ids):
        raise ValueError("I4 Screen role/count mismatch")
    noise_replicates = []
    for index, record in enumerate(screen["noise_replicates"], start=1):
        manifest_path = REPO / record["manifest_path"]
        manifest = _manifest(manifest_path)
        _require_false(manifest, f"I4 Screen noise replicate {index}", ("test_set_accessed", "test_set_used", *history_flags))
        if manifest.get("role") != "i1_screen_v2" or int(manifest.get("replicate", -1)) != index or manifest.get("group_ids") != screen_ids or manifest.get("looks_levels") != [1, 2, 3, 4, 6, 8]:
            raise ValueError(f"I4 Screen noise replicate {index} provenance mismatch")
        if manifest.get("bank_sha256") != sha256_file(REPO / record["bank_path"]):
            raise ValueError(f"I4 Screen noise replicate {index} bank hash mismatch")
        noise_replicates.append({**record, "protocol_order_replicate": index})

    counts = {spec["model_id"]: _model_preflight(spec) for spec in VARIANTS}
    base_parameters = counts["C0"]["total"]
    if any(abs(record["total"] - base_parameters) / base_parameters >= 0.02 for record in counts.values()):
        raise ValueError("I4 candidate parameter counts must match EDSR within 2%")
    protocol = {
        "schema_version": 1,
        "protocol_id": "phase_i_i4_structure_design_v1",
        "phase": "I4",
        "status": "FROZEN_BEFORE_TRAINING",
        "objective": "在参数量匹配的 2× 联合去斑/超分合成任务上筛查多尺度、双分支和 oracle looks 条件机制。",
        "claims_boundary": "7,000 更新、单 seed、Selection checkpoint 选择及 Screen 结构筛选；不作为充分训练强基线或独立 Final 晋级证据。输入是归一化 8-bit 表示域合成强度。",
        "training": {
            "train_role": "i1_train_v2", "train_group_count": 8192, "seed": 20261206,
            "updates": 7000, "batch_size": 8, "learning_rate": 0.0003,
            "schedule_horizon_updates": 7000, "warmup_updates": 500,
            "look_levels": [1, 2, 4, 8], "online_gamma_resampling": True,
            "gamma_parameterization": "shape=L, scale=1/L",
            "loss": "pixel L1", "selection_role": "i1_selection_v2", "selection_group_count": 256,
            "selection_looks": [1, 2, 4, 8], "checkpoint_selection_metric": "Selection PSNR",
            "selection_reused_in_prior_I1_I2_I3_work": True,
        },
        "data": {
            "train_scene_bank": {"path": train_scene.relative_to(REPO).as_posix(), "sha256": sha256_file(train_scene), "manifest": train_manifest_path.relative_to(REPO).as_posix(), "manifest_sha256": sha256_file(train_manifest_path)},
            "selection_scene_bank": {"path": selection_scene.relative_to(REPO).as_posix(), "sha256": sha256_file(selection_scene), "manifest": selection_manifest_path.relative_to(REPO).as_posix(), "manifest_sha256": sha256_file(selection_manifest_path)},
            "selection_noise_bank": {"path": selection_noise.relative_to(REPO).as_posix(), "sha256": sha256_file(selection_noise), "manifest": selection_noise_manifest_path.relative_to(REPO).as_posix(), "manifest_sha256": sha256_file(selection_noise_manifest_path)},
            "screen_role": "i1_screen_v2", "screen_group_count": 512,
            "screen_scene_manifest": screen_scene_manifest_path.relative_to(REPO).as_posix(), "screen_scene_manifest_sha256": sha256_file(screen_scene_manifest_path),
            "screen_noise_replicates": noise_replicates,
            "screen_cohort_manifest": cohort_manifest_path.relative_to(REPO).as_posix(), "screen_cohort_manifest_sha256": sha256_file(cohort_manifest_path),
        },
        "candidates": [{**spec, "preflight": counts[spec["model_id"]]} for spec in VARIANTS],
        "comparison_plan": {
            "C0_vs_C1": "多尺度分支增量",
            "C0_vs_C2": "双分支增量",
            "C2_vs_C3": "oracle looks 条件输入增量；C3 不是盲恢复",
            "C0": "容量匹配 EDSR 对照",
            "screen_looks": [1, 2, 3, 4, 6, 8],
            "screen_noise_replicates": 3,
            "primary_statistical_unit": "group after averaging 3 noise replicates within each look",
            "bootstrap": {"method": "paired group bootstrap with replacement", "resamples": 10000, "seed": 20261211, "interval": "percentile 95% CI"},
            "metrics": ["PSNR", "SSIM", "RMSE", "MAE", "edge_amplitude_mae", "edge_position_error_px", "edge_width_abs_error_px", "bright_point_pixel_mae", "bright_peak_abs_error", "false_bright_structure_rate", "flat_residual_noise_energy"],
        },
        "route_exclusions": {
            "C4_not_included": "I2 结构/辐射损失尚无独立 cohort 复核，组合 T4 在 Selection 失败；不将其作为已验证目标加入 SSDC。",
            "oracle_condition": "仅用于机制上界；N4 估计器尚未接入 SSDC。",
        },
        "preflight": {"device": "cpu", "input_shape": [1, 1, 64, 64], "all_variants_output_shape": [1, 1, 128, 128], "finite_output": True, "parameter_tolerance_relative": 0.02},
        "source_sha256": {Path(path).name: sha256_file(REPO / path) for path in SOURCE_PATHS},
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    frozen_hash = write_frozen_protocol(PROTOCOL, protocol)
    for spec in VARIANTS:
        config_path = CONFIG_ROOT / f"{spec['run_name']}.json"
        config = _create_config(spec, frozen_hash)
        with config_path.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    return verify_frozen_protocol(PROTOCOL)


if __name__ == "__main__":
    frozen = freeze_and_create_configs()
    print(json.dumps({"protocol_sha256": frozen["protocol_sha256"], "candidates": len(frozen["candidates"]), "screen_groups": frozen["data"]["screen_group_count"], "test_set_accessed": False, "test_set_used": False}, ensure_ascii=False))
