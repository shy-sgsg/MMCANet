"""Freeze the one-time I3 diagnostic evaluation after N0-N3 checkpoints exist."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import group_role
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol, write_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
I3_TRAINING_PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i3_noise_conditioned_restoration_v1.json"
OUTPUT_PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i3_diagnostic_evaluation_v1.json"
RUNS = (
    ("N0", "i3_n0_l1_7k_s20261205", ("not_applicable",)),
    ("N1", "i3_n1_l4_7k_s20261205", ("not_applicable",)),
    ("N2", "i3_n2_mixed_unconditioned_7k_s20261205", ("not_applicable",)),
    ("N3", "i3_n3_mixed_oracle_conditioned_7k_s20261205", ("correct", "fixed_l4", "wrong")),
)
DATA_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data"
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
TRAINING_SHA = "62df453845eab5967d312a466f928172520ce53c646f7464b6cba84f472215a2"


def build_protocol() -> dict:
    if OUTPUT_PROTOCOL.exists():
        raise FileExistsError(OUTPUT_PROTOCOL)
    training_protocol = verify_frozen_protocol(I3_TRAINING_PROTOCOL)
    if training_protocol["protocol_sha256"] != TRAINING_SHA:
        raise ValueError("I3 training protocol differs from the frozen training run")
    scene_path = DATA_ROOT / "diagnostic_v2_scenes.npy"
    scene_manifest_path = DATA_ROOT / "diagnostic_v2_scenes.npy.manifest.json"
    noise_path = DATA_ROOT / "diagnostic_v2_fixed_speckle_linterp.npy"
    noise_manifest_path = DATA_ROOT / "diagnostic_v2_fixed_speckle_linterp.npy.manifest.json"
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    noise_manifest = json.loads(noise_manifest_path.read_text(encoding="utf-8"))
    group_ids = [int(record["group_id"]) for record in scene_manifest["records"]]
    if len(group_ids) != 256 or len(set(group_ids)) != 256 or any(group_role(group_id) != "i1_diagnostic_v2" for group_id in group_ids):
        raise ValueError("diagnostic cohort role/count mismatch")
    for manifest in (scene_manifest, noise_manifest):
        for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used"):
            if manifest.get(flag) is not False:
                raise ValueError(f"diagnostic data manifest must set {flag}=false")
    if scene_manifest.get("bank_sha256") != sha256_file(scene_path) or noise_manifest.get("bank_sha256") != sha256_file(noise_path):
        raise ValueError("diagnostic data manifest hash mismatch")
    models = []
    for model_id, run_name, condition_modes in RUNS:
        run_dir = RUN_ROOT / run_name
        manifest_path, config_path, runtime_path, checkpoint_path = (run_dir / name for name in ("manifest.json", "config.json", "runtime.json", "best.pt"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
        if manifest.get("protocol_sha256") != TRAINING_SHA or config.get("test_set_accessed") is not False or config.get("test_set_used") is not False:
            raise ValueError(f"{model_id} training provenance/test flags mismatch")
        if any(manifest.get(flag) is not False for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used")):
            raise ValueError(f"{model_id} manifest contains an access/usage flag")
        expected_checkpoint = manifest.get("input_files", {}).get("best_checkpoint", {}).get("sha256")
        observed_checkpoint = sha256_file(checkpoint_path)
        if expected_checkpoint != observed_checkpoint or runtime.get("checkpoint_sha256") != observed_checkpoint:
            raise ValueError(f"{model_id} checkpoint hash mismatch")
        if runtime.get("updates") != 7000:
            raise ValueError(f"{model_id} did not complete 7,000 updates")
        models.append({
            "model_id": model_id,
            "model_name": config["model_name"],
            "condition_modes": list(condition_modes),
            "run_dir": run_dir.relative_to(REPO).as_posix(),
            "training_protocol_sha256": TRAINING_SHA,
            "training_manifest_sha256": sha256_file(manifest_path),
            "effective_config_sha256": sha256_file(config_path),
            "runtime_sha256": sha256_file(runtime_path),
            "checkpoint_sha256": observed_checkpoint,
        })
    source_paths = (
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_protocol_evaluator.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_evaluation.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_metrics.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_models.py"),
        Path("experiments/phase_i_structure_speckle_20261202_code/phase_i_training.py"),
    )
    protocol = {
        "schema_version": 1,
        "protocol_id": "phase_i_i3_diagnostic_evaluation_v1",
        "phase": "I3",
        "objective": "在固定新诊断组及 L=1/2/3/4/6/8 噪声实现上比较 N0-N3，并将 N3 正确、固定 L4 与错误条件分开评价。",
        "status": "FROZEN_BEFORE_EVALUATION",
        "claims_boundary": "仅为合成全局归一化强度域诊断；N3 使用 oracle looks，不能作为盲恢复、噪声估计或真实 SAR 能力证据。",
        "device": "cuda",
        "batch_size": 8,
        "output_root": "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_diagnostic_eval_v1",
        "dataset": {
            "role": "i1_diagnostic_v2",
            "group_ids": group_ids,
            "scene_bank": scene_path.relative_to(REPO).as_posix(),
            "scene_bank_sha256": sha256_file(scene_path),
            "scene_manifest": scene_manifest_path.relative_to(REPO).as_posix(),
            "scene_manifest_sha256": sha256_file(scene_manifest_path),
            "noise_bank": noise_path.relative_to(REPO).as_posix(),
            "noise_bank_sha256": sha256_file(noise_path),
            "noise_manifest": noise_manifest_path.relative_to(REPO).as_posix(),
            "noise_manifest_sha256": sha256_file(noise_manifest_path),
            "looks": [1, 2, 3, 4, 6, 8],
        },
        "additional_evaluation_looks": [3, 6],
        "selection_or_model_choice": True,
        "evaluation_rule": {
            "all_models_all_looks": True,
            "N0_N1_N2_condition_modes": ["not_applicable"],
            "N3_condition_modes": ["correct", "fixed_l4", "wrong"],
            "group_is_inference_unit": True,
            "N4_trigger": "只有 N3 相对参数匹配 N2 的 oracle 条件增益在新诊断组上达到冻结可解释门槛时才另行设计 N4；不访问 final/test。",
        },
        "models": models,
        "training_protocol_sha256": TRAINING_SHA,
        "source_sha256": {path.name: sha256_file(REPO / path) for path in source_paths},
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    write_frozen_protocol(OUTPUT_PROTOCOL, protocol)
    return verify_frozen_protocol(OUTPUT_PROTOCOL)


if __name__ == "__main__":
    frozen = build_protocol()
    print(json.dumps({"protocol": OUTPUT_PROTOCOL.as_posix(), "protocol_sha256": frozen["protocol_sha256"], "models": len(frozen["models"]), "groups": len(frozen["dataset"]["group_ids"])}, ensure_ascii=False))
