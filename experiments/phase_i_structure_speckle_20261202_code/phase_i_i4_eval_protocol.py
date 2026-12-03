"""训练候选完成后，按三个固定 Screen 噪声副本冻结 I4 评价协议。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol, write_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
TRAIN_PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i4_structure_design_v1.json"
SESSION_DISCLOSURE = REPO / "experiments/phase_i_structure_speckle_20261202_run02/phase_i_session_access_disclosure_20261203.json"
SCREEN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/phase_i_i5_cohorts_v1/i1_screen_v2"
COHORT_MANIFEST = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/phase_i_i5_cohorts_v1/cohort_manifest.json"
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
PROTOCOL_ROOT = REPO / "protocols/mmcanet_phase_i"
EVALUATOR_SOURCES = (
    "phase_i_protocol_evaluator.py", "phase_i_data.py", "phase_i_evaluation.py",
    "phase_i_governance.py", "phase_i_metrics.py", "phase_i_models.py", "phase_i_training.py",
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def freeze_protocols() -> list[dict[str, Any]]:
    training_protocol = verify_frozen_protocol(TRAIN_PROTOCOL)
    cohort = _load(COHORT_MANIFEST)
    screen = cohort["roles"]["i1_screen_v2"]
    scene_bank = REPO / screen["scene_bank"]
    scene_manifest = REPO / screen["scene_manifest"]
    _require_false_flags(cohort, "I4 Screen cohort", ("test_set_accessed", "test_set_used"))
    scene_data = _load(scene_manifest)
    _require_false_flags(scene_data, "I4 Screen scene manifest", ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used"))
    group_ids = [int(record["group_id"]) for record in scene_data["records"]]
    if len(group_ids) != 512 or len(set(group_ids)) != 512:
        raise ValueError("I4 Screen must contain 512 unique groups")
    model_entries = []
    for candidate in training_protocol["candidates"]:
        run_dir = RUN_ROOT / candidate["run_name"]
        manifest_path, config_path, runtime_path, checkpoint_path = (run_dir / name for name in ("manifest.json", "config.json", "runtime.json", "best.pt"))
        if any(not path.is_file() for path in (manifest_path, config_path, runtime_path, checkpoint_path)):
            raise FileNotFoundError(f"I4 candidate incomplete: {candidate['model_id']}")
        run_manifest, config, runtime = map(_load, (manifest_path, config_path, runtime_path))
        _require_false_flags(run_manifest, f"{candidate['model_id']} training manifest", ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"))
        if run_manifest.get("protocol_sha256") != training_protocol["protocol_sha256"] or runtime.get("updates") != 7000 or runtime.get("checkpoint_sha256") != sha256_file(checkpoint_path):
            raise ValueError(f"{candidate['model_id']} training provenance mismatch")
        if config.get("test_set_accessed") is not False or config.get("test_set_used") is not False:
            raise ValueError(f"{candidate['model_id']} config test flags mismatch")
        model_entries.append({
            "model_id": candidate["model_id"],
            "model_name": config["model_name"],
            "condition_modes": ["correct"] if bool(config.get("conditioned")) else ["not_applicable"],
            "run_dir": run_dir.relative_to(REPO).as_posix(),
            "training_protocol_sha256": training_protocol["protocol_sha256"],
            "training_manifest_sha256": sha256_file(manifest_path),
            "effective_config_sha256": sha256_file(config_path),
            "runtime_sha256": sha256_file(runtime_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        })
    source_root = REPO / "experiments/phase_i_structure_speckle_20261202_code"
    source_hashes = {name: sha256_file(source_root / name) for name in EVALUATOR_SOURCES}
    protocols = []
    for replicate_index, replicate in enumerate(training_protocol["data"]["screen_noise_replicates"], start=1):
        if int(replicate["protocol_order_replicate"]) != replicate_index:
            raise ValueError("I4 Screen noise replicate order mismatch")
        noise_manifest_path = REPO / replicate["manifest_path"]
        noise_manifest = _load(noise_manifest_path)
        _require_false_flags(noise_manifest, f"I4 Screen noise replicate {replicate_index}", ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used"))
        if noise_manifest.get("role") != "i1_screen_v2" or int(noise_manifest.get("replicate", -1)) != replicate_index or noise_manifest.get("group_ids") != group_ids:
            raise ValueError(f"I4 Screen noise replicate {replicate_index} manifest mismatch")
        output_root = RUN_ROOT / f"i4_screen_eval_rep{replicate_index:02d}"
        protocol_path = PROTOCOL_ROOT / f"phase_i_i4_screen_evaluation_rep{replicate_index:02d}_v1.json"
        protocol = {
            "schema_version": 1,
            "protocol_id": f"phase_i_i4_screen_evaluation_rep{replicate_index:02d}_v1",
            "phase": "I4/I5-SCREEN",
            "status": "FROZEN_BEFORE_EVALUATION",
            "objective": "在相同 512 个 Screen 基础场景与固定噪声副本上比较 C0-C3，供 I4 机制筛选及 I5 候选决策。",
            "claims_boundary": "Screen 已用于 I1/I2/I3/N4/I4 模型选择；单 seed、7k 更新仅为结构筛选，不能替代独立 Final 或强基线正式晋级。C3 使用 oracle looks。",
            "session_access_disclosure": {"path": SESSION_DISCLOSURE.relative_to(REPO).as_posix(), "sha256": sha256_file(SESSION_DISCLOSURE), "historical_phase_g_or_h_evaluation_text_scanned": True, "phase_h_values_used_for_phase_i_selection": False},
            "device": "cuda",
            "batch_size": 8,
            "output_root": output_root.relative_to(REPO).as_posix(),
            "dataset": {
                "role": "i1_screen_v2", "group_ids": group_ids,
                "scene_bank": screen["scene_bank"], "scene_bank_sha256": screen["scene_bank_sha256"],
                "scene_manifest": screen["scene_manifest"], "scene_manifest_sha256": screen["scene_manifest_sha256"],
                "noise_bank": replicate["bank_path"], "noise_bank_sha256": replicate["bank_sha256"],
                "noise_manifest": replicate["manifest_path"], "noise_manifest_sha256": replicate["manifest_sha256"],
                "looks": [1, 2, 3, 4, 6, 8],
            },
            "additional_evaluation_looks": [3, 6],
            "selection_or_model_choice": True,
            "models": model_entries,
            "training_protocol_sha256": training_protocol["protocol_sha256"],
            "screen_noise_replicate": replicate_index,
            "source_sha256": source_hashes,
            "test_set_accessed": False, "test_set_used": False,
            "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
        }
        write_frozen_protocol(protocol_path, protocol)
        protocols.append(verify_frozen_protocol(protocol_path))
    return protocols


def _require_false_flags(record: dict[str, Any], label: str, flags: tuple[str, ...]) -> None:
    for flag in flags:
        if record.get(flag) is not False:
            raise ValueError(f"{label} must set {flag}=false")


if __name__ == "__main__":
    result = freeze_protocols()
    print(json.dumps([{"protocol_id": item["protocol_id"], "protocol_sha256": item["protocol_sha256"], "models": len(item["models"]), "groups": len(item["dataset"]["group_ids"])} for item in result], ensure_ascii=False, sort_keys=True))
