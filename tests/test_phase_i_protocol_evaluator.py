from __future__ import annotations

import csv
import json
import hashlib

import numpy as np
import pytest
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    canonical_json_bytes,
    sha256_file,
    write_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model


def _make_case(tmp_path, *, role="i1_diagnostic_v2", include_history_flags=True, looks=(1, 2, 4, 8)):
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import SOURCE_PATHS

    group_starts = {"i1_diagnostic_v2": 130_000_000, "i1_selection_v2": 120_000_000, "i1_final_v2": 150_000_000}
    group_ids = [group_starts[role] + 90, group_starts[role] + 91]
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    scene_path = data_dir / "scenes.npy"
    noise_path = data_dir / "noise.npy"
    scene_manifest_path = data_dir / "scenes.npy.manifest.json"
    noise_manifest_path = data_dir / "noise.npy.manifest.json"
    scenes = np.random.default_rng(7).uniform(0.05, 0.95, (2, 1, 20, 20)).astype(np.float32)
    noise = np.empty((2, len(looks), 1, 10, 10), dtype=np.float32)
    for index, look in enumerate(looks):
        noise[:, index] = np.random.default_rng(9000 + look).gamma(look, 1.0 / look, (2, 1, 10, 10))
    np.save(scene_path, scenes)
    np.save(noise_path, noise)
    scene_records = [
        {"group_id": group_id, "scene_type": "mixed", "generator_mode": "independent", "bright_regions": []}
        for group_id in group_ids
    ]
    scene_manifest = {
        "records": scene_records,
        "bank_sha256": sha256_file(scene_path),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    scene_manifest_path.write_text(json.dumps(scene_manifest), encoding="utf-8")
    noise_manifest = {
        "group_ids": group_ids,
        "looks_levels": list(looks),
        "bank_sha256": sha256_file(noise_path),
        "records": [{"group_id": group_id, "looks": look} for group_id in group_ids for look in looks],
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    noise_manifest_path.write_text(json.dumps(noise_manifest), encoding="utf-8")

    effective_config = {
        "model_name": "edsr",
        "conditioned": False,
        "channels": 8,
        "blocks": 1,
        "multiscale": True,
        "dual_branch": True,
        "embed_dim": 8,
        "seed": 23,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    run_dir = tmp_path / "runs" / "tiny_edsr"
    run_dir.mkdir(parents=True)
    effective_config_path = run_dir / "config.json"
    effective_config_path.write_text(json.dumps(effective_config, sort_keys=True), encoding="utf-8")
    model = make_model("edsr", channels=8, blocks=1)
    checkpoint_path = run_dir / "best.pt"
    torch.save({"state_dict": model.state_dict(), "config": effective_config, "step": 2}, checkpoint_path)
    training_protocol_sha = "a" * 64
    runtime_path = run_dir / "runtime.json"
    runtime_path.write_text(json.dumps({
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "best_step": 2,
        "test_set_accessed": False,
        "test_set_used": False,
    }), encoding="utf-8")
    raw_run_config = {
        "model_name": "edsr",
        "conditioned": False,
        "channels": 8,
        "blocks": 1,
        "seed": 23,
    }
    raw_run_config_path = tmp_path / "train_config.json"
    raw_run_config_path.write_text(json.dumps(raw_run_config, sort_keys=True), encoding="utf-8")
    manifest_configuration = {**raw_run_config, "command": "train --config train_config.json"}
    training_manifest = {
        "protocol_sha256": training_protocol_sha,
        "configuration": manifest_configuration,
        "configuration_sha256": hashlib.sha256(canonical_json_bytes(manifest_configuration)).hexdigest(),
        "input_files": {
            "run_config": {"path": str(raw_run_config_path), "sha256": sha256_file(raw_run_config_path)},
            "best_checkpoint": {"path": str(checkpoint_path), "sha256": sha256_file(checkpoint_path)},
            "runtime": {"path": str(runtime_path), "sha256": sha256_file(runtime_path)},
        },
        "test_set_accessed": False,
        "test_set_used": False,
    }
    if include_history_flags:
        training_manifest.update({
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False,
            "historical_phase_g_or_h_evaluation_payload_used": False,
        })
    training_manifest_path = run_dir / "manifest.json"
    training_manifest_path.write_text(json.dumps(training_manifest, sort_keys=True), encoding="utf-8")

    protocol_path = tmp_path / "protocol.json"
    output_root = tmp_path / "evaluation"
    protocol = {
        "protocol_id": "phase_i_evaluator_test_v1",
        "dataset": {
            "role": role,
            "scene_bank": str(scene_path),
            "scene_manifest": str(scene_manifest_path),
            "noise_bank": str(noise_path),
            "noise_manifest": str(noise_manifest_path),
            "group_ids": group_ids,
            "looks": list(looks),
            "scene_bank_sha256": sha256_file(scene_path),
            "scene_manifest_sha256": sha256_file(scene_manifest_path),
            "noise_bank_sha256": sha256_file(noise_path),
            "noise_manifest_sha256": sha256_file(noise_manifest_path),
        },
        "models": [{
            "model_id": "tiny_edsr",
            "run_dir": str(run_dir),
            "model_name": "edsr",
            "training_protocol_sha256": training_protocol_sha,
            "training_manifest_sha256": sha256_file(training_manifest_path),
            "effective_config_sha256": sha256_file(effective_config_path),
            "runtime_sha256": sha256_file(runtime_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "condition_modes": ["not_applicable"],
        }],
        "output_root": str(output_root),
        "batch_size": 2,
        "device": "cpu",
        "selection_or_model_choice": role == "i1_selection_v2",
        "source_sha256": {path.name: sha256_file(path) for path in SOURCE_PATHS},
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    additional_looks = [look for look in looks if look not in {1, 2, 4, 8}]
    if additional_looks:
        protocol["additional_evaluation_looks"] = additional_looks
    write_frozen_protocol(protocol_path, protocol)
    return protocol_path, protocol, output_root, run_dir, training_manifest_path


def test_protocol_evaluator_writes_group_metrics_and_frozen_manifest(tmp_path):
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol

    protocol_path, _, output_root, _, _ = _make_case(tmp_path)
    result = evaluate_protocol(protocol_path)
    assert result["rows"] == 8
    assert result["summary_rows"] == 4
    assert result["test_set_accessed"] is False
    assert result["test_set_used"] is False
    assert result["historical_confirmation_payload_accessed"] is False
    assert result["historical_confirmation_payload_used"] is False
    assert result["historical_phase_g_or_h_evaluation_payload_accessed"] is False
    assert result["historical_phase_g_or_h_evaluation_payload_used"] is False
    assert (output_root / "per_group_metrics.csv").is_file()
    assert (output_root / "summary_by_model_look.csv").is_file()
    assert (output_root / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        evaluate_protocol(protocol_path)


def test_protocol_evaluator_accepts_preregistered_l3_l6_noise_bank(tmp_path):
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol

    protocol_path, _, output_root, _, _ = _make_case(tmp_path, looks=(1, 2, 3, 4, 6, 8))
    result = evaluate_protocol(protocol_path)

    assert result["looks"] == [1, 2, 3, 4, 6, 8]
    assert result["rows"] == 12
    assert result["test_set_accessed"] is False
    assert result["test_set_used"] is False
    with (output_root / "per_group_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {int(row["look"]) for row in rows} == {1, 2, 3, 4, 6, 8}


def test_protocol_evaluator_rejects_source_change_before_writing(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path)
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    value["source_sha256"] = {key: "0" * 64 for key in value["source_sha256"]}
    protocol_path.unlink()
    write_frozen_protocol(protocol_path, {key: item for key, item in value.items() if key != "protocol_sha256"})
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="冻结 protocol"):
        evaluate_protocol(protocol_path)
    assert not output_root.exists()


def test_protocol_evaluator_rejects_look_axis_order_mismatch(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path)
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    value["dataset"]["looks"] = [8, 4, 2, 1]
    protocol_path.unlink()
    write_frozen_protocol(protocol_path, {key: item for key, item in value.items() if key != "protocol_sha256"})
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="look 轴顺序"):
        evaluate_protocol(protocol_path)
    assert not output_root.exists()


def test_protocol_evaluator_binds_effective_config_to_checkpoint(tmp_path):
    protocol_path, _, output_root, run_dir, _ = _make_case(tmp_path)
    effective_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    effective_config["seed"] = 999
    (run_dir / "config.json").write_text(json.dumps(effective_config, sort_keys=True), encoding="utf-8")
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="effective config SHA-256"):
        evaluate_protocol(protocol_path)
    assert (output_root / "failure.json").is_file()


def test_protocol_evaluator_rejects_missing_history_access_flags(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path, include_history_flags=False)
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="历史 payload 标记"):
        evaluate_protocol(protocol_path)
    assert (output_root / "failure.json").is_file()


def test_protocol_evaluator_binds_group_ids_to_declared_role(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path)
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    value["dataset"]["role"] = "i1_final_v2"
    protocol_path.unlink()
    write_frozen_protocol(protocol_path, {key: item for key, item in value.items() if key != "protocol_sha256"})
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="group role"):
        evaluate_protocol(protocol_path)
    assert not output_root.exists()


def test_final_cohort_cannot_be_used_for_model_choice(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path, role="i1_final_v2")
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    value["selection_or_model_choice"] = True
    protocol_path.unlink()
    write_frozen_protocol(protocol_path, {key: item for key, item in value.items() if key != "protocol_sha256"})
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="final cohort"):
        evaluate_protocol(protocol_path)
    assert not output_root.exists()


def test_protocol_rejects_phase_g_h_payload_access_flag(tmp_path):
    protocol_path, _, output_root, _, _ = _make_case(tmp_path)
    value = json.loads(protocol_path.read_text(encoding="utf-8"))
    value["historical_phase_g_or_h_evaluation_payload_accessed"] = True
    protocol_path.unlink()
    write_frozen_protocol(protocol_path, {key: item for key, item in value.items() if key != "protocol_sha256"})
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import evaluate_protocol
    with pytest.raises(ValueError, match="Phase G/H evaluation payload"):
        evaluate_protocol(protocol_path)
    assert not output_root.exists()
