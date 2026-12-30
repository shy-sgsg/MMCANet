from __future__ import annotations

import hashlib
import json

import pytest

from scripts import phase_l_l6_formal_v1 as l6
from scripts import phase_l_l6_freeze_recovery_v1 as recovery
from scripts.phase_l_l6_freeze_recovery_v1 import (
    audit_run_checkpoint_compatible,
    audit_training_log,
    evaluate_matrix,
    finalize_matrix,
    verify_source_closure,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_source_closure_accepts_independently_bound_stage_dependencies():
    outer = {"shared.py": "same", "outer_only.py": "outer"}
    stage = {"shared.py": "same", "stage_only.py": "stage"}
    result = verify_source_closure(outer, outer.copy(), stage, stage.copy())
    assert result["common_source_count"] == 1
    assert result["outer_only_source_paths"] == ["outer_only.py"]
    assert result["stage_only_source_paths"] == ["stage_only.py"]


def test_source_closure_rejects_stage_source_changed_since_its_manifest():
    outer = {"shared.py": "same"}
    saved_stage = {"shared.py": "same", "stage_only.py": "old"}
    current_stage = {"shared.py": "same", "stage_only.py": "new"}
    with pytest.raises(ValueError, match="训练stage源码哈希与当前源码不一致"):
        verify_source_closure(outer, outer.copy(), saved_stage, current_stage)


def test_source_closure_rejects_mismatch_for_shared_paths():
    outer = {"shared.py": "outer"}
    stage = {"shared.py": "stage", "stage_only.py": "stage-only"}
    with pytest.raises(ValueError, match="共同源码哈希不一致"):
        verify_source_closure(outer, outer.copy(), stage, stage.copy())


@pytest.mark.parametrize(
    "log_text, message",
    [
        ("update,loss,gradient_norm,learning_rate,elapsed_s\n1,0.1,0.2,0.001,1\n",
         "更新记录不完整或顺序错误"),
        ("update,loss,gradient_norm,learning_rate,elapsed_s\n1,NaN,0.2,0.001,1\n100,0.1,0.2,0.001,2\n",
         "含NaN/Inf"),
    ],
)
def test_training_log_audit_rejects_missing_updates_and_nonfinite_values(tmp_path, log_text, message):
    path = tmp_path / "train_log.csv"
    path.write_text(log_text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        audit_training_log(path, expected_updates=100, log_every=100)


def test_finalize_matrix_preserves_original_and_freezes_only_audited_fake_runs(tmp_path, monkeypatch):
    protocol = l6.validate_protocol()
    outer_sources = l6._source_hashes()
    stage_sources = l6._training_source_hashes()
    seeds = [int(seed) for seed in protocol["training"]["paired_seeds"]]
    methods = list(l6.METHOD_IDS)
    updates = int(protocol["training"]["common_updates_per_method"])
    stage_updates = [int(value) for value in protocol["training"]["dn_sr_stage_updates"]]
    matrix_config = {
        "batch_size": 64,
        "blocks": 8,
        "device": "cuda",
        "evaluation_accessed": False,
        "features": 32,
        "learning_rate": 3e-4,
        "methods": methods,
        "paired_seeds": seeds,
        "protocol_sha256": l6._sha256(l6.PROTOCOL_PATH),
        "source_sha256": outer_sources,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "updates": updates,
        "use_amp": True,
    }
    config_hash = hashlib.sha256(
        json.dumps(matrix_config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    _write_json(tmp_path / "training_config.json", {"config": matrix_config, "config_sha256": config_hash})
    selection_manifest = {
        "role": "development_l1_formal",
        "evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(tmp_path / "development_selection_manifest.json", selection_manifest)

    completed = []
    run_records = {}
    for method_id in methods:
        for seed in seeds:
            run_key = f"{method_id}_s{seed}"
            run_dir = l6._run_dir_for(tmp_path, method_id, seed)
            is_dnsr = method_id.startswith("dnsr_")
            stage_names = ("stage1_denoiser", "stage2_super_resolution") if is_dnsr else ("",)
            freeze_names = ("stage1_checkpoint_freeze", "stage2_checkpoint_freeze") if is_dnsr else ("checkpoint_freeze",)
            budgets = stage_updates if is_dnsr else [updates]
            freeze_records = []
            for index, (stage_name, budget) in enumerate(zip(stage_names, budgets)):
                stage_dir = run_dir / stage_name if stage_name else run_dir
                stage_seed = seed + index if is_dnsr else seed
                config = {
                    "updates": budget,
                    "seed": stage_seed,
                    "batch_size": 64,
                    "learning_rate": 3e-4,
                    "device": "cuda",
                    "amp_enabled": True,
                    "log_every": 100,
                }
                config_path = stage_dir / "config.json"
                _write_json(config_path, config)
                config_hash_stage = _hash(config_path)
                checkpoint_path = stage_dir / "checkpoints/best.pt"
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                checkpoint_path.write_bytes(f"fake-{run_key}-{stage_name}".encode())
                runtime = {
                    "status": "complete",
                    "completed_updates": budget,
                    "best_selection_psnr_db": 20.0 + len(completed) / 100.0 + index / 1000.0,
                    "elapsed_s": 1.0,
                    "updates_per_second": float(budget),
                }
                stage_manifest = {
                    "run_id": stage_dir.name,
                    "status": "complete",
                    "seed": stage_seed,
                    "configured_updates": budget,
                    "completed_updates": budget,
                    "config_sha256": config_hash_stage,
                    "runtime": runtime,
                    "source_sha256": stage_sources,
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
                manifest_path = stage_dir / "manifest.json"
                _write_json(manifest_path, stage_manifest)
                freeze = {
                    "checkpoint": "checkpoints/best.pt",
                    "checkpoint_sha256": _hash(checkpoint_path),
                    "config_sha256": config_hash_stage,
                    "manifest_sha256": _hash(manifest_path),
                    "run_id": stage_dir.name,
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
                _write_json(stage_dir / "checkpoint_freeze.json", freeze)
                _write_json(stage_dir / "runtime.json", runtime)
                log_steps = [1, *range(100, budget + 1, 100)]
                if log_steps[-1] != budget:
                    log_steps.append(budget)
                log_lines = ["update,loss,gradient_norm,learning_rate,elapsed_s"]
                log_lines.extend(f"{step},0.1,0.2,0.0001,{step / 1000.0}" for step in log_steps)
                (stage_dir / "train_log.csv").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
                freeze_records.append(freeze)
            training_result = (
                {freeze_names[0]: freeze_records[0], freeze_names[1]: freeze_records[1]}
                if is_dnsr else {"checkpoint_freeze": freeze_records[0]}
            )
            run_records[run_key] = {
                "method_id": method_id,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "complete",
                "training_result": training_result,
            }
            completed.append(run_key)

    matrix_manifest = {
        "status": "training",
        "protocol_sha256": l6._sha256(l6.PROTOCOL_PATH),
        "config_sha256": config_hash,
        "source_sha256": outer_sources,
        "methods": methods,
        "paired_seeds": seeds,
        "completed_runs": completed,
        "runs": run_records,
        "development_l1_formal_accessed": True,
        "development_selection_manifest_sha256": _hash(tmp_path / "development_selection_manifest.json"),
        "evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(tmp_path / "training_manifest.json", matrix_manifest)
    original_bytes = (tmp_path / "training_manifest.json").read_bytes()

    original_replace = recovery.os.replace

    def fail_before_freeze_manifest_replace(source, destination):
        if str(source).endswith("training_manifest.json.recovery.part"):
            raise OSError("注入freeze manifest原子替换前中断")
        return original_replace(source, destination)

    monkeypatch.setattr(recovery.os, "replace", fail_before_freeze_manifest_replace)
    with pytest.raises(OSError, match="注入freeze manifest原子替换前中断"):
        finalize_matrix(tmp_path)
    assert (tmp_path / "training_manifest.json").read_bytes() == original_bytes
    monkeypatch.setattr(recovery.os, "replace", original_replace)
    result = finalize_matrix(tmp_path)

    assert result["status"] == "checkpoints_frozen"
    assert result["run_count"] == 21
    assert (tmp_path / "training_manifest.before_checkpoint_freeze_recovery.json").read_bytes() == original_bytes
    final_manifest = json.loads((tmp_path / "training_manifest.json").read_text(encoding="utf-8"))
    assert final_manifest["status"] == "checkpoints_frozen"
    assert final_manifest["evaluation_accessed"] is False
    assert final_manifest["stress_accessed"] is False
    assert final_manifest["test_set_accessed"] is False
    audit = json.loads((tmp_path / "checkpoint_closure_audit.json").read_text(encoding="utf-8"))
    assert audit["run_count"] == 21
    assert sum(len(rows) for rows in audit["all_checkpoints_sha256"].values()) == 27

    def fake_evaluator(*, training_dir, device, batch_size, resume):
        assert training_dir == tmp_path
        assert device == "cpu" and batch_size == 2 and resume is False
        assert l6._audit_run_checkpoint is audit_run_checkpoint_compatible
        run_dir = l6._run_dir_for(tmp_path, "dnsr_clean_m1", seeds[0])
        return l6._audit_run_checkpoint(run_dir, expected_source_hashes=outer_sources)

    monkeypatch.setattr(l6, "evaluate_l6_formal", fake_evaluator)
    compatibility_records = evaluate_matrix(tmp_path, device="cpu", batch_size=2)
    assert len(compatibility_records) == 2
