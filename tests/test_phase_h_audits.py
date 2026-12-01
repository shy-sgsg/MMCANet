import csv
import hashlib
from pathlib import Path

import pytest


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_h1_audit_requires_complete_unique_group_look_manifest(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_outputs import validate_manifest_keys

    manifest = tmp_path / "evaluation_manifest.csv"
    expected = {(10, 1), (10, 4), (11, 1), (11, 4)}
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group_id", "looks"))
        writer.writerows(sorted(expected))

    assert validate_manifest_keys(manifest, expected) == expected

    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group_id", "looks"))
        writer.writerows(((10, 1), (10, 4), (11, 1)))
    with pytest.raises(ValueError, match="manifest key"):
        validate_manifest_keys(manifest, expected)

    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group_id", "looks"))
        writer.writerows(((10, 1), (10, 1), (10, 4), (11, 1), (11, 4)))
    with pytest.raises(ValueError, match="重复"):
        validate_manifest_keys(manifest, expected)


def test_h1_audit_checks_recorded_artifact_hashes_and_freeze_lock(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_outputs import verify_artifact_hashes

    paths = {
        "evaluation_input_manifest_sha256": "manifests/evaluation_input_manifest.csv",
        "evaluation_mask_manifest_sha256": "manifests/evaluation_mask_manifest.csv",
        "evaluation_metrics_sha256": "evaluation_per_group_metrics.csv",
        "checkpoint_freeze_manifest_sha256": "all_checkpoints_frozen.json",
    }
    for rel in paths.values():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rel, encoding="utf-8")
    run_manifest = {field: _sha256(tmp_path / rel) for field, rel in paths.items()}
    lock = {"checkpoint_freeze_sha256": run_manifest["checkpoint_freeze_manifest_sha256"]}

    assert verify_artifact_hashes(tmp_path, run_manifest, lock) == run_manifest

    lock["checkpoint_freeze_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="checkpoint-freeze"):
        verify_artifact_hashes(tmp_path, run_manifest, lock)

    lock["checkpoint_freeze_sha256"] = run_manifest["checkpoint_freeze_manifest_sha256"]
    run_manifest["evaluation_metrics_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="evaluation_metrics_sha256"):
        verify_artifact_hashes(tmp_path, run_manifest, lock)


def test_h1_audit_verifies_source_hashes_using_snapshot_when_present(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_outputs import verify_source_hashes

    repo = tmp_path / "repo"
    run = tmp_path / "run"
    source_rel = "experiments/example.py"
    current_source = repo / source_rel
    current_source.parent.mkdir(parents=True)
    current_source.write_text("current source", encoding="utf-8")
    snapshot = run / "source_snapshot" / source_rel
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text("run source", encoding="utf-8")
    expected = _sha256(snapshot)
    source_manifest = {
        "code_source_sha256": {source_rel: expected},
        "protocol_sha256": "p" * 64,
        "metric_contract_sha256": "m" * 64,
    }
    run_manifest = {
        "code_source_sha256": {source_rel: expected},
        "metric_contract_sha256": "m" * 64,
    }

    assert verify_source_hashes(
        run, source_manifest, run_manifest, repo=repo, protocol_hash="p" * 64
    ) == {source_rel: expected}

    snapshot.write_text("tampered snapshot", encoding="utf-8")
    with pytest.raises(ValueError, match="hash 不匹配"):
        verify_source_hashes(
            run, source_manifest, run_manifest, repo=repo, protocol_hash="p" * 64
        )
