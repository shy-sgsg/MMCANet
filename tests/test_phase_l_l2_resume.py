from __future__ import annotations

import csv
import json

import pytest

from scripts.phase_l_l2_resume import (
    L2_PROTOCOL_PATH,
    _archive_and_trim_logs,
    resume_phase_l_l2_matrix,
)


def _read_updates(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [int(row["update"]) for row in csv.DictReader(stream)]


def test_resume_log_repair_archives_original_and_trims_only_nondurable_tail(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    train_log = run_dir / "train_log.csv"
    selection_log = run_dir / "selection_log.csv"
    train_log.write_text(
        "update,loss\n100,0.1\n200,0.08\n300,0.06\n400,0.04\n500,0.03\n600,0.02\n",
        encoding="utf-8",
    )
    selection_log.write_text("update,selection_psnr_db\n500,30.0\n", encoding="utf-8")
    original_train = train_log.read_bytes()
    original_selection = selection_log.read_bytes()

    recovery = _archive_and_trim_logs(run_dir, durable_update=500)

    archive = run_dir / recovery["archive_dir"]
    assert recovery["archived"] is True
    assert recovery["removed_updates"]["train_log.csv"] == [600]
    assert recovery["removed_updates"]["selection_log.csv"] == []
    assert (archive / "train_log.csv").read_bytes() == original_train
    assert (archive / "selection_log.csv").read_bytes() == original_selection
    assert _read_updates(train_log) == [100, 200, 300, 400, 500]
    assert _read_updates(selection_log) == [500]


def test_resume_cuda_guard_leaves_matrix_inputs_untouched(tmp_path, monkeypatch):
    protocol = json.loads(L2_PROTOCOL_PATH.read_text(encoding="utf-8"))
    output = tmp_path / "matrix"
    output.mkdir()
    config = {
        "protocol": "L2 reference count v1",
        "architecture": protocol["architecture"]["name"],
        "development_role": protocol["development_groups"]["role"],
        "seed": protocol["seed"],
        "updates": protocol["updates_per_arm"],
        "batch_size": protocol["batch_size"],
        "learning_rate": protocol["learning_rate"],
        "features": protocol["architecture"]["features"],
        "blocks": protocol["architecture"]["blocks"],
        "device": "cuda",
        "reference_counts": [1, 2, 4, 8],
        "training_conditions": {},
        "test_set_accessed": False,
        "test_set_used": False,
    }
    dataset = {"test_set_accessed": False, "test_set_used": False}
    config_path = output / "matrix_config.json"
    dataset_path = output / "dataset_manifest.json"
    status_path = output / "matrix_status.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    dataset_path.write_text(json.dumps(dataset), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "interrupted_cuda_unavailable"}), encoding="utf-8")
    originals = {path: path.read_bytes() for path in (config_path, dataset_path, status_path)}
    monkeypatch.setattr("scripts.phase_l_l2_resume.torch.cuda.is_available", lambda: False)

    with pytest.raises(RuntimeError, match="未修改训练日志或checkpoint"):
        resume_phase_l_l2_matrix(output)
    assert {path: path.read_bytes() for path in originals} == originals
