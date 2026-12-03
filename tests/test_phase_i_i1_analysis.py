import csv
import json
from pathlib import Path

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i1_analysis import summarize_run


PROTOCOL_SHA = "0e354ab96cf86751c9867107ad2af216dbb14f77958e3faa256883a025f9c89a"


def _make_run(tmp_path: Path, *, bad_test_flag: bool = False) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    manifest = {
        "protocol_sha256": PROTOCOL_SHA,
        "configuration": {
            "protocol_sha256": PROTOCOL_SHA,
            "condition_id": "D3",
            "model_name": "edsr",
            "train_count": 8192,
            "online_noise": True,
            "updates": 40000,
            "seed": 20261203,
        },
        "test_set_accessed": bad_test_flag,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    checkpoint = run / "best.pt"
    checkpoint.write_bytes(b"fixture-checkpoint")
    import hashlib
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest["input_files"] = {"best_checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha}}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = []
    for step in range(500, 40001, 500):
        rows.append({"step": step, "mean_mse": 0.001, "mean_psnr_db": 20 + step / 10000, "mean_ssim": 0.8, "n_scene_looks": 1024, "elapsed_s": step})
    with (run / "selection_log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run / "runtime.json").write_text(json.dumps({"status": "complete", "elapsed_s": 10, "peak_cuda_memory_bytes": 20, "best_step": 40000, "best_selection_psnr_db": 24.0, "checkpoint_sha256": checkpoint_sha, "updates": 40000, "test_set_accessed": False, "test_set_used": False}), encoding="utf-8")
    return run


def test_summarize_run_validates_curve_and_last_budget_gain(tmp_path):
    entry, rows = summarize_run("D3", "8192", "online", _make_run(tmp_path), PROTOCOL_SHA)
    assert len(rows) == 80
    assert entry["best_step"] == 40000
    assert entry["gain_35k_to_40k_db"] == pytest.approx(0.5)
    assert len(entry["checkpoint_sha256"]) == 64


def test_summarize_run_rejects_test_access_flag(tmp_path):
    with pytest.raises(ValueError, match="test_set_accessed"):
        summarize_run("D3", "8192", "online", _make_run(tmp_path, bad_test_flag=True), PROTOCOL_SHA)
