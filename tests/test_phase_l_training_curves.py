from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import scripts

scripts.__path__.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts.phase_l_training_curves import (
    ARM_EXPECTED,
    ARM_LABELS,
    _collect_curves,
    generate_training_curves,
)


def test_curve_collection_rejects_incorrect_architecture_supervision_mapping(tmp_path):
    matrix_dir = tmp_path / "matrix"
    matrix_dir.mkdir()
    (matrix_dir / "matrix_config.json").write_text(
        json.dumps({"seed": 7, "test_set_accessed": False, "test_set_used": False}),
        encoding="utf-8",
    )
    completed_results = [
        {"arm_id": arm_id, "architecture": "Direct-HR", "supervision": "clean"}
        for arm_id in ARM_LABELS
    ]
    completed_results[0]["architecture"] = "EDSR-Joint"
    (matrix_dir / "matrix_results.json").write_text(json.dumps(completed_results), encoding="utf-8")
    (matrix_dir / "matrix_status.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_arms": list(ARM_LABELS),
                "test_set_accessed": False,
                "test_set_used": False,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="架构/监督映射"):
        _collect_curves(matrix_dir)


def test_curve_generation_writes_plot_summary_and_hash_manifest(tmp_path):
    matrix_dir = tmp_path / "matrix"
    matrix_dir.mkdir()
    (matrix_dir / "matrix_config.json").write_text(
        json.dumps({"seed": 20261217, "test_set_accessed": False, "test_set_used": False}),
        encoding="utf-8",
    )

    completed_results = []
    for arm_id, (architecture, supervision) in ARM_EXPECTED.items():
        run_id = f"{arm_id.lower().replace('-', '_')}_s20261217"
        run_dir = matrix_dir / "runs" / run_id
        if architecture == "DN→SR":
            stage1_dir = run_dir / "stage1_denoiser"
            stage2_dir = run_dir / "stage2_super_resolution"
            stage1_dir.mkdir(parents=True)
            stage2_dir.mkdir(parents=True)
            (stage1_dir / "manifest.json").write_text("{}", encoding="utf-8")
            (stage1_dir / "runtime.json").write_text(
                json.dumps({"status": "complete", "completed_updates": 1000}),
                encoding="utf-8",
            )
            (stage1_dir / "checkpoint_freeze.json").write_text("{}", encoding="utf-8")
            (stage1_dir / "selection_log.csv").write_text(
                "update,selection_psnr_db,selection_target_role\n"
                "500,27.0,clean_development_lr\n"
                "1000,27.5,clean_development_lr\n",
                encoding="utf-8",
            )
            stage_dir = stage2_dir
            selection_steps = (500, 1000)
        else:
            run_dir.mkdir(parents=True)
            stage_dir = run_dir
            selection_steps = (500, 1000)

        checkpoint_sha = f"checkpoint-{arm_id}"
        (stage_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "selection_target_role": "clean_development_hr",
                    "checkpoint_sha256": {"best.pt": checkpoint_sha},
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
            ),
            encoding="utf-8",
        )
        (stage_dir / "runtime.json").write_text(
            json.dumps({"status": "complete", "completed_updates": 1000}),
            encoding="utf-8",
        )
        (stage_dir / "checkpoint_freeze.json").write_text(
            json.dumps(
                {
                    "run_id": stage_dir.name,
                    "checkpoint": "checkpoints/best.pt",
                    "checkpoint_sha256": checkpoint_sha,
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
            ),
            encoding="utf-8",
        )
        (stage_dir / "selection_log.csv").write_text(
            "update,selection_psnr_db,selection_target_role\n"
            f"{selection_steps[0]},28.5,clean_development_hr\n"
            f"{selection_steps[1]},29.0,clean_development_hr\n",
            encoding="utf-8",
        )
        completed_results.append(
            {"arm_id": arm_id, "architecture": architecture, "supervision": supervision}
        )

    (matrix_dir / "matrix_results.json").write_text(json.dumps(completed_results), encoding="utf-8")
    (matrix_dir / "matrix_status.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "completed_arms": list(ARM_EXPECTED),
                "test_set_accessed": False,
                "test_set_used": False,
            }
        ),
        encoding="utf-8",
    )

    output_dir = tmp_path / "curves"
    result = generate_training_curves(matrix_dir, output_dir)

    assert result["status"] == "complete"
    assert (output_dir / "l1_clean_development_selection_psnr.png").is_file()
    assert (output_dir / "l1_clean_development_selection_psnr.pdf").is_file()
    with (output_dir / "l1_selection_summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["arm_id"] for row in rows] == list(ARM_EXPECTED)
    cascade = next(row for row in rows if row["arm_id"] == "L1-E")
    assert cascade["best_step"] == "2000"
    assert cascade["final_step"] == "2000"
    manifest = json.loads((output_dir / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["arms"] == list(ARM_EXPECTED)
    assert manifest["test_set_accessed"] is False
    assert manifest["test_set_used"] is False
    assert set(manifest["outputs"]) == {
        "l1_clean_development_selection_psnr.png",
        "l1_clean_development_selection_psnr.pdf",
        "l1_selection_summary.csv",
    }
