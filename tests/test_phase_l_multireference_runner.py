from __future__ import annotations

import json

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_multireference_runner import (
    run_phase_l_l2_reference_matrix,
    run_phase_l_l3_rrns_matrix,
)


def test_cpu_l2_matrix_has_single_fixed_and_dynamic_reference_arms(tmp_path):
    output = tmp_path / "l2-matrix"
    result = run_phase_l_l2_reference_matrix(
        output_dir=output,
        architecture="Direct-HR",
        seed=29,
        updates=1,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        train_group_ids=(phase_l_group_ids("train")[2],),
        development_group_ids=(phase_l_group_ids("development_l2")[2],),
        development_role="development_l2",
    )

    assert result["status"] == "complete"
    assert len(result["completed_runs"]) == 8
    clean = json.loads((output / "runs/clean_m1_s29/config.json").read_text(encoding="utf-8"))
    fixed = json.loads((output / "runs/m4_fixed_s29/config.json").read_text(encoding="utf-8"))
    dynamic = json.loads((output / "runs/m4_dynamic_s29/config.json").read_text(encoding="utf-8"))
    assert clean["training_target_role"] == "clean_hr_target"
    assert clean["selection_target_role"] == "clean_development_l2_hr"
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["roles"]["development_l2"]["group_ids"] == [phase_l_group_ids("development_l2")[2]]
    assert fixed["target_strategy"] == "fixed_reference_mean"
    assert fixed["reference_count"] == 4
    assert dynamic["target_strategy"] == "dynamic_reference_mean"
    assert dynamic["reference_count"] == 4


def test_cpu_l3_rrns_matrix_records_masked_and_oracle_target_roles(tmp_path):
    output = tmp_path / "l3-matrix"
    result = run_phase_l_l3_rrns_matrix(
        output_dir=output,
        architecture="Direct-HR",
        seed=31,
        updates=1,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        train_group_ids=(phase_l_group_ids("train")[3],),
        development_group_ids=(phase_l_group_ids("development_l3")[3],),
        development_role="development_l3",
        training_conditions={"local_change_fraction": 0.1},
    )

    assert result["status"] == "complete"
    assert len(result["completed_runs"]) == 6
    masked = json.loads(
        (output / "runs/l3_e_rrns_mask_s31/manifest.json").read_text(encoding="utf-8")
    )
    oracle = json.loads(
        (output / "runs/l3_f_oracle_s31/manifest.json").read_text(encoding="utf-8")
    )
    assert masked["training_target_role"] == "reliability_weighted_masked_changed_pixels"
    assert len(masked["input_fingerprint"]["training_pixel_mask_sha256"]) == 64
    assert oracle["training_target_role"] == "oracle_reliability_diagnostic_only"
    assert oracle["input_fingerprint"]["training_pixel_mask_sha256"] is not None
