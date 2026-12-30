from __future__ import annotations

import json

import pytest
import torch

import scripts.phase_l_runner as phase_l_runner
from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_runner import build_phase_l_role_arrays, run_phase_l_l1_matrix


def test_role_array_builder_binds_frozen_ids_and_separate_noise_correlations():
    group_id = phase_l_group_ids("train")[0]
    bank = build_phase_l_role_arrays(
        "train",
        group_ids=(group_id,),
        reference_count=3,
        include_reference_scenes=True,
        conditions={
            "input_reference_noise_correlation": 0.3,
            "reference_noise_correlation": 0.4,
        },
    )

    assert bank["group_ids"].tolist() == [group_id]
    assert bank["input_lr"].shape == (1, 1, 64, 64)
    assert bank["noisy_reference_hr"].shape == (1, 3, 1, 128, 128)
    assert bank["reference_hr_clean"].shape == (1, 3, 1, 128, 128)
    assert bank["input_reference_noise_correlation_observed"].mean() > 0.05
    assert bank["reference_noise_correlation_observed"].mean() > 0.2
    assert len(bank["array_sha256"]["noisy_reference_hr"]) == 64


def test_cpu_l1_clean_and_noisy_screen_uses_distinct_training_targets(tmp_path):
    train_id = phase_l_group_ids("train")[0]
    dev_id = phase_l_group_ids("development")[0]
    output = tmp_path / "l1-screen"

    result = run_phase_l_l1_matrix(
        output_dir=output,
        seed=11,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-A", "L1-B"),
        train_group_ids=(train_id,),
        development_group_ids=(dev_id,),
    )

    assert result["status"] == "complete"
    assert result["completed_arms"] == ["L1-A", "L1-B"]
    clean_manifest = json.loads(
        (output / "runs/l1_a_s11/manifest.json").read_text(encoding="utf-8")
    )
    noisy_manifest = json.loads(
        (output / "runs/l1_b_s11/manifest.json").read_text(encoding="utf-8")
    )
    dataset = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert clean_manifest["training_target_role"] == "clean_hr_target"
    assert noisy_manifest["training_target_role"] == "noisy_hr_target"
    assert clean_manifest["selection_target_role"] == "clean_development_hr"
    assert noisy_manifest["selection_target_role"] == "clean_development_hr"
    assert dataset["roles"]["train"]["group_ids"] == [train_id]
    assert dataset["test_set_accessed"] is False and dataset["test_set_used"] is False

    with pytest.raises(FileExistsError):
        run_phase_l_l1_matrix(
            output_dir=output,
            seed=11,
            updates_per_arm=2,
            batch_size=1,
            features=4,
            blocks=1,
            device="cpu",
            use_amp=False,
            arm_ids=("L1-A",),
            train_group_ids=(train_id,),
            development_group_ids=(dev_id,),
        )

    repeated_output = tmp_path / "l1-screen-repeat"
    repeated = run_phase_l_l1_matrix(
        output_dir=repeated_output,
        seed=11,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-A",),
        train_group_ids=(train_id,),
        development_group_ids=(dev_id,),
    )
    original_checkpoint = torch.load(
        output / "runs/l1_a_s11/checkpoints/best.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    repeated_checkpoint = torch.load(
        repeated_output / "runs/l1_a_s11/checkpoints/best.pt", map_location="cpu", weights_only=False
    )["model_state_dict"]
    assert repeated["status"] == "complete"
    assert original_checkpoint.keys() == repeated_checkpoint.keys()
    assert all(
        torch.equal(original_checkpoint[name], repeated_checkpoint[name])
        for name in original_checkpoint
    )


def test_noisy_dn_sr_never_uses_clean_intermediate_or_stage2_label(tmp_path):
    output = tmp_path / "noisy-cascade"
    result = run_phase_l_l1_matrix(
        output_dir=output,
        seed=17,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-F",),
        train_group_ids=(phase_l_group_ids("train")[1],),
        development_group_ids=(phase_l_group_ids("development")[1],),
    )

    assert result["status"] == "complete"
    stage1 = json.loads(
        (output / "runs/l1_f_s17/stage1_denoiser/manifest.json").read_text(encoding="utf-8")
    )
    stage2 = json.loads(
        (output / "runs/l1_f_s17/stage2_super_resolution/manifest.json").read_text(encoding="utf-8")
    )
    assert stage1["training_target_role"] == "noisy_lr_reference"
    assert stage2["training_target_role"] == "noisy_hr_reference_after_frozen_denoiser"
    assert stage1["selection_target_role"] == "clean_development_lr"
    assert stage2["selection_target_role"] == "clean_development_hr"
    dataset = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert (
        stage1["input_fingerprint"]["clean_development_target_sha256"]
        == dataset["roles"]["development"]["array_sha256"]["clean_lr"]
    )
    assert len(stage2["input_fingerprint"]["training_denoised_lr_sha256"]) == 64


def test_l1_matrix_resumes_after_failure_without_retraining_completed_arms(tmp_path, monkeypatch):
    output = tmp_path / "resumable-l1"
    train_id = phase_l_group_ids("train")[0]
    dev_id = phase_l_group_ids("development")[0]
    original_run_arm = phase_l_runner._run_single_arm

    def fail_before_second_arm(**kwargs):
        if kwargs["arm_id"] == "L1-B":
            raise RuntimeError("intentional resume-path fixture")
        return original_run_arm(**kwargs)

    monkeypatch.setattr(phase_l_runner, "_run_single_arm", fail_before_second_arm)
    with pytest.raises(RuntimeError, match="intentional resume-path fixture"):
        run_phase_l_l1_matrix(
            output_dir=output,
            seed=23,
            updates_per_arm=2,
            batch_size=1,
            features=4,
            blocks=1,
            device="cpu",
            use_amp=False,
            arm_ids=("L1-A", "L1-B"),
            train_group_ids=(train_id,),
            development_group_ids=(dev_id,),
        )

    failed_status = json.loads((output / "matrix_status.json").read_text(encoding="utf-8"))
    assert failed_status["completed_arms"] == ["L1-A"]
    monkeypatch.setattr(phase_l_runner, "_run_single_arm", original_run_arm)
    resumed = run_phase_l_l1_matrix(
        output_dir=output,
        seed=23,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-A", "L1-B"),
        train_group_ids=(train_id,),
        development_group_ids=(dev_id,),
        resume=True,
    )

    assert resumed["status"] == "complete"
    assert resumed["completed_arms"] == ["L1-A", "L1-B"]
    complete_results = json.loads((output / "matrix_results.json").read_text(encoding="utf-8"))
    assert [item["arm_id"] for item in complete_results] == ["L1-A", "L1-B"]
    assert json.loads((output / "matrix_status.json").read_text(encoding="utf-8"))["status"] == "complete"
