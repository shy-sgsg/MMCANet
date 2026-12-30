from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_l6_formal_v1 import (
    METHOD_IDS,
    _freeze_development_baseline_choice,
    _run_dir_for,
    _save_cohort_bank,
    _load_cohort_bank,
    _write_partial_bundle,
    _validate_partial_bundle,
    _evaluate_bundle,
    build_selection_bank,
    stress_assignments,
    validate_protocol,
)
from scripts import phase_l_l6_formal_v1 as l6


def test_l6_protocol_is_frozen_and_matches_runner_matrix():
    protocol = validate_protocol()
    assert protocol["parent_protocol"]["path"].endswith("phase_l_l6_formal_v1.json")
    assert tuple(item["id"] for item in protocol["formal_methods"]) == METHOD_IDS
    assert len(protocol["training"]["paired_seeds"]) == 3
    assert len(protocol["stress_strata"]) == 18
    assert protocol["sealed_access_flags"]["evaluation_accessed"] is False


def test_stress_assignment_is_repeatable_balanced_and_covariance_feasible():
    ids, assignments, counts = stress_assignments(seed=331)
    ids_again, assignments_again, counts_again = stress_assignments(seed=331)
    assert ids == ids_again and assignments == assignments_again and counts == counts_again
    assert len(ids) == 4096
    assert len(assignments) == len(ids)
    assert max(counts) - min(counts) <= 1
    assert all(
        row["input_reference_noise_correlation"] ** 2
        <= row["reference_noise_correlation"] + 1e-12
        for row in assignments
    )
    assert all(row["input_reference_noise_correlation"] == 0.0 and row["reference_noise_correlation"] == 0.0
               for row in validate_protocol()["stress_strata"])


def test_l6_selection_changes_only_input_for_scale_condition():
    group_id = phase_l_group_ids("development_l1_formal")[0]
    bank = build_selection_bank(group_ids=[group_id])
    assert bank["input_lr"].shape == (4, 1, 64, 64)
    assert bank["clean_hr"].shape == (4, 1, 128, 128)
    np.testing.assert_array_equal(bank["clean_hr"][0], bank["clean_hr"][2])
    np.testing.assert_allclose(bank["input_lr"][2], bank["input_lr"][0] * 0.6, rtol=1e-6, atol=1e-7)
    assert [item["condition_id"] for item in bank["conditions_per_group"]] == [
        "nominal", "looks_1", "scale_0p6", "looks_1_scale_0p6"
    ]


def test_baseline_choice_is_written_before_sealed_access_and_refuses_change(tmp_path):
    seeds = [13, 14, 15]
    eligible = ("edsr_noisy_m1", "dnsr_noisy_m1", "edsr_noisy_m8_fixed")
    for method_index, method_id in enumerate(eligible):
        for seed_index, seed in enumerate(seeds):
            run_dir = _run_dir_for(tmp_path, method_id, seed)
            stage_dir = run_dir / "stage2_super_resolution" if method_id == "dnsr_noisy_m1" else run_dir
            stage_dir.mkdir(parents=True)
            score = 30.0 + method_index + seed_index * 0.01
            (stage_dir / "runtime.json").write_text(
                '{"best_selection_psnr_db": ' + str(score) + "}\n", encoding="utf-8"
            )
    result = _freeze_development_baseline_choice(tmp_path, seeds)
    assert result["selected_method_id"] == "edsr_noisy_m8_fixed"
    assert result["evaluation_accessed"] is False
    with pytest.raises(ValueError, match="已有development baseline选择"):
        (tmp_path / "runs" / "edsr_noisy_m8_fixed_s14" / "runtime.json").write_text(
            '{"best_selection_psnr_db": 1}\n', encoding="utf-8"
        )
        _freeze_development_baseline_choice(tmp_path, seeds)


def test_sealed_cohort_npz_recovers_hash_checked_exact_arrays(tmp_path):
    output = tmp_path / "evaluation_l6_once"
    output.mkdir()
    bank = {
        "role": "evaluation",
        "group_ids": np.asarray([1020000000, 1020000001], dtype=np.int64),
        "input_lr": np.full((2, 1, 64, 64), 0.25, dtype=np.float32),
        "clean_hr": np.full((2, 1, 128, 128), 0.3, dtype=np.float32),
        "condition_vectors": np.zeros((2, 8), dtype=np.float32),
        "scene_types": np.asarray(["uniform_background", "continuous_texture"], dtype="U40"),
        "conditions_per_group": [{"group_id": 1020000000}, {"group_id": 1020000001}],
        "stress_stratum_counts": [2],
    }
    metadata = _save_cohort_bank(output, bank)
    loaded = _load_cohort_bank(output, "evaluation")
    assert metadata["group_count"] == 2
    for key in ("group_ids", "input_lr", "clean_hr", "condition_vectors", "scene_types"):
        np.testing.assert_array_equal(loaded[key], bank[key])
    # Recovery after NPZ commit but before JSON manifest commit is safe only if deterministic arrays match.
    (output / "sealed_evaluation_manifest.json").unlink()
    recovered = _save_cohort_bank(output, bank)
    assert recovered["input_npz_sha256"] == metadata["input_npz_sha256"]


def test_single_reference_evaluation_records_pair_correlation_as_not_applicable(monkeypatch):
    original = l6.phase_l_group_ids
    first_evaluation_group = original("evaluation")[0]

    def one_evaluation_group(role):
        if role == "evaluation":
            return (first_evaluation_group,)
        return original(role)

    monkeypatch.setattr(l6, "phase_l_group_ids", one_evaluation_group)
    bank = l6.build_evaluation_bank("evaluation")
    assert len(bank["group_ids"]) == 1
    assert bank["conditions_per_group"][0]["reference_noise_correlation_observed"] is None


def test_partial_evaluation_bundle_can_be_verified_and_resumed(tmp_path):
    output = tmp_path / "evaluation_l6_once"
    output.mkdir()
    cohort = {
        "role": "evaluation",
        "group_ids": np.asarray([1020000000, 1020000001], dtype=np.int64),
        "array_sha256": {"input_lr": "input-a", "clean_hr": "target-b"},
    }
    rows = [
        {"method_id": "edsr_noisy_m1", "seed": 20261222, "cohort": "evaluation", "group_id": 1020000000, "psnr_db": 30.0},
        {"method_id": "edsr_noisy_m1", "seed": 20261222, "cohort": "evaluation", "group_id": 1020000001, "psnr_db": 31.0},
    ]
    runtime = {"checkpoint_sha256": {"best": "checkpoint-hash"}, "inference_elapsed_s": 1.0}
    sample_predictions = np.zeros((2, 1, 128, 128), dtype=np.float32)
    key = _write_partial_bundle(
        output, "edsr_noisy_m1", 20261222, cohort, rows, runtime,
        sample_predictions, [1020000000, 1020000001],
    )
    assert key == "edsr_noisy_m1_s20261222_evaluation"
    loaded_rows, loaded_runtime, loaded_samples = _validate_partial_bundle(
        output, "edsr_noisy_m1", 20261222, cohort, {"best": "checkpoint-hash"},
        sample_group_ids=[1020000000, 1020000001],
    )
    assert len(loaded_rows) == 2
    assert loaded_runtime["inference_elapsed_s"] == 1.0
    np.testing.assert_array_equal(loaded_samples, sample_predictions)


def test_stress_evaluation_without_qualitative_positions_returns_empty_samples():
    model = l6.build_phase_l_model("EDSR-Joint", features=4, blocks=1)
    group_id = 1030000000
    data = {
        "role": "stress", "group_ids": np.asarray([group_id], dtype=np.int64),
        "input_lr": np.full((1, 1, 64, 64), 0.2, dtype=np.float32),
        "clean_hr": np.full((1, 1, 128, 128), 0.2, dtype=np.float32),
        "condition_vectors": np.zeros((1, 8), dtype=np.float32),
        "scene_types": np.asarray(["uniform_background"], dtype="U40"),
        "conditions_per_group": [{"group_id": group_id, "stratum_id": "nominal", "looks": 4,
            "psf_sigma": 0.8, "intensity_scale": 1.0, "input_noise_spatial_sigma": 0.0,
            "input_reference_noise_correlation": 0.0, "reference_noise_correlation": 0.0}],
    }
    bundle = {"kind": "direct", "model": model, "parameter_count": sum(p.numel() for p in model.parameters()),
              "trainable_parameter_count": sum(p.numel() for p in model.parameters()),
              "checkpoint_sha256": {"best": "test-only"}}
    rows, runtime, samples = _evaluate_bundle(
        bundle=bundle, data=data, method_id="edsr_noisy_m1", seed=1,
        batch_size=1, device=torch.device("cpu"), sample_positions=(),
        baseline_metrics_by_group={group_id: {}},
    )
    assert len(rows) == 1
    assert runtime["group_count"] == 1
    assert samples.shape == (0, 1, 128, 128)


def test_l6_evaluator_persists_inputs_and_resumes_same_one_time_access(tmp_path, monkeypatch):
    import json

    protocol = validate_protocol()
    protocol["training"]["paired_seeds"] = [20261222]
    monkeypatch.setattr(l6, "validate_protocol", lambda: protocol)
    source_hashes = l6._source_hashes()
    root = tmp_path / "training"
    root.mkdir()
    selection = {
        "selected_method_id": "edsr_noisy_m8_fixed",
        "evaluation_accessed": False, "stress_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
    }
    selection_path = root / "development_baseline_selection.json"
    l6._write_json(selection_path, selection)
    training_manifest = {
        "status": "checkpoints_frozen", "source_sha256": source_hashes,
        "paired_seeds": [20261222],
        "development_baseline_selection_sha256": l6._sha256(selection_path),
        "evaluation_accessed": False, "stress_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
    }
    manifest_path = root / "training_manifest.json"
    l6._write_json(manifest_path, training_manifest)
    for method_id in METHOD_IDS:
        run_dir = l6._run_dir_for(root, method_id, 20261222)
        if method_id.startswith("dnsr_"):
            for stage in ("stage1_denoiser", "stage2_super_resolution"):
                target = run_dir / stage / "checkpoints/best.pt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(f"{method_id}:{stage}".encode())
        else:
            target = run_dir / "checkpoints/best.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(method_id.encode())
    monkeypatch.setattr(l6, "_audit_all_checkpoints", lambda *args, **kwargs: {})
    monkeypatch.setattr(l6, "estimate_convolution_macs", lambda *args, **kwargs: {
        "convolution_macs": 1, "conv_calls_per_forward": 1,
    })

    scene_types = (
        "uniform_background", "continuous_texture", "multilevel_steps", "thin_lines",
        "geometric_shapes", "sparse_bright_points", "texture_bright_mixture", "multiscale_nonstationary",
    )
    bank_build_calls = []

    def fake_bank(role):
        bank_build_calls.append(role)
        group_ids = (1020000000 + np.arange(8)) if role == "evaluation" else (1030000000 + np.arange(2))
        names = scene_types if role == "evaluation" else scene_types[:2]
        clean = np.empty((len(group_ids), 1, 128, 128), dtype=np.float32)
        yy, xx = np.mgrid[:128, :128].astype(np.float32)
        for index in range(len(group_ids)):
            clean[index, 0] = np.clip(0.2 + 0.3 * (xx > 48 + index) + 0.1 * yy / 127.0, 0, 1)
        inputs = np.full((len(group_ids), 1, 64, 64), 0.3, dtype=np.float32)
        conditions = [{
            "group_id": int(group_id), "stratum_id": "nominal" if role == "evaluation" else "looks_1",
            "looks": 4 if role == "evaluation" else 1, "psf_sigma": 0.8,
            "intensity_scale": 1.0, "input_noise_spatial_sigma": 0.0,
            "input_reference_noise_correlation": 0.0, "reference_noise_correlation": 0.0,
        } for group_id in group_ids]
        arrays = {
            "group_ids": np.asarray(group_ids, dtype=np.int64), "input_lr": inputs,
            "clean_hr": clean, "condition_vectors": np.zeros((len(group_ids), 8), dtype=np.float32),
            "scene_types": np.asarray(names, dtype="U40"),
        }
        return {
            "role": role, **arrays, "conditions_per_group": conditions,
            "stress_stratum_counts": [len(group_ids)],
            "array_sha256": {key: l6.array_sha256(value) for key, value in arrays.items()},
        }

    monkeypatch.setattr(l6, "build_evaluation_bank", fake_bank)

    class Upsample(torch.nn.Module):
        def forward(self, inputs):
            return torch.nn.functional.interpolate(inputs, scale_factor=2, mode="nearest")

    class Identity(torch.nn.Module):
        def forward(self, inputs):
            return inputs

    def fake_load(root, method_id, seed, **kwargs):
        run_dir = l6._run_dir_for(root, method_id, seed)
        if method_id.startswith("dnsr_"):
            return {
                "kind": "dnsr", "denoiser": Identity(), "super_resolver": Upsample(),
                "parameter_count": 0, "trainable_parameter_count": 0,
                "checkpoint_sha256": {
                    "stage1": l6._sha256(run_dir / "stage1_denoiser/checkpoints/best.pt"),
                    "stage2": l6._sha256(run_dir / "stage2_super_resolution/checkpoints/best.pt"),
                },
            }
        return {
            "kind": "direct", "model": Upsample(), "parameter_count": 0,
            "trainable_parameter_count": 0,
            "checkpoint_sha256": {"best": l6._sha256(run_dir / "checkpoints/best.pt")},
        }

    monkeypatch.setattr(l6, "_load_model_bundle", fake_load)
    original_evaluate_bundle = l6._evaluate_bundle
    failure = {"raised": False}

    def fail_once(**kwargs):
        if not failure["raised"]:
            failure["raised"] = True
            raise RuntimeError("injected after sealed inputs persisted")
        return original_evaluate_bundle(**kwargs)

    monkeypatch.setattr(l6, "_evaluate_bundle", fail_once)
    with pytest.raises(RuntimeError, match="injected"):
        l6.evaluate_l6_formal(training_dir=root, device="cpu", batch_size=2)
    output = root / "evaluation_l6_once"
    assert (output / "sealed_evaluation_inputs.npz").is_file()
    assert (output / "sealed_stress_inputs.npz").is_file()
    assert bank_build_calls == ["evaluation", "stress"]

    monkeypatch.setattr(l6, "_evaluate_bundle", original_evaluate_bundle)
    summary = l6.evaluate_l6_formal(training_dir=root, device="cpu", batch_size=2, resume=True)
    assert summary["status"] == "evaluation_complete"
    assert bank_build_calls == ["evaluation", "stress"]
    assert len(l6._read_csv(output / "per_group_metrics.csv")) == len(METHOD_IDS) * 10
    completed = l6._read_json(manifest_path)
    assert completed["evaluation_accessed"] is True
    assert completed["stress_accessed"] is True
    assert completed["test_set_accessed"] is False
    assert completed["test_set_used"] is False
    # A normal second call validates and returns the finalized terminal state.
    repeated_summary = l6.evaluate_l6_formal(
        training_dir=root, device="cpu", batch_size=2, resume=True,
    )
    assert repeated_summary == summary
    assert bank_build_calls == ["evaluation", "stress"]
    # Recover the small final commit gap without reopening or recomputing either cohort.
    l6._write_json(manifest_path, training_manifest)
    finalized_summary = l6.evaluate_l6_formal(
        training_dir=root, device="cpu", batch_size=2, resume=True,
    )
    assert finalized_summary["status"] == "evaluation_complete"
    assert bank_build_calls == ["evaluation", "stress"]
    assert l6._read_json(manifest_path)["evaluation_accessed"] is True
