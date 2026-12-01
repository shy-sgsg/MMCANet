import csv
import hashlib

import numpy as np
import pytest


def test_h1_roles_are_disjoint_from_phase_g_ranges():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import phase_h_group_role

    assert phase_h_group_role(200000) == "train"
    assert phase_h_group_role(200511) == "train"
    assert phase_h_group_role(200512) == "selection"
    assert phase_h_group_role(200575) == "selection"
    assert phase_h_group_role(200576) == "diagnostic"
    assert phase_h_group_role(200639) == "diagnostic"
    assert phase_h_group_role(200640) == "evaluation"
    assert phase_h_group_role(200767) == "evaluation"
    assert phase_h_group_role(200768) == "evaluation"
    assert phase_h_group_role(200895) == "evaluation"
    with pytest.raises(ValueError):
        phase_h_group_role(959)
    with pytest.raises(ValueError):
        phase_h_group_role(200896)


def test_phase_g_generator_source_hash_stays_at_frozen_result_commit():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import phase_g_generator_source_sha256

    assert phase_g_generator_source_sha256() == "424c4f3419852cc1d61f66c3ef2955a4f0a236e301c6748daf6c69e079734853"


def test_h_namespace_sample_is_deterministic_and_preserves_original_degradation():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import (
        area_downsample2,
        blur_reflect,
        gaussian_psf,
    )
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import make_phase_h_sample

    first = make_phase_h_sample(200000, looks=4)
    second = make_phase_h_sample(200000, looks=4)

    assert first["generator_version"] == "phase_h_same_generator_v1"
    assert first["role"] == "train"
    assert first["scene_type"] == second["scene_type"]
    assert first["scene_seed"] == second["scene_seed"]
    assert first["noise_seed"] == second["noise_seed"]
    for key in ("reference", "clean_lr", "speckle", "observation", "generator_point_mask"):
        assert np.array_equal(first[key], second[key])
    assert first["reference"].shape == (64, 64)
    assert first["clean_lr"].shape == (32, 32)
    assert np.array_equal(
        first["clean_lr"],
        area_downsample2(blur_reflect(first["reference"], gaussian_psf())),
    )
    assert np.array_equal(
        first["observation"],
        (first["clean_lr"] * first["speckle"]).astype(np.float32),
    )


def test_h_namespace_does_not_reuse_phase_g_seed_namespace():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import derive_seed
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import make_phase_h_sample

    sample = make_phase_h_sample(200001, looks=4)
    phase_g_seed = derive_seed("phase-g-task-a-v1:group:200001")

    assert sample["scene_seed"] != phase_g_seed


def test_sparse_point_generator_exports_true_parameters_and_support_mask():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import make_phase_h_sample

    sample = make_phase_h_sample(200003, looks=4)
    points = sample["point_parameters"]
    mask = sample["generator_point_mask"]

    assert sample["scene_type"] == "sparse_bright_points"
    assert len(points) >= 2
    assert mask.dtype == np.bool_
    assert mask.shape == sample["reference"].shape
    assert mask.any()
    assert all(set(point) == {"cx", "cy", "sigma", "strength"} for point in points)


@pytest.mark.parametrize(("looks", "variance", "tolerance"), [(1, 1.0, 0.04), (4, 0.25, 0.015)])
def test_gamma_noise_has_unit_mean_and_variance_one_over_looks(looks, variance, tolerance):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import sample_phase_h_speckle

    noise = sample_phase_h_speckle((256, 256), looks=looks, seed=20261211)

    assert float(noise.mean()) == pytest.approx(1.0, abs=0.01)
    assert float(noise.var()) == pytest.approx(variance, abs=tolerance)


def test_manifest_records_input_and_generator_mask_hashes_once(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import write_phase_h_manifest

    destination = tmp_path / "h1_train_manifest.csv"
    result = write_phase_h_manifest(destination, [200000], [4], role="train")

    with destination.open("r", encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert result["rows"] == 1
    assert len(result["sha256"]) == 64
    assert row["group_id"] == "200000"
    assert row["role"] == "train"
    assert len(row["x_reference_sha256"]) == 64
    assert len(row["n_gamma_sha256"]) == 64
    assert len(row["generator_point_mask_sha256"]) == 64
    assert row["point_parameters_json"].startswith("[")
    with pytest.raises(FileExistsError):
        write_phase_h_manifest(destination, [200000], [4], role="train")


def test_manifest_writes_separate_reference_and_generator_mask_manifest(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import write_phase_h_manifest

    input_manifest = tmp_path / "inputs.csv"
    mask_manifest = tmp_path / "masks.csv"
    result = write_phase_h_manifest(
        input_manifest,
        [200003],
        [4],
        role="train",
        mask_manifest_path=mask_manifest,
    )

    with mask_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert len(row["high_intensity_pixel_roi_sha256"]) == 64
    assert len(row["generator_point_mask_sha256"]) == 64
    assert result["mask_manifest_sha256"] == hashlib.sha256(mask_manifest.read_bytes()).hexdigest()


def test_manifest_can_fingerprint_exact_pre_generated_train_samples(tmp_path, monkeypatch):
    from experiments.phase_h_sar_jdsr_20261202 import phase_h_data

    sample = phase_h_data.make_phase_h_sample(200003, looks=4)
    monkeypatch.setattr(
        phase_h_data,
        "make_phase_h_sample",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("sample was generated twice")),
    )
    result = phase_h_data.write_phase_h_manifest(
        tmp_path / "train.csv",
        [200003],
        [4],
        role="train",
        samples={(200003, 4): sample},
    )

    assert result["rows"] == 1
