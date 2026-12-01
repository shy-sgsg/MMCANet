import numpy as np
import pytest
from pathlib import Path


def test_scene_generation_and_group_seed_are_deterministic():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import (
        derive_seed,
        generate_scene,
    )

    assert derive_seed("phase-g-task-a-v1:group:0007") == derive_seed(
        "phase-g-task-a-v1:group:0007"
    )
    first = generate_scene(7)
    second = generate_scene(7)

    assert first.shape == (64, 64)
    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
    assert first.min() >= 0.02
    assert first.max() <= 0.98


def test_group_roles_are_disjoint_and_match_frozen_counts():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import group_role

    roles = {role: [i for i in range(768) if group_role(i) == role] for role in (
        "train", "selection", "diagnostic", "screen"
    )}

    assert {key: len(value) for key, value in roles.items()} == {
        "train": 512,
        "selection": 64,
        "diagnostic": 64,
        "screen": 128,
    }
    sets = [set(values) for values in roles.values()]
    assert all(not (left & right) for i, left in enumerate(sets) for right in sets[i + 1 :])


def test_multiseed_replication_groups_are_new_and_role_separated():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import group_role, make_degraded_sample

    roles = {group_role(group_id) for group_id in range(960)}
    assert roles == {
        "train", "selection", "diagnostic", "screen",
        "replication_selection", "replication_confirmation",
    }
    assert sum(group_role(group_id) == "replication_selection" for group_id in range(960)) == 64
    assert sum(group_role(group_id) == "replication_confirmation" for group_id in range(960)) == 128

    selection = make_degraded_sample(768, looks=4)
    confirmation = make_degraded_sample(832, looks=4)
    assert selection["role"] == "replication_selection"
    assert confirmation["role"] == "replication_confirmation"
    assert selection["scene_seed"] != confirmation["scene_seed"]
    assert np.array_equal(selection["reference"], make_degraded_sample(768, looks=4)["reference"])


def test_gamma_intensity_noise_has_declared_mean_and_variance():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import sample_gamma_speckle

    noise = sample_gamma_speckle((512, 512), looks=4, seed=317)

    assert noise.dtype == np.float32
    assert noise.min() >= 0.0
    assert abs(float(noise.mean()) - 1.0) < 0.01
    assert abs(float(noise.var()) - 0.25) < 0.01


def test_psf_and_area_downsample_preserve_constant_intensity_and_shape():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import (
        area_downsample2,
        blur_reflect,
        gaussian_psf,
    )

    image = np.full((64, 64), 0.4, dtype=np.float32)
    kernel = gaussian_psf()
    blurred = blur_reflect(image, kernel)
    downsampled = area_downsample2(blurred)

    assert kernel.shape == (5, 5)
    assert abs(float(kernel.sum()) - 1.0) < 1e-7
    assert np.allclose(blurred, 0.4, atol=1e-6)
    assert downsampled.shape == (32, 32)
    assert np.allclose(downsampled, 0.4, atol=1e-6)


def test_degraded_sample_uses_fixed_reference_and_no_clipped_observation():
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import make_degraded_sample

    sample = make_degraded_sample(group_id=21, looks=1)
    repeated = make_degraded_sample(group_id=21, looks=1)

    for name in ("reference", "clean_lr", "speckle", "observation"):
        assert np.array_equal(sample[name], repeated[name])
        assert sample[name].dtype == np.float32
    assert sample["reference"].shape == (64, 64)
    assert sample["clean_lr"].shape == (32, 32)
    assert sample["observation"].shape == (32, 32)
    assert np.isfinite(sample["observation"]).all()
    assert np.allclose(sample["observation"], sample["clean_lr"] * sample["speckle"])


def test_input_manifest_records_hashes_and_refuses_overwrite(tmp_path: Path):
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import write_input_manifest

    path = tmp_path / "fixed_inputs.csv"
    first = write_input_manifest(path, group_ids=[0, 512, 640])

    assert first["rows"] == 6
    assert len(first["sha256"]) == 64
    assert path.read_text(encoding="utf-8-sig").count("\n") == 7
    with pytest.raises(FileExistsError):
        write_input_manifest(path, group_ids=[0, 512, 640])


def test_manifest_rejects_invalid_group_ids_or_looks(tmp_path: Path):
    from experiments.phase_g_sar_jdsr_20261201.task_a_data import write_input_manifest

    with pytest.raises(ValueError):
        write_input_manifest(tmp_path / "bad.csv", group_ids=[960])
    with pytest.raises(ValueError):
        write_input_manifest(tmp_path / "bad_looks.csv", group_ids=[0], looks_levels=[2])
