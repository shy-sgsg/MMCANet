from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_k_data import (
    PHASE_K_GROUP_RANGES,
    SCENE_TYPES,
    group_role,
    make_phase_k_sample,
    make_phase_k_scene,
    phase_k_group_ids,
)


def test_phase_k_roles_are_disjoint_complete_and_new():
    ranges = list(PHASE_K_GROUP_RANGES.values())
    flattened = [group_id for start, stop in ranges for group_id in range(start, stop)]

    assert len(flattened) == len(set(flattened))
    assert set(PHASE_K_GROUP_RANGES) == {
        "train", "selection", "screen_a", "screen_b", "screen_c", "noisy_validation"
    }
    assert len(phase_k_group_ids("train")) == 8192
    assert len(phase_k_group_ids("selection")) == 512
    assert len(phase_k_group_ids("screen_a")) == 512
    assert len(phase_k_group_ids("screen_b")) == 512
    assert len(phase_k_group_ids("screen_c")) == 512
    assert len(phase_k_group_ids("noisy_validation")) == 512
    assert group_role(phase_k_group_ids("screen_b")[0]) == "screen_b"
    assert group_role(240_000_000) is None


def test_role_cohorts_balance_all_eight_scenes():
    for role in PHASE_K_GROUP_RANGES:
        counts = {name: 0 for name in SCENE_TYPES}
        for group_id in phase_k_group_ids(role):
            sample = make_phase_k_scene(group_id)
            counts[sample["scene_type"]] += 1
        assert set(counts.values()) == {len(phase_k_group_ids(role)) // len(SCENE_TYPES)}


def test_scene_generation_is_repeatable_and_screen_b_has_independent_generator():
    train_id = phase_k_group_ids("train")[11]
    screen_b_id = phase_k_group_ids("screen_b")[11]
    first = make_phase_k_scene(train_id, generator="numpy_scipy")
    repeated = make_phase_k_scene(train_id, generator="numpy_scipy")
    independent = make_phase_k_scene(screen_b_id, generator="fourier_analytic")

    assert np.array_equal(first["reference"], repeated["reference"])
    assert first["generator_version"] == "phase_k_numpy_scipy_v1"
    assert independent["generator_version"] == "phase_k_fourier_analytic_v1"
    assert independent["generator_mode"] == "fourier_analytic"
    assert first["reference"].shape == (128, 128)
    for scene in (first["reference"], independent["reference"]):
        assert scene.dtype == np.float32
        assert np.isfinite(scene).all()
        assert 0.0 <= float(scene.min()) <= float(scene.max()) <= 1.0
    assert not np.array_equal(first["reference"], independent["reference"])


def test_phase_k_sample_has_fixed_blur_average_gamma_contract():
    group_id = phase_k_group_ids("train")[43]
    sample = make_phase_k_sample(
        group_id,
        looks=4,
        input_noise_seed=123,
        reference_looks=4,
        reference_noise_seed=456,
    )

    assert sample["reference"].shape == (128, 128)
    assert sample["clean_lr"].shape == (64, 64)
    assert sample["observation"].shape == (64, 64)
    assert sample["noisy_target"].shape == (128, 128)
    assert np.allclose(sample["observation"], sample["clean_lr"] * sample["input_noise"])
    assert np.allclose(sample["noisy_target"], sample["reference"] * sample["reference_noise"])
    assert sample["input_noise_seed"] != sample["reference_noise_seed"]
    assert sample["looks"] == 4 and sample["reference_looks"] == 4


def test_phase_k_rejects_roles_and_degradation_outside_frozen_domain():
    with pytest.raises(ValueError, match="namespace"):
        make_phase_k_scene(1)
    with pytest.raises(ValueError, match="looks"):
        make_phase_k_sample(phase_k_group_ids("train")[0], looks=3)
    with pytest.raises(ValueError, match="sigma"):
        make_phase_k_sample(phase_k_group_ids("train")[0], psf_sigma=0.0)


def test_screen_c_compound_conditions_cover_blur_correlation_range_and_scale():
    from scripts.phase_k_data import screen_c_condition

    conditions = [screen_c_condition(group_id) for group_id in phase_k_group_ids("screen_c")[:4]]
    assert {item["psf_sigma"] for item in conditions} == {0.5, 1.2}
    assert {item["noise_correlation_scale"] for item in conditions} == {0.5, 1.0}
    assert {item["intensity_scale"] for item in conditions} == {0.6, 1.4}
    assert {item["structure_scale"] for item in conditions} == {0.75, 1.25}


def test_materialized_clean_and_noisy_targets_share_fixed_inputs_and_manifest_hashes():
    from scripts.phase_k_data import materialize_cohort

    clean, clean_manifest = materialize_cohort("selection", count=8, target_mode="clean")
    noisy, noisy_manifest = materialize_cohort("selection", count=8, target_mode="noisy")

    assert np.array_equal(clean["group_ids"], noisy["group_ids"])
    assert np.array_equal(clean["references"], noisy["references"])
    assert np.array_equal(clean["inputs"], noisy["inputs"])
    assert not np.array_equal(clean["targets"], noisy["targets"])
    assert clean_manifest["array_sha256"] != noisy_manifest["array_sha256"]
    assert clean_manifest["test_set_used"] is False
    assert clean["targets"] is clean["references"]


def test_four_noisy_target_average_uses_four_draws_and_correlated_noise_stays_nonnegative():
    group_id = phase_k_group_ids("train")[70]
    sample = make_phase_k_sample(
        group_id,
        input_noise_seed=11,
        reference_noise_seed=17,
        reference_replicates=4,
        noise_correlation_scale=1.0,
    )

    assert sample["noisy_target_draws"].shape == (4, 128, 128)
    assert np.allclose(sample["noisy_target"], sample["noisy_target_draws"].mean(axis=0))
    assert float(sample["input_noise"].min()) >= 0.0
    assert float(sample["input_noise"].mean()) == pytest.approx(1.0, abs=2e-6)
    assert np.corrcoef(sample["input_noise"][:, :-1].ravel(), sample["input_noise"][:, 1:].ravel())[0, 1] > 0


def test_correlated_noisy_reference_records_realized_input_reference_correlation():
    group_id = phase_k_group_ids("train")[81]
    sample = make_phase_k_sample(
        group_id,
        looks=4,
        input_noise_seed=101,
        reference_noise_seed=202,
        reference_input_correlation=0.3,
    )

    assert sample["reference_noise_distribution"] == "correlated_gamma_mixture"
    assert sample["reference_input_correlation_empirical"] == pytest.approx(0.3, abs=0.02)
    assert sample["reference_noise"].min() >= 0.0
    assert sample["reference_noise"].mean() == pytest.approx(1.0, abs=2e-6)
