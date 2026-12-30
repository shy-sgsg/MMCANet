from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_l_data import (
    LOOKS_LEVELS,
    make_phase_l_group,
    make_phase_l_bank,
    phase_l_group_ids,
    sample_gamma_multiplier,
)


def test_phase_l_roles_are_disjoint_and_scene_counts_are_balanced():
    train = phase_l_group_ids("train")
    development = phase_l_group_ids("development")
    development_l2 = phase_l_group_ids("development_l2")
    development_l3 = phase_l_group_ids("development_l3")
    development_l4 = phase_l_group_ids("development_l4")
    development_l1_formal = phase_l_group_ids("development_l1_formal")
    evaluation = phase_l_group_ids("evaluation")
    evaluation_l4 = phase_l_group_ids("evaluation_l4")
    stress = phase_l_group_ids("stress")

    roles = [train, development, development_l2, development_l3, development_l4,
             development_l1_formal, evaluation, evaluation_l4, stress]
    assert all(set(first).isdisjoint(second) for i, first in enumerate(roles) for second in roles[i + 1 :])
    assert len(train) == 1024
    assert len(development) == 256
    assert len(development_l2) == len(development_l3) == len(development_l4) == 256
    assert len(development_l1_formal) == 256
    assert len(evaluation) == 512
    assert len(evaluation_l4) == 512
    assert len(stress) == 4096


def test_auxiliary_cohorts_are_tagged_and_materialize_as_their_own_roles():
    group_id = phase_l_group_ids("development_l2")[0]
    sample = make_phase_l_group(group_id, reference_count=2)

    assert sample["role"] == "development_l2"
    assert sample["noisy_reference_hr"].shape == (2, 128, 128)


def test_group_generation_is_deterministic_and_keeps_unbounded_noisy_references():
    group_id = phase_l_group_ids("train")[0]
    first = make_phase_l_group(group_id, looks=1, reference_count=1)
    second = make_phase_l_group(group_id, looks=1, reference_count=1)

    assert first["role"] == "train"
    assert first["clean_hr"].shape == (128, 128)
    assert first["input_lr"].shape == (64, 64)
    assert first["noisy_reference_hr"].shape == (1, 128, 128)
    assert np.array_equal(first["clean_hr"], second["clean_hr"])
    assert np.array_equal(first["input_lr"], second["input_lr"])
    assert np.array_equal(first["noisy_reference_hr"], second["noisy_reference_hr"])
    assert float(first["noisy_reference_hr"].max()) > 1.0
    assert LOOKS_LEVELS == (1, 2, 4, 8)


def test_reference_count_does_not_change_the_paired_input_noise():
    group_id = phase_l_group_ids("development")[0]
    one = make_phase_l_group(group_id, looks=4, reference_count=1)
    four = make_phase_l_group(group_id, looks=4, reference_count=4)

    assert np.array_equal(one["input_lr"], four["input_lr"])
    assert np.array_equal(one["noisy_reference_hr"][0], four["noisy_reference_hr"][0])
    assert four["noisy_reference_hr"].shape == (4, 128, 128)


def test_input_reference_noise_correlation_changes_references_but_preserves_input():
    group_id = phase_l_group_ids("development")[16]
    independent = make_phase_l_group(group_id, looks=4, input_reference_noise_correlation=0.0)
    correlated = make_phase_l_group(group_id, looks=4, input_reference_noise_correlation=0.6)

    assert np.array_equal(independent["input_lr"], correlated["input_lr"])
    assert independent["input_reference_noise_correlation_observed"] < 0.1
    assert correlated["input_reference_noise_correlation_observed"] > (
        independent["input_reference_noise_correlation_observed"] + 0.1
    )


def test_reference_noise_correlation_is_independent_of_input_reference_correlation():
    group_id = phase_l_group_ids("development")[17]
    independent = make_phase_l_group(group_id, reference_count=4, reference_noise_correlation=0.0)
    correlated = make_phase_l_group(group_id, reference_count=4, reference_noise_correlation=0.6)

    assert np.array_equal(independent["input_lr"], correlated["input_lr"])
    assert independent["input_reference_noise_correlation_observed"] < 0.1
    assert correlated["input_reference_noise_correlation_observed"] < 0.1
    assert independent["reference_noise_correlation_observed"] < 0.1
    assert correlated["reference_noise_correlation_observed"] > 0.45


def test_correlations_must_form_a_valid_shared_input_covariance():
    group_id = phase_l_group_ids("development")[18]

    with pytest.raises(ValueError, match="input_reference_noise_correlation²"):
        make_phase_l_group(
            group_id,
            input_reference_noise_correlation=0.6,
            reference_noise_correlation=0.3,
        )


def test_input_noise_spatial_correlation_is_separately_controlled_and_measured():
    group_id = phase_l_group_ids("development")[19]
    independent = make_phase_l_group(group_id, input_noise_spatial_sigma=0.0)
    spatial = make_phase_l_group(group_id, input_noise_spatial_sigma=1.5)

    assert np.array_equal(independent["clean_lr"], spatial["clean_lr"])
    assert not np.array_equal(independent["input_lr"], spatial["input_lr"])
    assert independent["input_noise_spatial_lag1_observed"] < 0.15
    assert spatial["input_noise_spatial_lag1_observed"] > (
        independent["input_noise_spatial_lag1_observed"] + 0.2
    )


def test_local_change_and_psf_controls_preserve_scene_and_noise_randomness():
    group_id = phase_l_group_ids("development")[24]
    baseline = make_phase_l_group(group_id, psf_sigma=0.8)
    changed = make_phase_l_group(group_id, psf_sigma=1.2, local_change_fraction=0.1, shift_px=0.5)

    assert np.array_equal(baseline["clean_hr"], changed["clean_hr"])
    assert np.array_equal(baseline["input_noise_multiplier_lr"], changed["input_noise_multiplier_lr"])
    assert not np.array_equal(baseline["clean_lr"], changed["clean_lr"])
    assert not np.array_equal(baseline["reference_hr_clean"], changed["reference_hr_clean"])


def test_gamma_multiplier_has_unit_mean_and_variance_inverse_looks():
    looks = 4
    multiplier = sample_gamma_multiplier((1_000_000,), looks=looks, seed=31)

    assert float(multiplier.mean()) == pytest.approx(1.0, abs=0.004)
    assert float(multiplier.var()) == pytest.approx(1.0 / looks, abs=0.003)


def test_data_generator_rejects_unfrozen_noise_parameters():
    group_id = phase_l_group_ids("train")[0]

    with pytest.raises(ValueError, match="looks"):
        make_phase_l_group(group_id, looks=3)
    with pytest.raises(ValueError, match="reference_count"):
        make_phase_l_group(group_id, reference_count=0)
    with pytest.raises(ValueError, match="psf_sigma"):
        make_phase_l_group(group_id, psf_sigma=0.0)


def test_bank_can_materialize_a_fixed_stress_subset_without_full_namespace():
    ids = phase_l_group_ids("stress")[:2]
    bank = make_phase_l_bank("stress", group_ids=ids, reference_count=2)

    assert bank["group_ids"].tolist() == list(ids)
    assert bank["noisy_reference_hr"].shape == (2, 2, 128, 128)
    with pytest.raises(ValueError, match="全部属于指定 role"):
        make_phase_l_bank("stress", group_ids=(phase_l_group_ids("evaluation")[0],))
