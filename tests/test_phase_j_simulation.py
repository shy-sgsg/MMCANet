from __future__ import annotations

import numpy as np

import phase_j_simulation as simulation


def test_persistent_step_changes_only_the_predeclared_quarter_area():
    result = simulation.simulate_group(
        dates=np.arange(12, dtype=float),
        n_looks=64,
        seed=25,
        scene_kind="uniform",
        change_form="step",
        change_percent=20,
        affected_area_fraction=0.25,
        registration_drift_pixels=0,
        image_shape=(32, 32),
    )

    clean = result["clean"]
    assert clean.shape == (12, 32, 32)
    assert result["valid_mask"].all()
    assert np.isclose(clean[5].mean(), 1.0)
    assert np.isclose(clean[11].mean(), 1.05)
    assert np.isclose(clean[11, result["change_mask"]].mean() / clean[5, result["change_mask"]].mean(), 1.2)


def test_simulation_is_deterministic_for_a_fixed_seed():
    kwargs = dict(
        dates=np.arange(12, dtype=float),
        n_looks=2,
        seed=101,
        scene_kind="heterogeneous",
        change_form="linear",
        change_percent=10,
        affected_area_fraction=0.25,
        registration_drift_pixels=0.5,
        image_shape=(32, 32),
    )
    first = simulation.simulate_group(**kwargs)
    second = simulation.simulate_group(**kwargs)

    assert np.array_equal(first["observations"], second["observations"], equal_nan=True)
    assert np.array_equal(first["valid_mask"], second["valid_mask"])


def test_metric_validation_rejects_overlapping_calibration_and_holdout_seeds():
    sampling = {
        "primary_null_n_calibration": 500,
        "primary_null_n_holdout_per_look": 200,
        "primary_20_percent_step_n_holdout_per_look": 200,
        "stress_n_holdout_per_stratum_per_look": 30,
        "calibration_seed_base": 2026120301,
        "holdout_seed_base": 2026120391,
    }

    try:
        simulation.validate_metric_seed_streams(sampling, [1, 2])
    except ValueError as exc:
        assert "overlap" in str(exc).lower()
    else:
        raise AssertionError("overlapping calibration and holdout seeds must fail closed")


def test_corrected_metric_seed_streams_are_disjoint():
    sampling = {
        "primary_null_n_calibration": 500,
        "primary_null_n_holdout_per_look": 200,
        "primary_20_percent_step_n_holdout_per_look": 200,
        "stress_n_holdout_per_stratum_per_look": 30,
        "calibration_seed_base": 2026120301,
        "holdout_seed_base": 2026120901,
    }

    assert simulation.validate_metric_seed_streams(sampling, [1, 2, 4, 8, 16, 32, 64]) is True
