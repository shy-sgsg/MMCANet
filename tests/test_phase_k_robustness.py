from __future__ import annotations

import numpy as np
import pytest

import scripts.run_phase_k as phase_k_runner
from scripts.phase_k_robustness import (
    perturb_reference,
    perturb_supervision_target,
    simulate_reference_supervision_bias,
)


def test_independent_noisy_reference_is_unbiased_and_has_zero_conditional_gradient():
    result = simulate_reference_supervision_bias(
        true_intensity=0.4, looks=4, rho=0.0, delta=0.0, samples=200_000, seed=41
    )

    assert result["reference_target_mean_ratio"] == pytest.approx(1.0, abs=0.01)
    assert abs(result["mse_gradient_at_truth_mean"]) < 0.01
    assert result["conditional_target_mean_ratio_range"] < 0.03


def test_correlated_reference_creates_conditional_bias_and_global_change_creates_mean_bias():
    independent = simulate_reference_supervision_bias(
        true_intensity=0.4, looks=4, rho=0.0, delta=0.0, samples=200_000, seed=51
    )
    correlated = simulate_reference_supervision_bias(
        true_intensity=0.4, looks=4, rho=0.6, delta=0.0, samples=200_000, seed=51
    )
    changed = simulate_reference_supervision_bias(
        true_intensity=0.4, looks=4, rho=0.0, delta=0.1, samples=200_000, seed=51
    )

    assert independent["empirical_noise_correlation"] == pytest.approx(0.0, abs=0.01)
    assert correlated["empirical_noise_correlation"] == pytest.approx(0.6, abs=0.01)
    assert correlated["conditional_target_mean_ratio_range"] > 0.4
    assert changed["reference_target_mean_ratio"] == pytest.approx(1.1, abs=0.01)
    assert changed["relative_target_mean_bias"] == pytest.approx(0.1, abs=0.01)


def test_reference_perturbation_keeps_shape_and_applies_global_local_and_fractional_shift():
    yy, xx = np.mgrid[:32, :32]
    reference = (0.1 + 0.7 * (xx >= 16)).astype(np.float32)
    changed = perturb_reference(
        reference,
        global_scale=1.1,
        local_change=(slice(8, 16), slice(8, 16), 1.2),
        shift_x=0.5,
        shift_y=0.0,
    )

    assert changed.shape == reference.shape
    assert np.isfinite(changed).all()
    assert not np.array_equal(changed, reference)
    assert changed[10, 10] != pytest.approx(reference[10, 10])


def test_noisy_target_perturbation_preserves_values_above_one():
    target = np.full((32, 32), 1.2, dtype=np.float32)
    changed = perturb_supervision_target(
        target,
        global_scale=1.1,
        local_change=(slice(8, 16), slice(8, 16), 1.2),
        shift_x=0.5,
    )

    assert changed.shape == target.shape
    assert np.isfinite(changed).all()
    assert changed.max() > 1.3
    assert target.max() == pytest.approx(1.2)


def test_robustness_training_does_not_mutate_cached_target_bank(monkeypatch):
    shared = {
        "inputs": np.zeros((2, 1, 64, 64), dtype=np.float32),
        "targets": np.full((2, 1, 128, 128), 1.2, dtype=np.float32),
        "group_ids": np.array([700_000_000, 700_000_001]),
    }
    captured = {}
    monkeypatch.setattr(
        phase_k_runner,
        "_load_protocol",
        lambda: (
            {"resources": {"amp_scaler": {"init_scale": 4096.0, "growth_interval": 1_000_000}}},
            "protocol-sha",
        ),
    )
    monkeypatch.setattr(
        phase_k_runner,
        "_materialize",
        lambda *args, **kwargs: (shared, {"scene_types": ["a", "b"]}, "manifest-sha"),
    )

    def capture_train_model(**kwargs):
        captured["train"] = kwargs["train_targets"].copy()
        captured["selection"] = kwargs["selection_targets"].copy()
        return {"status": "captured"}

    monkeypatch.setattr(phase_k_runner, "train_model", capture_train_model)
    phase_k_runner._run_training_case(
        method_id="K-B3",
        seed=123,
        updates=1,
        cache={},
        robustness={"name": "global_10pct", "global_delta": 0.1},
    )

    assert shared["targets"].max() == pytest.approx(1.2)
    assert captured["train"].max() == pytest.approx(1.32)
    assert captured["selection"].max() == pytest.approx(1.32)
