from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location(
        "phase_jr3_temporal_correlation_under_test", ROOT / "scripts/phase_jr3_temporal_correlation.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_self_centering_forces_zero_sum_and_negative_independent_pair_correlation():
    module = _module()
    rng = np.random.default_rng(88)
    values = rng.gamma(shape=4.0, scale=0.25, size=(6, 20_000))
    residuals = module.centered_residuals(values)
    assert float(np.max(np.abs(residuals.sum(axis=0)))) < 1e-12
    assert module.mean_pairwise_correlation(residuals) == pytest.approx(-1 / 5, abs=0.02)


def test_independent_shared_reference_creates_positive_residual_correlation():
    module = _module()
    from phase_j_statistics import gamma_speckle

    rng = np.random.default_rng(127)
    observations = gamma_speckle(4, (8, 64, 64), rng)
    reference = gamma_speckle(4, (4, 64, 64), rng).mean(axis=0)
    residuals = module.independent_reference_residuals(observations, reference)
    assert module.mean_pairwise_correlation(residuals.reshape(8, -1)) > 0.05


def test_difference_covariance_estimator_recovers_known_power_correlation():
    module = _module()
    from phase_j_statistics import gamma_speckle

    rho = 0.6
    noise = gamma_speckle(
        4,
        (12, 80, 80),
        np.random.default_rng(903),
        temporal_power_correlation=rho,
        day_numbers=np.arange(12, dtype=float),
    )
    assert module.estimate_rho_from_differences(noise - 1.0) == pytest.approx(rho, abs=0.06)


def test_all_pair_estimand_matches_ar1_temporal_correlation_average():
    module = _module()
    rho, time_count = 0.6, 6
    expected = sum((time_count - lag) * rho**lag for lag in range(1, time_count)) / (time_count * (time_count - 1) / 2)
    assert module.all_pair_correlation_target(rho, time_count) == pytest.approx(expected)


def test_reanalysis_uses_all_pair_target_for_c0_c1_c2_and_lag_one_for_c3():
    path = ROOT / "scripts/phase_jr3_temporal_reanalysis.py"
    spec = importlib.util.spec_from_file_location("phase_jr3_temporal_reanalysis_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    common = {"time_count": "6", "true_rho": "0.6", "estimated_rho": "0.2"}
    all_pair = sum((6 - lag) * 0.6**lag for lag in range(1, 6)) / 15
    assert module.corrected_row({**common, "method": "C0"})["corrected_target"] == pytest.approx(all_pair)
    assert module.corrected_row({**common, "method": "C2"})["corrected_error"] == pytest.approx(0.2 - all_pair)
    assert module.corrected_row({**common, "method": "C3"})["corrected_target"] == pytest.approx(0.6)
