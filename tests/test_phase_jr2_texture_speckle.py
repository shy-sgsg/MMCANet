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
        "phase_jr2_texture_speckle_under_test", ROOT / "scripts/phase_jr2_texture_speckle.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_temporal_gamma_reference_variance_matches_closed_form():
    theory = _module().theoretical_noise_variance
    assert theory(4, 3, 0.0) == pytest.approx(1 / 12)
    assert theory(4, 3, 0.5) == pytest.approx(5.5 / 36)
    assert theory(8, 1, 0.9) == pytest.approx(1 / 8)


def test_texture_field_is_positive_unit_mean_and_has_requested_cv():
    texture_field = _module().texture_field
    field = texture_field((256, 256), 0.35, np.random.default_rng(117), smooth_sigma=2.0)
    assert field.shape == (256, 256)
    assert np.isfinite(field).all() and np.all(field > 0)
    assert float(field.mean()) == pytest.approx(1.0, abs=1e-6)
    assert float(field.std() / field.mean()) == pytest.approx(0.35, abs=0.01)


def test_s2_cancels_common_reference_bias_but_tracks_independent_difference():
    estimate_s2 = _module().estimate_s2
    truth = np.ones((64, 64), dtype=np.float64)
    rng = np.random.default_rng(81)
    noise_a = rng.normal(0.0, 0.1, size=truth.shape)
    noise_b = rng.normal(0.0, 0.1, size=truth.shape)
    a = truth * (1.0 + noise_a)
    b = truth * (1.0 + noise_b)
    baseline = estimate_s2(a, b, truth)
    common_shifted = estimate_s2(a + 0.05, b + 0.05, truth)
    assert common_shifted == pytest.approx(baseline)
    assert baseline == pytest.approx(0.01, abs=0.003)


def test_s1_and_s3_use_known_truth_to_isolate_multiplicative_residuals():
    module = _module()
    truth = np.full((64, 64), 2.0, dtype=np.float64)
    residuals = np.stack([
        np.full_like(truth, -0.1),
        np.full_like(truth, 0.1),
        np.full_like(truth, -0.1),
        np.full_like(truth, 0.1),
    ])
    observations = truth[None, ...] * (1.0 + residuals)
    assert module.estimate_s1(observations[:2], truth) == pytest.approx(0.02)
    assert module.estimate_s3(observations, truth) == pytest.approx(0.0133333333333333)
