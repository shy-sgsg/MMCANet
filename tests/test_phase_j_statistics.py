from __future__ import annotations

import numpy as np
import warnings

import phase_j_statistics as statistics


def test_gamma_speckle_has_the_frozen_unit_mean_and_inverse_looks_variance():
    field = statistics.gamma_speckle(
        n_looks=4,
        shape=(12, 256, 256),
        rng=np.random.default_rng(20261203),
    )

    assert field.shape == (12, 256, 256)
    assert np.isfinite(field).all()
    assert abs(float(field.mean()) - 1.0) < 0.01
    assert abs(float(field.var() - 0.25)) < 0.004


def test_correlated_gamma_keeps_marginal_and_adds_spatial_and_temporal_dependence():
    field = statistics.gamma_speckle(
        n_looks=4,
        shape=(12, 128, 128),
        rng=np.random.default_rng(20261204),
        spatial_sigma=1.0,
        temporal_power_correlation=0.3,
        day_numbers=np.arange(12, dtype=float),
    )
    centered = field - field.mean()
    spatial_corr = np.corrcoef(centered[:, :, :-1].ravel(), centered[:, :, 1:].ravel())[0, 1]
    temporal_corr = np.corrcoef(centered[:-1].ravel(), centered[1:].ravel())[0, 1]

    assert abs(float(field.mean()) - 1.0) < 0.02
    assert abs(float(field.var()) - 0.25) < 0.015
    assert spatial_corr > 0.15
    assert temporal_corr > 0.15


def test_day_numbers_preserve_the_actual_irregular_date_gaps():
    dates = ["2023-01-01T00:00:00Z", "2023-01-11T00:00:00Z", "2023-02-01T00:00:00Z"]

    assert np.array_equal(statistics.parse_day_numbers(dates), np.array([0.0, 10.0, 31.0]))


def test_m0_constant_series_has_zero_trend_and_passes_the_legacy_threshold():
    values = np.ones((12, 32, 32), dtype=np.float32)
    result = statistics.m0_pixel_trend_summary(values, np.arange(12, dtype=float))

    assert result["median"] == 0.0
    assert result["p95"] == 0.0
    assert result["maximum"] == 0.0
    assert result["fraction_maximum_le_threshold"] == 1.0


def test_m0_ignores_all_invalid_pixels_without_emitting_empty_mean_warning():
    values = np.ones((12, 16, 16), dtype=np.float32)
    values[:, 0, :] = np.nan
    values[:, :, 0] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = statistics.m0_pixel_trend_summary(values, np.arange(12, dtype=float))

    assert result["valid_pixel_count"] == 225
    assert result["maximum"] == 0.0


def test_m1_region_mean_recovers_known_full_span_linear_change():
    series = 1.0 + 0.2 * np.linspace(0.0, 1.0, 12)
    values = np.broadcast_to(series[:, None, None], (12, 32, 32)).copy()
    result = statistics.m1_region_trend(values, np.arange(12, dtype=float), roi_size=16)

    assert abs(result["maximum_absolute_effect"] - (0.2 / 1.1)) < 1e-6
    assert result["n_rois"] == 4


def test_m2_gamma_likelihood_ratio_detects_a_known_step_change():
    values = np.ones((12, 16, 16), dtype=np.float32)
    values[6:] *= 1.2
    result = statistics.m2_gamma_lrt(values, n_looks=4, roi_size=8)

    assert result["maximum_likelihood_ratio"] > 0.0
    assert result["change_point_index"] == 6


def test_m3_median_cell_trend_is_robust_to_one_spatial_outlier():
    values = np.ones((12, 16, 16), dtype=np.float32)
    values[6, 0, 0] = 1e6
    result = statistics.m3_robust_region_trend(values, np.arange(12, dtype=float), roi_size=16, bootstrap_replicates=50, seed=10)

    assert abs(result["maximum_absolute_effect"]) < 0.02
    assert np.isfinite(result["interval_low"])
    assert np.isfinite(result["interval_high"])


def test_m3_reports_a_bootstrap_studentized_effect():
    rng = np.random.default_rng(322)
    values = rng.gamma(shape=8.0, scale=1.0 / 8.0, size=(12, 16, 16)).astype(np.float32)
    values *= np.linspace(1.0, 1.2, 12, dtype=np.float32)[:, None, None]

    result = statistics.m3_robust_region_trend(
        values, np.arange(12, dtype=float), roi_size=16,
        bootstrap_replicates=25, seed=19,
    )

    assert result["maximum_studentized_statistic"] > 0.0
    assert np.isfinite(result["maximum_studentized_statistic"])


def test_cross_reference_error_preserves_the_signed_estimate():
    estimate = statistics.cross_reference_error(
        prediction=np.array([1.5, 1.5]),
        reference_a=np.array([1.1, 1.9]),
        reference_b=np.array([0.9, 2.1]),
    )

    assert abs(estimate - 0.24) < 1e-12


def test_exact_binomial_interval_reports_uncertainty_for_zero_false_rejections():
    low, high = statistics.clopper_pearson_interval(successes=0, trials=200, confidence=0.95)

    assert low == 0.0
    assert 0.014 < high < 0.016


def test_scene_statistics_uses_one_maximum_per_independent_group():
    values = np.ones((12, 32, 32), dtype=np.float32)
    result = statistics.scene_statistics(values, np.arange(12, dtype=float), n_looks=4, roi_sizes=(8, 16, 32), m3_bootstrap_replicates=25)

    assert result["m0"]["maximum"] == 0.0
    assert result["m1_statistic"] == 0.0
    assert result["m2_statistic"] == 0.0
    assert result["m3_statistic"] == 0.0
    assert result["per_roi_size"][8]["m3"]["maximum_studentized_statistic"] == 0.0
    assert set(result["per_roi_size"]) == {8, 16, 32}


def test_calibration_cutoff_uses_a_conservative_empirical_quantile():
    threshold = statistics.calibration_cutoff(np.arange(100, dtype=float), alpha=0.05)

    assert threshold == 95.0
