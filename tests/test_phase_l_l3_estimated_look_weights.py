import numpy as np
import pytest

from scripts.phase_l_l3_estimated_look_weights_mc import estimate_look_weights
from scripts.phase_l_l3_calibration_sensitivity_mc import simulate
from scripts.phase_l_l3_reference_correlation_mc import simulate as simulate_reference_correlation


def test_estimate_look_weights_recovers_exact_two_point_moments():
    looks = np.asarray([1, 1, 2, 2, 4, 4, 8, 8], dtype=np.float64)
    offsets = 1.0 / np.sqrt(2.0 * looks)
    calibration = np.stack((1.0 - offsets, 1.0 + offsets), axis=1)[None, :, :]

    weights = estimate_look_weights(calibration)

    np.testing.assert_allclose(weights, (looks / looks.sum())[None, :], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(weights.sum(axis=1), np.ones((1,)), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(
    "calibration",
    [
        np.ones((2, 3, 1), dtype=np.float64),
        np.asarray([[[1.0, np.nan], [1.0, 2.0]]]),
        np.asarray([[[1.0, 1.0], [1.0, 2.0]]]),
    ],
)
def test_estimate_look_weights_rejects_invalid_calibration(calibration):
    with pytest.raises(ValueError):
        estimate_look_weights(calibration)


def test_calibration_sensitivity_runs_one_frozen_stress_condition():
    protocol = {
        "protocol_id": "phase_l_l3_calibration_sensitivity_mc_v1",
        "design": {
            "true_looks": [1, 1, 2, 2, 4, 4, 8, 8],
            "references_per_fusion": 8,
            "calibration_pixel_count": 64,
            "target_clean_intensity": 0.5,
            "scene_intensity_coefficients_of_variation": [0.0],
            "noise_spatial_block_sizes_pixels": [1],
            "replicates_per_condition": 1000,
            "seed": 20261219,
            "reference_noise_correlation": 0.0,
        },
    }

    result = simulate(protocol)

    assert result["conditions_count"] == 1
    assert result["bias_checks_passed"] == result["bias_checks_total"] == 3
    assert result["records"][0]["condition_useful_under_protocol_rule"] is True


def test_reference_correlation_simulation_preserves_gamma_marginal_contract():
    protocol = {
        "protocol_id": "phase_l_l3_reference_correlation_mc_v1",
        "design": {
            "true_looks": [1, 1, 2, 2, 4, 4, 8, 8],
            "references_per_fusion": 8,
            "target_clean_intensity": 0.5,
            "calibration_pixel_count": 64,
            "common_gamma_shapes": [0.0, 0.3, 0.8],
            "replicates_per_condition": 1000,
            "seed": 20261220,
            "spatial_correlation": 0.0,
        },
    }

    result = simulate_reference_correlation(protocol)

    assert result["conditions_count"] == 3
    assert result["bias_checks_passed"] == result["bias_checks_total"] == 12
    empirical = np.asarray(result["records"][-1]["empirical_pairwise_reference_noise_correlation"])
    assert empirical[0, 1] > 0.65
    np.testing.assert_allclose(np.diag(empirical), np.ones((8,)), atol=1e-12)
