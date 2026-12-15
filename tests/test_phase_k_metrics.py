from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from scripts.phase_k_metrics import evaluate_csd_decomposition, evaluate_phase_k
from scripts.phase_k_models import PhaseKOutput


def test_perfect_prediction_has_known_global_and_structural_metrics():
    yy, xx = np.mgrid[0:32, 0:32]
    reference = (0.2 + 0.4 * (xx >= 16)).astype(np.float32)

    metrics = evaluate_phase_k(reference, reference.copy())

    assert math.isinf(metrics["psnr_db"])
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["ssim"] == pytest.approx(1.0)
    assert metrics["mean_intensity_bias"] == pytest.approx(0.0)
    assert metrics["relative_mean_intensity_bias"] == pytest.approx(0.0)
    assert metrics["edge_amplitude_mae"] == pytest.approx(0.0)
    assert metrics["prediction_clipped_fraction"] == pytest.approx(0.0)


def test_fixed_offset_has_expected_psnr_mae_and_radiometric_bias():
    reference = np.full((32, 32), 0.5, dtype=np.float32)
    prediction = np.full((32, 32), 0.4, dtype=np.float32)

    metrics = evaluate_phase_k(prediction, reference)

    assert metrics["psnr_db"] == pytest.approx(20.0)
    assert metrics["rmse"] == pytest.approx(0.1)
    assert metrics["mae"] == pytest.approx(0.1)
    assert metrics["mean_intensity_bias"] == pytest.approx(-0.1)
    assert metrics["relative_mean_intensity_bias"] == pytest.approx(-0.2)
    assert metrics["bright_pixel_mae"] == pytest.approx(0.1)


def test_csd_metrics_separate_coarse_and_proportion_errors_and_oracles():
    reference_tile = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    prediction_tile = torch.tensor([[2.0, 0.0, 0.25, 0.25], [0.0, 0.0, 0.25, 0.25]])
    reference = reference_tile.repeat(16, 8)[None, None]
    prediction = prediction_tile.repeat(16, 8)[None, None]
    coarse = torch.tensor([0.5, 0.25]).repeat(16, 8)[None, None]
    proportions = torch.full((1, 4, 16, 16), 0.25)
    proportions[:, 0, :, ::2] = 1.0
    proportions[:, 1:, :, ::2] = 0.0
    output = PhaseKOutput(prediction=prediction, coarse=coarse, proportions=proportions)

    metrics = evaluate_csd_decomposition(output, reference)

    assert metrics["coarse_mae"] == pytest.approx(0.25)
    assert metrics["valid_proportion_fraction"] == pytest.approx(1.0)
    assert metrics["proportion_mae"] > 0.0
    assert metrics["true_coarse_predicted_proportion_psnr_db"] > metrics["prediction_psnr_db"]
    assert metrics["predicted_coarse_true_proportion_psnr_db"] > metrics["prediction_psnr_db"]


def test_metrics_reject_shape_or_domain_mismatch():
    with pytest.raises(ValueError, match="shape"):
        evaluate_phase_k(np.ones((16, 16), np.float32), np.ones((16, 17), np.float32))
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        evaluate_phase_k(np.ones((16, 16), np.float32), np.full((16, 16), 2.0, np.float32))
