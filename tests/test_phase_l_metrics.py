from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_l_metrics import evaluate_edge_metrics, evaluate_restoration_metrics, make_homogeneous_mask


def test_edge_free_reference_marks_edge_shape_metrics_not_applicable():
    reference = np.zeros((16, 16), dtype=np.float32)
    prediction = np.zeros_like(reference)

    result = evaluate_edge_metrics(prediction, reference)

    assert result["edge_status"] == "NOT_APPLICABLE"
    assert result["edge_position_error_px"] is None
    assert result["edge_amplitude_mae"] is None
    assert result["edge_width_abs_error_px"] is None
    assert result["edge_direction_alignment"] is None
    assert result["edge_missing_fraction"] is None
    assert result["spurious_edge_fraction"] == 0.0


def test_edge_free_reference_still_charges_spurious_predicted_edges():
    reference = np.zeros((16, 16), dtype=np.float32)
    prediction = np.zeros_like(reference)
    prediction[:, 8:] = 0.5

    result = evaluate_edge_metrics(prediction, reference)

    assert result["edge_status"] == "NOT_APPLICABLE"
    assert result["spurious_edge_fraction"] > 0.0


def test_vanished_prediction_edge_gets_defined_full_miss_penalties():
    reference = np.zeros((16, 16), dtype=np.float32)
    reference[:, 8:] = 0.5
    prediction = np.zeros_like(reference)

    result = evaluate_edge_metrics(prediction, reference)

    assert result["edge_status"] == "APPLICABLE"
    assert result["edge_missing_fraction"] == 1.0
    assert result["edge_amplitude_mae"] > 0.0
    assert result["edge_position_error_px"] == pytest.approx(np.hypot(15, 15))
    assert result["edge_width_abs_error_px"] == 8.0
    assert result["edge_direction_alignment"] == 0.0


def test_edge_metric_rejects_nonfinite_prediction_instead_of_dropping_sample():
    reference = np.zeros((16, 16), dtype=np.float32)
    prediction = reference.copy()
    prediction[3, 4] = np.nan

    with pytest.raises(ValueError, match="prediction.*finite"):
        evaluate_edge_metrics(prediction, reference)


def test_identical_reference_edge_has_zero_geometry_error_and_unit_alignment():
    reference = np.zeros((24, 24), dtype=np.float32)
    reference[:, 12:] = 0.5

    result = evaluate_edge_metrics(reference.copy(), reference)

    assert result["edge_status"] == "APPLICABLE"
    assert result["edge_position_error_px"] == 0.0
    assert result["edge_amplitude_mae"] == 0.0
    assert result["edge_width_abs_error_px"] == 0.0
    assert result["edge_direction_alignment"] == pytest.approx(1.0)
    assert result["edge_missing_fraction"] == 0.0
    assert result["spurious_edge_fraction"] == 0.0


def test_edge_metric_rejects_shape_and_reference_range_mismatches():
    reference = np.zeros((16, 16), dtype=np.float32)

    with pytest.raises(ValueError, match="shape"):
        evaluate_edge_metrics(np.zeros((16, 15), dtype=np.float32), reference)
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        evaluate_edge_metrics(reference, np.full((16, 16), 1.1, dtype=np.float32))


def test_edge_metric_preserves_finite_prediction_values_above_one():
    reference = np.zeros((16, 16), dtype=np.float32)
    prediction = np.full((16, 16), 1.1, dtype=np.float32)

    result = evaluate_edge_metrics(prediction, reference)

    assert result["edge_status"] == "NOT_APPLICABLE"
    assert result["spurious_edge_fraction"] == 0.0


def test_restoration_metrics_known_case_and_prediction_above_unit_range():
    _, x = np.mgrid[:32, :32].astype(np.float32)
    reference = np.where(x < 16, 0.2, 0.8).astype(np.float32)
    exact = evaluate_restoration_metrics(reference, reference)
    offset = evaluate_restoration_metrics(reference + 0.1, reference)

    assert exact["mse"] == pytest.approx(0.0)
    assert exact["mae"] == pytest.approx(0.0)
    assert exact["ssim"] == pytest.approx(1.0)
    assert offset["radiometric_bias"] == pytest.approx(0.1, abs=1e-6)
    assert offset["mae"] == pytest.approx(0.1, abs=1e-6)
    assert offset["psnr_db"] == pytest.approx(20.0, abs=1e-5)
    assert np.isfinite(offset["ssim"])


def test_homogeneous_roi_uses_reference_and_reports_empty_roi():
    reference = np.tile(np.linspace(0.2, 0.8, 40, dtype=np.float32), (40, 1))
    mask = make_homogeneous_mask(reference, max_local_std=0.005, border=8)
    metrics = evaluate_restoration_metrics(reference, reference, homogeneous_mask=mask)
    empty = evaluate_restoration_metrics(
        reference,
        reference,
        homogeneous_mask=np.zeros_like(reference, dtype=bool),
    )

    assert mask.dtype == np.bool_
    assert metrics["homogeneous_pixel_count"] == int(mask.sum())
    assert empty["homogeneous_pixel_count"] == 0
    assert empty["homogeneous_residual_std"] is None
