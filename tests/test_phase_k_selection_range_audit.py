import numpy as np
import pytest

from scripts.phase_k_selection_range_audit import summarize_prediction_range


def test_prediction_range_reports_raw_and_clipped_psnr():
    prediction = np.array([[[-0.2, 0.5], [1.3, 0.7]]], dtype=np.float32)
    target = np.array([[[0.1, 0.6], [0.9, 0.7]]], dtype=np.float32)

    result = summarize_prediction_range(prediction, target)

    assert result["image_count"] == 1
    assert result["pixel_count"] == 4
    assert result["pixels_below_zero"] == 1
    assert result["pixels_above_one"] == 1
    assert result["fraction_outside_0_1"] == 0.5
    assert result["mean_clipped_psnr_db"] > result["mean_raw_psnr_db"]
    assert result["mean_clipped_minus_raw_psnr_db"] > 0


def test_noisy_selection_target_may_exceed_unit_interval():
    prediction = np.array([[[0.5, 0.8]]], dtype=np.float32)
    target = np.array([[[0.5, 1.4]]], dtype=np.float32)

    result = summarize_prediction_range(prediction, target)

    assert result["target_min"] == pytest.approx(0.5)
    assert result["target_max"] == pytest.approx(1.4)


@pytest.mark.parametrize(
    ("prediction", "target"),
    [
        (np.zeros((1, 2, 2), dtype=np.float32), np.zeros((1, 2, 3), dtype=np.float32)),
        (np.array([[[np.nan]]], dtype=np.float32), np.zeros((1, 1, 1), dtype=np.float32)),
        (np.zeros((1, 1, 1), dtype=np.float32), np.array([[[np.inf]]], dtype=np.float32)),
    ],
)
def test_prediction_range_rejects_invalid_inputs(prediction, target):
    with pytest.raises(ValueError):
        summarize_prediction_range(prediction, target)
