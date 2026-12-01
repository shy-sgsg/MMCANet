import numpy as np
import pytest


def test_top_one_percent_mask_is_a_reference_only_high_intensity_roi():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import high_intensity_pixel_roi

    reference = np.arange(16, dtype=np.float32).reshape(4, 4) / 15.0

    mask = high_intensity_pixel_roi(reference, fraction=0.25)

    assert int(mask.sum()) == 4
    assert mask.reshape(-1).tolist() == [
        False, False, False, False,
        False, False, False, False,
        False, False, False, False,
        True, True, True, True,
    ]


def test_generator_point_region_reports_bias_peak_and_local_structure_errors():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import generator_point_diagnostics

    reference = np.full((9, 9), 0.2, dtype=np.float32)
    reference[4, 4] = 0.9
    prediction = reference.copy()
    points = [{"cx": 4.0, "cy": 4.0, "sigma": 1.0, "strength": 0.7}]

    exact = generator_point_diagnostics(prediction, reference, points)
    assert exact["generator_point_count"] == 1
    assert exact["generator_point_support_signed_mean_bias"] == pytest.approx(0.0)
    assert exact["generator_point_support_absolute_mean_bias"] == pytest.approx(0.0)
    assert exact["generator_point_support_pixel_mae"] == pytest.approx(0.0)
    assert exact["generator_point_peak_abs_error_max"] == pytest.approx(0.0)
    assert exact["generator_point_local_7x7_rmse"] == pytest.approx(0.0)

    prediction[4, 4] = 0.5
    degraded = generator_point_diagnostics(prediction, reference, points)
    assert degraded["generator_point_support_signed_mean_bias"] == pytest.approx(-0.4 / 13.0, abs=1e-7)
    assert degraded["generator_point_support_absolute_mean_bias"] == pytest.approx(0.4 / 13.0, abs=1e-7)
    assert degraded["generator_point_support_pixel_mae"] == pytest.approx(0.4 / 13.0, abs=1e-7)
    assert degraded["generator_point_peak_abs_error_max"] == pytest.approx(0.4, abs=1e-7)
    assert degraded["generator_point_local_7x7_rmse"] == pytest.approx(np.sqrt(0.16 / 49.0), abs=1e-7)


def _metrics(prediction, reference, mask=None):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import bright_point_metrics

    if mask is None:
        mask = np.ones(np.asarray(reference).shape, dtype=bool)
    return bright_point_metrics(prediction, reference, mask)


def test_opposite_signed_residuals_cancel_bias_but_not_pixel_mae():
    reference = np.array([[0.7, 0.3]], dtype=np.float32)
    prediction = np.array([[0.2, 0.8]], dtype=np.float32)

    result = _metrics(prediction, reference)

    assert result["bright_point_signed_mean_bias"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_absolute_mean_bias"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_pixel_mae"] == pytest.approx(0.5, abs=1e-7)


@pytest.mark.parametrize(
    ("prediction", "expected_signed", "expected_absolute"),
    [
        (np.full((2, 2), 0.6, dtype=np.float32), 0.1, 0.1),
        (np.full((2, 2), 0.4, dtype=np.float32), -0.1, 0.1),
    ],
)
def test_uniform_positive_and_negative_bias(prediction, expected_signed, expected_absolute):
    reference = np.full((2, 2), 0.5, dtype=np.float32)

    result = _metrics(prediction, reference)

    assert result["bright_point_signed_mean_bias"] == pytest.approx(expected_signed, abs=1e-6)
    assert result["bright_point_absolute_mean_bias"] == pytest.approx(expected_absolute, abs=1e-6)
    assert result["bright_point_pixel_mae"] == pytest.approx(expected_absolute, abs=1e-6)


def test_perfect_reconstruction_has_zero_bias_and_mae():
    reference = np.array([[0.0, 0.4], [0.75, 1.0]], dtype=np.float32)

    result = _metrics(reference.copy(), reference)

    for key in (
        "bright_point_signed_mean_bias",
        "bright_point_absolute_mean_bias",
        "bright_point_pixel_mae",
        "bright_point_signed_mean_bias_preclip",
        "bright_point_absolute_mean_bias_preclip",
        "bright_point_pixel_mae_preclip",
    ):
        assert result[key] == pytest.approx(0.0, abs=1e-8)
    assert result["prediction_out_of_range_fraction"] == pytest.approx(0.0)


def test_empty_mask_and_non_boolean_or_wrong_shape_masks_fail():
    reference = np.full((2, 2), 0.5, dtype=np.float32)
    prediction = reference.copy()

    with pytest.raises(ValueError, match="不可为空"):
        _metrics(prediction, reference, np.zeros((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="布尔"):
        _metrics(prediction, reference, np.ones((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="尺寸"):
        _metrics(prediction, reference, np.ones((1, 2), dtype=bool))


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_prediction_or_reference_fails(bad_value):
    reference = np.full((2, 2), 0.5, dtype=np.float32)
    prediction = reference.copy()
    prediction[0, 0] = bad_value
    with pytest.raises(ValueError, match="有限"):
        _metrics(prediction, reference)

    prediction = reference.copy()
    invalid_reference = reference.copy()
    invalid_reference[0, 0] = bad_value
    with pytest.raises(ValueError, match="有限"):
        _metrics(prediction, invalid_reference)


def test_common_clip_is_primary_and_unclipped_diagnostics_are_retained():
    prediction = np.array([[-0.2, 1.2]], dtype=np.float32)
    reference = np.array([[0.1, 0.9]], dtype=np.float32)

    result = _metrics(prediction, reference)

    assert result["bright_point_signed_mean_bias"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_absolute_mean_bias"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_pixel_mae"] == pytest.approx(0.1, abs=1e-7)
    assert result["bright_point_signed_mean_bias_preclip"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_absolute_mean_bias_preclip"] == pytest.approx(0.0, abs=1e-7)
    assert result["bright_point_pixel_mae_preclip"] == pytest.approx(0.3, abs=1e-7)
    assert result["prediction_out_of_range_fraction"] == pytest.approx(1.0)
    assert result["bright_roi_out_of_range_fraction"] == pytest.approx(1.0)


def test_prediction_reference_size_mismatch_fails():
    with pytest.raises(ValueError, match="尺寸"):
        _metrics(np.zeros((2, 3), dtype=np.float32), np.zeros((2, 2), dtype=np.float32))


def test_normalized_reference_out_of_range_fails():
    with pytest.raises(ValueError, match="参考图.*范围"):
        _metrics(np.zeros((2, 2), dtype=np.float32), np.full((2, 2), 1.2, dtype=np.float32))
