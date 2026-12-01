import numpy as np
import pytest


def test_identical_reference_has_zero_error_and_unit_ssim():
    from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction

    reference = np.full((64, 64), 0.4, dtype=np.float32)
    metrics = evaluate_prediction(reference, reference)

    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert np.isinf(metrics["psnr_db"])
    assert metrics["ssim"] == pytest.approx(1.0)
    assert metrics["flat_region_mae"] == pytest.approx(0.0)


def test_known_constant_error_uses_data_range_one():
    from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction

    reference = np.full((64, 64), 0.4, dtype=np.float32)
    prediction = np.full((64, 64), 0.5, dtype=np.float32)
    metrics = evaluate_prediction(prediction, reference)

    assert metrics["rmse"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["mae"] == pytest.approx(0.1, abs=1e-6)
    assert metrics["psnr_db"] == pytest.approx(20.0, abs=1e-4)


@pytest.mark.parametrize(
    "prediction,reference",
    [
        (np.zeros((32, 32), dtype=np.float32), np.zeros((64, 64), dtype=np.float32)),
        (np.full((64, 64), np.nan, dtype=np.float32), np.zeros((64, 64), dtype=np.float32)),
        (np.zeros((64, 64), dtype=np.float32), np.full((64, 64), np.inf, dtype=np.float32)),
    ],
)
def test_invalid_metric_inputs_fail_closed(prediction, reference):
    from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction

    with pytest.raises(ValueError):
        evaluate_prediction(prediction, reference)


def test_masks_come_only_from_reference_and_cover_bright_points():
    from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import reference_masks

    reference = np.full((64, 64), 0.2, dtype=np.float32)
    reference[30:32, 30:32] = 0.98
    masks = reference_masks(reference)

    assert set(masks) == {"edge", "flat", "bright_point", "background"}
    assert masks["bright_point"].sum() == pytest.approx(41, abs=0)
    assert masks["bright_point"][30:32, 30:32].all()
    assert int(masks["background"].sum()) == 60 * 60 - 4


def test_all_predictions_share_fixed_range_clamp_and_report_clipped_fraction():
    from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction

    reference = np.full((64, 64), 0.2, dtype=np.float32)
    prediction = np.full((64, 64), 1.2, dtype=np.float32)
    metrics = evaluate_prediction(prediction, reference)

    assert metrics["prediction_clipped_fraction"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.8, abs=1e-6)
