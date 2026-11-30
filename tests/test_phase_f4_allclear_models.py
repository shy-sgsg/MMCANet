import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from experiments.phase_f4_train_allclear_model import (
    build_edsr_model,
    build_method_input,
    crop_training_record,
    initialize_m2_from_m1,
    masked_l1,
    metrics_for_prediction,
)


@pytest.mark.parametrize("configured_value", [None, "invalid"])
def test_f4_runner_configures_deterministic_cublas_before_cuda_use(configured_value):
    environment = os.environ.copy()
    environment.pop("CUBLAS_WORKSPACE_CONFIG", None)
    if configured_value is not None:
        environment["CUBLAS_WORKSPACE_CONFIG"] = configured_value
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os; import experiments.phase_f4_train_allclear_model; "
            "print(os.environ.get('CUBLAS_WORKSPACE_CONFIG'))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.stdout.strip() == ":4096:8"


def test_m2_starts_as_m1_when_optical_is_missing():
    torch.manual_seed(17)
    m1 = build_edsr_model(input_channels=2, feature_width=16, blocks=2).eval()
    m2 = build_edsr_model(input_channels=6, feature_width=16, blocks=2).eval()
    initialize_m2_from_m1(m1, m2, sar_channels=2)
    sar_lr = torch.rand(1, 2, 16, 16)
    empty_optical = torch.zeros(1, 4, 16, 16)

    with torch.inference_mode():
        m1_prediction = m1(sar_lr)
        m2_prediction = m2(torch.cat((sar_lr, empty_optical), dim=1))

    torch.testing.assert_close(m1_prediction, m2_prediction, rtol=0.0, atol=1e-7)


def test_method_inputs_keep_sar_fixed_and_add_four_optical_channels():
    sar = torch.ones(2, 2, 8, 8)
    rgb = torch.full((2, 3, 8, 8), 0.25)
    valid = torch.full((2, 1, 8, 8), 0.5)

    result = build_method_input("M2", sar, rgb, valid)

    assert result.shape == (2, 6, 8, 8)
    torch.testing.assert_close(result[:, :2], sar)
    torch.testing.assert_close(result[:, 2:5], rgb)
    torch.testing.assert_close(result[:, 5:], valid)


def test_masked_l1_uses_same_valid_pixels_for_all_methods():
    prediction = torch.tensor([[[[0.0, 1.0], [0.0, 1.0]]]])
    target = torch.zeros_like(prediction)
    valid = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])

    assert masked_l1(prediction, target, valid).item() == pytest.approx(0.0)


def test_metrics_report_exact_reconstruction_and_lr_projection():
    target = np.random.default_rng(1).uniform(0.1, 0.9, size=(2, 32, 32)).astype(np.float32)
    lr = target.reshape(2, 16, 2, 16, 2).mean(axis=(2, 4), dtype=np.float32)
    valid = np.ones((1, 32, 32), dtype=np.float32)

    metrics = metrics_for_prediction(target, target, lr, valid)

    assert metrics["psnr_db"] >= 100.0
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["mae"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["lr_projection_mae"] == pytest.approx(0.0, abs=1e-7)
    assert metrics["bright_mean_ratio"] == pytest.approx(1.0)
    assert metrics["bright_mean_absolute_error"] == pytest.approx(0.0, abs=1e-7)


def test_training_crop_uses_one_shared_transform_for_sar_target_and_optical():
    lr = np.arange(64 * 64, dtype=np.float32).reshape(1, 64, 64) / 4096.0
    target = np.repeat(np.repeat(lr, 2, axis=1), 2, axis=2)
    optical = np.concatenate((lr + 0.1, lr + 0.2, lr + 0.3), axis=0)
    record = {
        "lr": np.concatenate((lr, lr), axis=0),
        "target": np.concatenate((target, target), axis=0),
        "valid_hr": np.ones((1, 128, 128), dtype=np.float32),
        "optical_rgb_lr": optical,
        "optical_valid_lr": np.ones((1, 64, 64), dtype=np.float32),
    }

    cropped = crop_training_record(record, np.random.default_rng(23), crop_size=32)

    np.testing.assert_allclose(cropped["optical_rgb_lr"][0] - cropped["lr"][0], 0.1, atol=1e-6)
    np.testing.assert_allclose(cropped["optical_rgb_lr"][1] - cropped["lr"][0], 0.2, atol=1e-6)
    np.testing.assert_allclose(cropped["target"][:, ::2, ::2], cropped["lr"])
