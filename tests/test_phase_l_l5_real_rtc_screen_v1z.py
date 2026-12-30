import numpy as np
import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.phase_l_l5_real_rtc_screen_v1z import (
    _atomic_torch_save,
    _training_batch,
    block_mean_2x,
    build_anchor_targets,
    evaluate_noisy_target,
    lee_filter_2d,
    nearest_reference_index,
    training_update,
)


def test_block_mean_2x_uses_linear_nonoverlapping_2x2_means():
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    result = block_mean_2x(image)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [[2.5, 4.5], [10.5, 12.5]])

    with pytest.raises(ValueError, match="偶数"):
        block_mean_2x(np.ones((3, 4), dtype=np.float32))


def test_reference_selection_breaks_equal_time_distance_toward_earlier_date():
    dates = ["2026-01-01", "2026-01-13", "2026-01-25", "2026-02-06"]
    assert nearest_reference_index(dates, 1) == 0
    assert nearest_reference_index(dates, 2) == 1


def test_anchor_targets_exclude_anchor_and_build_linear_m1_m3_targets():
    dates = ["2026-01-01", "2026-01-13", "2026-01-25", "2026-02-06"]
    stack = np.stack([
        np.full((256, 256), value, dtype=np.float32)
        for value in (1.0, 3.0, 5.0, 9.0)
    ])
    result = build_anchor_targets(stack, dates, 1, scale=10.0)
    assert result["input_lr"].shape == (128, 128)
    np.testing.assert_allclose(result["input_lr"], 0.3)
    np.testing.assert_allclose(result["target_m1_hr"], 0.1)
    np.testing.assert_allclose(result["target_m1_lr"], 0.1)
    np.testing.assert_allclose(result["target_m3_hr"], 0.5)
    assert np.isfinite(result["target_rrns_hr"]).all()


def test_batch_sampler_balances_all_32_group_date_anchors_twice():
    anchors = []
    for index in range(32):
        value = np.float32(index + 1)
        anchors.append({
            "input_lr": np.full((128, 128), value, dtype=np.float32),
            "target_m1_hr": np.full((256, 256), value, dtype=np.float32),
            "target_m1_lr": np.full((128, 128), value, dtype=np.float32),
            "target_m3_hr": np.full((256, 256), value, dtype=np.float32),
            "target_rrns_hr": np.full((256, 256), value, dtype=np.float32),
        })
    x, y = _training_batch(
        anchors,
        target_kind="m1",
        stage="edsr",
        rng=np.random.default_rng(12),
    )
    assert x.shape == (64, 1, 64, 64)
    assert y.shape == (64, 1, 128, 128)
    _, counts = np.unique(x[:, 0, 0, 0], return_counts=True)
    np.testing.assert_array_equal(counts, np.full(32, 2))


def test_lee_filter_preserves_constant_rtc_window_and_returns_finite_impulse_result():
    constant = np.full((16, 16), 3.0, dtype=np.float32)
    np.testing.assert_allclose(lee_filter_2d(constant), constant, atol=1e-6)
    impulse = np.zeros((16, 16), dtype=np.float32)
    impulse[8, 8] = 10.0
    filtered = lee_filter_2d(impulse)
    assert filtered.shape == impulse.shape
    assert np.isfinite(filtered).all()
    assert (filtered >= 0).all()


def test_noisy_target_metrics_separate_bright_bias_and_pixel_mae():
    target = np.array([[0, 1], [2, 3]], dtype=np.float32)
    prediction = target + 1
    metrics = evaluate_noisy_target(
        prediction,
        target,
        bright_thresholds_scaled={"bright_p99": 2.0},
    )
    assert metrics["rmse_scaled"] == 1.0
    assert metrics["mae_scaled"] == 1.0
    assert metrics["signed_mean_bias_scaled"] == 1.0
    assert metrics["bright_p99_support_count"] == 2
    assert metrics["bright_p99_absolute_mean_bias_scaled"] == 1.0
    assert metrics["bright_p99_pixel_mae_scaled"] == 1.0
    assert metrics["negative_prediction_fraction"] == 0.0


def test_cpu_training_update_runs_and_rejects_nonfinite_gradients():
    model = torch.nn.Conv2d(1, 1, kernel_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    metrics = training_update(
        model,
        torch.ones((2, 1, 8, 8)),
        torch.zeros((2, 1, 8, 8)),
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=torch.device("cpu"),
        amp_enabled=False,
    )
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["gradient_norm"])
    assert scheduler.last_epoch == 1

    class NonFiniteModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(self, value):
            return value * self.weight * torch.tensor(float("nan"))

    bad_model = NonFiniteModel()
    bad_optimizer = torch.optim.Adam(bad_model.parameters(), lr=1e-3)
    bad_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(bad_optimizer, T_max=2)
    with pytest.raises(FloatingPointError, match="loss"):
        training_update(
            bad_model,
            torch.ones((1, 1, 2, 2)),
            torch.zeros((1, 1, 2, 2)),
            optimizer=bad_optimizer,
            scheduler=bad_scheduler,
            scaler=scaler,
            device=torch.device("cpu"),
            amp_enabled=False,
        )


def test_resume_checkpoint_writer_never_overwrites(tmp_path):
    path = tmp_path / "step_000500.pt"
    _atomic_torch_save(path, {"completed_updates": 500})
    assert torch.load(path, map_location="cpu", weights_only=False)["completed_updates"] == 500
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        _atomic_torch_save(path, {"completed_updates": 1000})
    assert torch.load(path, map_location="cpu", weights_only=False)["completed_updates"] == 500
