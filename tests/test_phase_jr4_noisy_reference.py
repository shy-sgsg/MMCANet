from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts/phase_jr4_noisy_reference.py"


def _module():
    assert MODULE_PATH.is_file(), "JR4 noisy-reference evaluator is missing"
    spec = importlib.util.spec_from_file_location("jr4_noisy_reference_under_test", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_area_average_is_fixed_nonoverlapping_two_by_two_mean():
    module = _module()
    source = np.arange(16, dtype=np.float32).reshape(4, 4)

    result = module.area_average_2x(source)

    np.testing.assert_allclose(result, [[2.5, 4.5], [10.5, 12.5]])


def test_lee7_preserves_constant_intensity_and_reports_noise_cv():
    module = _module()
    source = np.full((32, 32), 2.5, dtype=np.float32)
    roi_slices = [(slice(8, 24), slice(8, 24))]

    result, noise_cv_squared = module.lee7_filter(source, roi_slices)

    np.testing.assert_allclose(result, source, atol=1e-7)
    assert noise_cv_squared == 0.0


def test_bicubic_uses_requested_shape_without_clipping():
    module = _module()
    low_resolution = np.full((2, 2), 2.5, dtype=np.float32)

    result = module.bicubic_upsample(low_resolution, (4, 4))

    assert result.shape == (4, 4)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, 2.5, atol=1e-6)


def test_pooled_range_uses_only_frozen_valid_support():
    module = _module()
    q = np.arange(32 * 32, dtype=np.float32).reshape(1, 32, 32)
    ref_a = q[0] + 1
    ref_b = q[0] + 2
    valid = np.zeros((32, 32), dtype=bool)
    valid[:16, :16] = True

    result = module.pooled_data_range(q, ref_a, ref_b, valid)

    values = np.concatenate((q[:, valid].ravel(), ref_a[valid].ravel(), ref_b[valid].ravel()))
    assert result["p01"] == np.quantile(values, 0.01)
    assert result["p99"] == np.quantile(values, 0.99)
    assert result["data_range"] == result["p99"] - result["p01"]


def test_masked_metrics_use_shared_range_and_return_finite_errors():
    module = _module()
    reference = np.linspace(0.1, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    prediction = reference + 0.02
    valid = np.ones_like(reference, dtype=bool)

    result = module.masked_pair_metrics(prediction, reference, valid, data_range=0.9)

    assert result["mse"] > 0
    assert result["psnr_db"] > 0
    assert result["relative_mean_bias"] > 0
    np.testing.assert_allclose(result["reference_residual_variance"], 0.0, atol=1e-14)
    assert 0.0 <= result["ssim"] <= 1.0


def test_paired_mse_delta_uses_the_same_reference_and_mask():
    module = _module()
    reference = np.zeros((8, 8), dtype=np.float64)
    first = np.full_like(reference, 2.0)
    second = np.full_like(reference, 1.0)
    valid = np.ones_like(reference, dtype=bool)

    result = module.paired_mse_delta(first, second, reference, valid)

    assert result["mse_difference"] == 3.0
    assert result["squared_error_sum_difference"] == 3.0 * valid.sum()
    assert result["pixel_count"] == valid.sum()


def test_archive_loader_reads_only_explicit_group_members(tmp_path):
    module = _module()
    archive = tmp_path / "groups.npz"
    np.savez_compressed(
        archive,
        S23E015_vv=np.ones((2, 4, 4), dtype=np.float32),
        S23E015_mask=np.ones((2, 4, 4), dtype=np.uint8),
        S31E020_vv=np.full((2, 4, 4), 99, dtype=np.float32),
    )

    selected = module.load_group_members(archive, "S23E015", ("vv", "mask"))

    assert set(selected) == {"vv", "mask"}
    assert selected["vv"].max() == 1.0


def test_known_truth_simulation_reports_bias_under_reference_assumption_violations():
    module = _module()
    result = module.simulate_paired_reference_bias(seed=73, trials=2000, pixels=256)

    assert set(result["conditions"]) == {"independent_unbiased", "shared_bias", "prediction_error_correlated"}
    assert abs(result["conditions"]["independent_unbiased"]["mean_estimation_bias"]) < 0.02
    assert abs(result["conditions"]["shared_bias"]["mean_estimation_bias"]) > 0.02
    assert abs(result["conditions"]["prediction_error_correlated"]["mean_estimation_bias"]) > 0.02
    assert result["clean_paired_mse_delta"] == result["conditions"]["independent_unbiased"]["clean_paired_mse_delta"]


def test_run_manifest_command_uses_the_actual_output_root(tmp_path):
    module = _module()
    command = module._manifest_command(tmp_path / "jr4_v3")
    assert "jr4_v3" in command
    assert "jr4_noisy_reference_20261204_v1" not in command
