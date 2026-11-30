import numpy as np

from experiments.phase_f_allclear_inputs import (
    average_pool_2x,
    normalize_allclear_s1,
    normalize_allclear_s2_rgb,
    optical_valid_mask,
)


def test_s1_uses_official_fixed_vv_vh_scaling():
    raw = np.array(
        [
            [[-30.0, -25.0], [0.0, 5.0]],
            [[-50.0, -32.5], [0.0, 5.0]],
        ],
        dtype=np.float64,
    )

    result = normalize_allclear_s1(raw)

    expected = np.array(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0]],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(result, expected)


def test_s2_rgb_selects_b4_b3_b2_and_scales_without_per_image_stretch():
    raw = np.zeros((13, 2, 2), dtype=np.float64)
    raw[1] = 2000.0  # B2, blue
    raw[2] = 3000.0  # B3, green
    raw[3] = 4000.0  # B4, red
    raw[0] = 9000.0  # B1 must not be selected

    result = normalize_allclear_s2_rgb(raw)

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[:, 0, 0], np.array([0.4, 0.3, 0.2], dtype=np.float32))


def test_optical_valid_mask_uses_official_cloud_and_shadow_channels():
    masks = np.zeros((5, 2, 2), dtype=np.float32)
    masks[1, 0, 1] = 1.0
    masks[4, 1, 0] = 1.0

    result = optical_valid_mask(masks)

    np.testing.assert_array_equal(result, np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))


def test_optical_valid_mask_recovers_binary_labels_from_fractional_resampled_values():
    masks = np.zeros((5, 1, 4), dtype=np.float32)
    masks[1, 0] = [0.49, 0.5, 0.5001, 0.0]
    masks[4, 0, 3] = 0.5001

    result = optical_valid_mask(masks)

    np.testing.assert_array_equal(result, np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float32))


def test_lr_uses_fixed_nonoverlapping_two_by_two_area_average():
    hr = np.arange(16, dtype=np.float32).reshape(1, 4, 4)

    result = average_pool_2x(hr)

    np.testing.assert_array_equal(
        result,
        np.array([[[2.5, 4.5], [10.5, 12.5]]], dtype=np.float32),
    )
