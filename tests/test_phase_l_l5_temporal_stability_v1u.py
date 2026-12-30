import numpy as np

from phase_l.scripts.phase_l_l5_temporal_stability_v1u import _pearson, local_cv_values


def test_local_cv_constant_signal_is_zero():
    values = np.full((20, 20), 0.25, dtype=np.float32)
    cv = local_cv_values(values, np.ones_like(values, dtype=bool), size=9)
    assert cv.shape == (12 * 12,)
    assert np.allclose(cv, 0.0, atol=1e-12)


def test_local_cv_excludes_windows_touching_nodata():
    values = np.full((20, 20), 0.25, dtype=np.float32)
    valid = np.ones_like(values, dtype=bool)
    valid[10, 10] = False
    cv = local_cv_values(values, valid, size=9)
    assert cv.size == 12 * 12 - 9 * 9


def test_pairwise_pearson_uses_common_mask():
    a = np.arange(40 * 40, dtype=np.float32).reshape(40, 40)
    b = 3.0 * a + 2.0
    mask = np.ones_like(a, dtype=bool)
    mask[0, :20] = False
    corr, count, reason = _pearson(a, b, mask)
    assert count == 40 * 40 - 20
    assert reason is None
    assert corr is not None and corr > 0.999999


def test_pairwise_pearson_fails_closed_for_small_or_constant_arrays():
    a = np.arange(900, dtype=np.float32).reshape(30, 30)
    corr, count, reason = _pearson(a, a, np.ones_like(a, dtype=bool))
    assert corr is None and count == 900
    assert reason == "fewer_than_1000_pairwise_valid_pixels"

    constant = np.ones((40, 40), dtype=np.float32)
    corr, count, reason = _pearson(constant, constant, np.ones_like(constant, dtype=bool))
    assert corr is None and count == 1600
    assert reason == "constant_spatial_array"
