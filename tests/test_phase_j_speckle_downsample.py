from __future__ import annotations

import numpy as np

from phase_j_speckle_downsample import _enl, area_average_2x


def test_area_average_2x_uses_fixed_nonoverlapping_cells() -> None:
    image = np.arange(2 * 4 * 4, dtype=np.float64).reshape(2, 4, 4)
    result = area_average_2x(image)
    assert result.shape == (2, 2, 2)
    assert result[0, 0, 0] == np.mean(image[0, 0:2, 0:2])


def test_enl_is_undefined_when_variance_is_zero() -> None:
    values = np.ones((8, 8), dtype=np.float64)
    assert np.isnan(_enl(values, np.ones_like(values, dtype=bool)))
