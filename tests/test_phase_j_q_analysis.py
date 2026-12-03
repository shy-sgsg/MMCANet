from __future__ import annotations

import numpy as np
from scipy import ndimage

from phase_j_q_analysis import estimate_translation, temporal_equivalence


def test_phase_correlation_recovers_integer_translation():
    rng = np.random.default_rng(7)
    reference = rng.random((128, 128), dtype=np.float32)
    moving = ndimage.shift(reference, shift=(3, -2), order=1, mode="wrap")

    row_shift, col_shift = estimate_translation(reference, moving)

    assert abs(abs(row_shift) - 3.0) < 0.4
    assert abs(abs(col_shift) - 2.0) < 0.4


def test_spatial_block_equivalence_detects_stable_and_changed_series():
    rng = np.random.default_rng(21)
    values = 0.12 + rng.normal(0.0, 0.0002, size=(8, 64, 64))
    valid = np.ones_like(values, dtype=bool)
    stable = temporal_equivalence(values, valid, seed=3, bootstrap_replicates=200)

    changed_values = values.copy()
    changed_values[4:] *= 1.25
    changed = temporal_equivalence(changed_values, valid, seed=3, bootstrap_replicates=200)

    assert stable["status"] == "PASS"
    assert changed["status"] == "FAIL"
    assert stable["complete_blocks"] == 64
