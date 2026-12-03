from __future__ import annotations

import importlib

import numpy as np


try:
    qualification = importlib.import_module("scripts.phase_i6r_reference_qualification")
except ModuleNotFoundError:
    qualification = None


def test_statistical_references_are_arithmetic_means_in_linear_intensity():
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    values = np.arange(12, dtype=np.float32)[:, None, None] + 1
    valid = np.ones_like(values, dtype=bool)

    ref_a, ref_b, common = qualification.construct_references(
        values, valid, reference_a_indices=[1, 3, 5, 7, 9], reference_b_indices=[2, 4, 6, 8, 10]
    )

    assert ref_a.item() == 6.0
    assert ref_b.item() == 7.0
    assert common.item()


def test_statistical_references_require_common_valid_pixels():
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    values = np.ones((12, 2, 2), dtype=np.float32)
    valid = np.ones_like(values, dtype=bool)
    valid[4, 0, 0] = False
    valid[8, 1, 1] = False

    ref_a, ref_b, common = qualification.construct_references(
        values, valid, reference_a_indices=[1, 3, 5, 7, 9], reference_b_indices=[2, 4, 6, 8, 10]
    )

    assert not common[0, 0] and not common[1, 1]
    assert np.isnan(ref_a[0, 0]) and np.isnan(ref_b[0, 0])
    assert ref_a[0, 1] == ref_b[0, 1] == 1.0
