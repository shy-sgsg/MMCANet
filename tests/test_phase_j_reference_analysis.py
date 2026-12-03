from __future__ import annotations

import numpy as np

from phase_j_reference_analysis import (
    bootstrap_enl_gain,
    bootstrap_relative_difference,
    edge_difference,
    enl,
    reference_coverage_gates,
    stable_mask_from_q,
)


def test_enl_matches_known_sample_moments() -> None:
    values = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    expected = values.mean() ** 2 / values.var(ddof=1)
    assert np.isclose(enl(values), expected)


def test_stable_mask_uses_only_passed_tiles() -> None:
    result = {
        "stable_tiles": [
            {"row_off": 0, "col_off": 0, "size": 2, "status": "PASS"},
            {"row_off": 0, "col_off": 2, "size": 2, "status": "FAIL"},
        ]
    }
    actual = stable_mask_from_q(result, (2, 4))
    assert actual.tolist() == [[True, True, False, False], [True, True, False, False]]


def test_enl_gain_bootstrap_is_deterministic_and_positive() -> None:
    rng = np.random.default_rng(41)
    members = rng.gamma(shape=3.0, scale=1.0 / 3.0, size=(8, 32, 32))
    result1 = bootstrap_enl_gain(members, np.ones((32, 32), dtype=bool), seed=7, replicates=200)
    result2 = bootstrap_enl_gain(members, np.ones((32, 32), dtype=bool), seed=7, replicates=200)
    assert result1 == result2
    assert result1["enl_gain"] > 1.0
    assert result1["enl_gain_ci95"] is not None


def test_enl_gain_bootstrap_uses_partial_common_valid_blocks() -> None:
    rng = np.random.default_rng(82)
    members = rng.gamma(shape=3.0, scale=1.0 / 3.0, size=(8, 32, 32))
    valid = np.ones((32, 32), dtype=bool)
    valid[:4, :8] = False

    result = bootstrap_enl_gain(members, valid, seed=12, replicates=100)

    assert result["valid_pixel_fraction"] == 0.96875
    assert np.isfinite(result["enl_gain"])
    assert result["enl_gain_ci95"] is not None


def test_relative_difference_bootstrap_is_zero_for_identical_references() -> None:
    values = np.arange(32 * 32, dtype=np.float64).reshape(32, 32) + 1.0
    result = bootstrap_relative_difference(values, values.copy(), np.ones_like(values, dtype=bool), seed=9, replicates=200)
    assert result["relative_difference"] == 0.0
    assert result["ci95"] == [0.0, 0.0]


def test_q_selected_step_edge_matches_identical_references() -> None:
    q = np.full((64, 64), 0.1, dtype=np.float32)
    q[:, 32:] = 0.8
    stable = np.ones_like(q, dtype=bool)
    result = edge_difference(q, q.copy(), q.copy(), stable)
    assert result["status"] == "MEASURED"
    assert result["edge_count"] >= 1
    assert result["position_difference_p95_pixels"] == 0.0
    assert result["width_difference_p95_pixels"] == 0.0


def test_reference_coverage_gates_reject_member_below_frozen_roi_threshold() -> None:
    a = np.ones((2, 10, 10), dtype=np.float32)
    b = np.ones((2, 10, 10), dtype=np.float32)
    a_mask = np.ones_like(a, dtype=np.uint8)
    b_mask = np.ones_like(b, dtype=np.uint8)
    a_mask[0, :1, :] = 0
    stable = np.ones((10, 10), dtype=bool)
    rois = [{"row_off": 0, "col_off": 0, "size": 10, "intensity_level": "mid"}]

    gates = reference_coverage_gates(
        a, b, a_mask, b_mask, stable, rois,
        per_member_min=0.95, common_min=0.90,
    )

    assert gates["per_member_valid_roi_fraction"]["pass"] is False
    assert gates["per_member_valid_roi_fraction"]["minimum_observed"] == 0.9
    assert gates["common_valid_fraction"]["pass"] is True


def test_reference_coverage_gates_reject_low_intersection_even_when_members_pass() -> None:
    a = np.ones((2, 10, 10), dtype=np.float32)
    b = np.ones((2, 10, 10), dtype=np.float32)
    a_mask = np.ones_like(a, dtype=np.uint8)
    b_mask = np.ones_like(b, dtype=np.uint8)
    for index, (stack, member) in enumerate(((a_mask, 0), (a_mask, 1), (b_mask, 0), (b_mask, 1))):
        stack[member].reshape(-1)[index * 5:(index + 1) * 5] = 0
    stable = np.ones((10, 10), dtype=bool)
    rois = [{"row_off": 0, "col_off": 0, "size": 10, "intensity_level": "mid"}]

    gates = reference_coverage_gates(
        a, b, a_mask, b_mask, stable, rois,
        per_member_min=0.95, common_min=0.90,
    )

    assert gates["per_member_valid_roi_fraction"]["pass"] is True
    assert gates["common_valid_fraction"]["observed"] < 0.90
    assert gates["common_valid_fraction"]["pass"] is False
