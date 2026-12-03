from __future__ import annotations

import importlib

import numpy as np
import pytest


try:
    diagnostics = importlib.import_module("scripts.phase_i6r_supplemental_diagnostics")
except ModuleNotFoundError:
    diagnostics = None


def test_detrended_temporal_residual_lag1_correlation_matches_known_sequence():
    assert diagnostics is not None, "supplemental Phase I6-R diagnostics helper is missing"
    residual = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float32)
    trend = 3.0 * np.arange(4, dtype=np.float32)
    sequence = trend + residual
    values = np.broadcast_to(sequence[:, None, None], (4, 3, 3)).copy()
    valid = np.ones_like(values, dtype=bool)
    reference_a = np.ones((3, 3), dtype=np.float32)
    reference_b = np.ones((3, 3), dtype=np.float32)
    stable = np.ones((3, 3), dtype=bool)

    result = diagnostics.compute_diagnostics(
        values,
        valid,
        ["2023-01-01", "2023-01-31", "2023-03-02", "2023-04-01"],
        [0, 3],
        reference_a,
        reference_b,
        stable,
    )

    assert result["temporal_residual_lag1_correlation"]["pooled"] == pytest.approx(-0.5, abs=1e-12)


def test_bright_structure_mask_is_fixed_from_both_input_dates_only():
    assert diagnostics is not None, "supplemental Phase I6-R diagnostics helper is missing"
    values = np.ones((4, 4, 4), dtype=np.float32)
    values[0, 0, 0] = 100.0
    values[3, 1, 1] = 100.0
    valid = np.ones_like(values, dtype=bool)
    reference_a = np.full((4, 4), 2.0, dtype=np.float32)
    reference_b = np.full((4, 4), 3.0, dtype=np.float32)
    stable = np.ones((4, 4), dtype=bool)
    stable[0, 0] = False

    result = diagnostics.compute_diagnostics(
        values,
        valid,
        ["2023-01-01", "2023-04-01", "2023-07-01", "2023-12-01"],
        [0, 3],
        reference_a,
        reference_b,
        stable,
    )

    assert result["bright_structure_summary"]["pixel_count"] == 2
    assert result["bright_structure_summary"]["input_sums"] == [101.0, 101.0]
    assert result["bright_structure_summary"]["reference_A_sum"] == 4.0
    assert result["bright_structure_summary"]["reference_B_sum"] == 6.0


def _frozen_series_fixture():
    roles = ["input", "reference_A", "reference_B", "reference_A", "reference_B",
             "reference_A", "reference_B", "reference_A", "reference_B", "reference_A",
             "reference_B", "input"]
    members = [
        {"date": f"2023-{index + 1:02d}-01T00:00:00Z", "role": role}
        for index, role in enumerate(roles)
    ]
    qualification = {
        "series_freeze_sha256": "frozen-series-sha",
        "role_indices_zero_based": {
            "input": [0, 11],
            "reference_A": [1, 3, 5, 7, 9],
            "reference_B": [2, 4, 6, 8, 10],
        },
    }
    return {"chronological_members": members}, qualification


def test_frozen_series_hash_must_match_qualification():
    assert diagnostics is not None, "supplemental Phase I6-R diagnostics helper is missing"
    series, qualification = _frozen_series_fixture()
    with pytest.raises(ValueError, match="series freeze hash"):
        diagnostics.validate_frozen_series(series, qualification, "wrong-hash")


def test_frozen_series_requires_12_dates_and_exact_2_5_5_roles():
    assert diagnostics is not None, "supplemental Phase I6-R diagnostics helper is missing"
    series, qualification = _frozen_series_fixture()
    bound = diagnostics.validate_frozen_series(series, qualification, "frozen-series-sha")
    assert bound["role_counts"] == {"input": 2, "reference_A": 5, "reference_B": 5}
    assert bound["dates"] == [member["date"] for member in series["chronological_members"]]

    malformed = {"chronological_members": series["chronological_members"][:-1]}
    with pytest.raises(ValueError, match="12 chronological members"):
        diagnostics.validate_frozen_series(malformed, qualification, "frozen-series-sha")
