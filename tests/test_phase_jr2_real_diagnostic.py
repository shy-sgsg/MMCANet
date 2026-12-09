from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/phase_jr2_real_diagnostic.py"


def _module():
    spec = importlib.util.spec_from_file_location("phase_jr2_real_diagnostic_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture():
    base = np.linspace(0.1, 0.9, 64, dtype=np.float32).reshape(8, 8)
    q = np.stack([base * (1.0 + (index - 2.5) * 0.002) for index in range(6)])
    q_masks = np.ones_like(q, dtype=np.uint8)
    roles = np.array(["A"] * 8 + ["B"] * 8 + ["I"] * 2)
    ab = np.stack([base * (1.0 + i * 0.001) for i in range(16)] + [base * 1000.0, base * 1000.0])
    ab_masks = np.ones_like(ab, dtype=np.uint8)
    stable = np.ones((8, 8), dtype=bool)
    rois = [
        {"name": "low", "row_off": 0, "col_off": 0, "size": 4},
        {"name": "mid", "row_off": 2, "col_off": 2, "size": 4},
        {"name": "high", "row_off": 4, "col_off": 4, "size": 4},
    ]
    return q, q_masks, ab, ab_masks, roles, stable, rois


def test_analysis_uses_only_q_and_disjoint_a_b_roles_and_reports_fixed_periods():
    module = _module()
    q, q_masks, ab, ab_masks, roles, stable, rois = _fixture()

    result = module.analyze_group(
        q,
        q_masks,
        ab,
        ab_masks,
        roles,
        stable,
        q_dates=[f"q{index}" for index in range(6)],
        ab_dates=[f"d{i}" for i in range(18)],
        roi_specs=rois,
    )

    assert result["support_pixel_count"] == 64
    assert len(result["member_rows"]) == 3 * (6 + 16)
    assert len(result["reference_period_rows"]) == 3 * 4
    rows = [row for row in result["reference_period_rows"] if row["roi"] == "low"]
    assert {row["period_count"] for row in rows} == {1, 2, 4, 8}
    four = next(row for row in rows if row["period_count"] == 4)
    assert four["selected_a_indices_zero_based"] == [0, 2, 5, 7]
    assert four["selected_b_indices_zero_based"] == [0, 2, 5, 7]
    assert all(row["role"] != "I" for row in result["member_rows"])
    assert result["clean_reference_claim"] is False
    assert result["test_set_accessed"] is False
    assert result["i_role_values_used_in_support_or_metrics"] is False


def test_analysis_requires_complete_common_valid_support():
    module = _module()
    q, q_masks, ab, ab_masks, roles, stable, rois = _fixture()
    q_masks[:, :, :4] = 0

    with pytest.raises(ValueError, match="common valid support"):
        module.analyze_group(
            q,
            q_masks,
            ab,
            ab_masks,
            roles,
            stable,
            q_dates=[f"q{index}" for index in range(6)],
            ab_dates=[f"d{i}" for i in range(18)],
            roi_specs=rois,
        )


def test_i_role_masks_do_not_change_common_support_or_reference_metrics():
    module = _module()
    q, q_masks, ab, ab_masks, roles, stable, rois = _fixture()
    baseline = module.analyze_group(
        q,
        q_masks,
        ab,
        ab_masks,
        roles,
        stable,
        q_dates=[f"q{index}" for index in range(6)],
        ab_dates=[f"d{i}" for i in range(18)],
        roi_specs=rois,
    )
    ab_masks[16:] = 7

    result = module.analyze_group(
        q,
        q_masks,
        ab,
        ab_masks,
        roles,
        stable,
        q_dates=[f"q{index}" for index in range(6)],
        ab_dates=[f"d{i}" for i in range(18)],
        roi_specs=rois,
    )

    assert result["support_pixel_count"] == baseline["support_pixel_count"] == 64
    assert result["reference_period_rows"] == baseline["reference_period_rows"]


def test_period_selection_is_deterministic_and_spans_each_role():
    module = _module()

    assert module.evenly_spaced_indices(8, 1) == [0]
    assert module.evenly_spaced_indices(8, 2) == [0, 7]
    assert module.evenly_spaced_indices(8, 4) == [0, 2, 5, 7]
    assert module.evenly_spaced_indices(8, 8) == list(range(8))
