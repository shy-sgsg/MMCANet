from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_l_l6_analysis_v1 import (
    _bootstrap_summary,
    _expected_formal_row_count,
    _paired_matrix,
    _select_baseline,
)


def test_formal_row_count_is_one_row_per_method_seed_and_cohort_group():
    assert _expected_formal_row_count(7, 3, 512, 4096) == 96_768
    with pytest.raises(ValueError, match="正整数"):
        _expected_formal_row_count(7, 3, 0, 4096)


def test_development_baseline_selection_uses_only_three_predeclared_methods():
    result = _select_baseline({
        "edsr_noisy_m1": [30.1, 30.2, 30.3],
        "dnsr_noisy_m1": [30.4, 30.2, 30.3],
        "edsr_noisy_m8_fixed": [30.3, 30.5, 30.4],
    })
    assert result["selected_method_id"] == "edsr_noisy_m8_fixed"
    assert set(result["mean_selection_psnr_db_by_method"]) == {
        "edsr_noisy_m1", "dnsr_noisy_m1", "edsr_noisy_m8_fixed"
    }
    assert result["evaluation_accessed"] is False


def test_development_baseline_selection_rejects_missing_or_nonfinite_seed():
    with pytest.raises(ValueError, match="三个finite seed"):
        _select_baseline({
            "edsr_noisy_m1": [30.1, float("nan"), 30.3],
            "dnsr_noisy_m1": [30.2, 30.3, 30.4],
            "edsr_noisy_m8_fixed": [30.3, 30.4, 30.5],
        })


def test_paired_matrix_keeps_seed_and_group_pairs_and_reports_candidate_minus_reference():
    rows = []
    for seed in (11, 12):
        for group_id in (101, 102, 103):
            rows.extend([
                {"cohort": "stress", "stratum_id": "x", "method_id": "ref", "seed": seed,
                 "group_id": group_id, "psnr_db": 20.0 + group_id / 100.0},
                {"cohort": "stress", "stratum_id": "x", "method_id": "candidate", "seed": seed,
                 "group_id": group_id, "psnr_db": 20.5 + group_id / 100.0},
            ])
    matrix, group_ids = _paired_matrix(
        rows, cohort="stress", method_id="candidate", reference_method_id="ref",
        field="psnr_db", seeds=(11, 12), stratum_id="x",
    )
    assert group_ids == [101, 102, 103]
    np.testing.assert_allclose(matrix, 0.5)


def test_bootstrap_summary_reports_reproducible_one_sided_bounds():
    matrix = np.array([[0.2, 0.4, 0.3, 0.5], [0.1, 0.3, 0.2, 0.4]], dtype=np.float64)
    first = _bootstrap_summary(matrix, seed=73, replicates=256)
    second = _bootstrap_summary(matrix, seed=73, replicates=256)
    assert first == second
    assert first["point_estimate"] == pytest.approx(0.3)
    assert first["group_only_one_sided_95_lower"] > 0
    assert first["hierarchical_one_sided_95_lower"] > 0
    assert first["bootstrap_replicates"] == 256
