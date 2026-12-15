from __future__ import annotations

import numpy as np

from scripts.phase_k_statistics import evaluate_guardrail_suite, holm_adjust, paired_group_bootstrap


def test_paired_bootstrap_is_deterministic_and_uses_paired_group_differences():
    differences = np.array(
        [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5], [0.15, 0.25, 0.35, 0.45]],
        dtype=np.float64,
    )
    first = paired_group_bootstrap(differences, n_boot=3000, seed=77)
    second = paired_group_bootstrap(differences, n_boot=3000, seed=77)

    assert first == second
    assert first["point_estimate"] == 0.3
    assert first["lower"] > 0.0
    assert first["upper"] > first["lower"]
    assert first["p_one_sided_improvement"] <= 0.05


def test_paired_bootstrap_detects_negative_difference_and_rejects_missing_pairs():
    differences = np.full((3, 16), -0.2, dtype=np.float64)
    result = paired_group_bootstrap(differences, n_boot=1000, seed=4)

    assert abs(result["point_estimate"] + 0.2) < 1e-12
    assert result["upper"] < 0.0
    assert result["p_one_sided_improvement"] > 0.95
    try:
        paired_group_bootstrap(np.array([[0.1, np.nan]]), n_boot=100, seed=4)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("non-finite paired differences must be rejected")


def test_holm_adjustment_is_monotone_and_caps_probabilities():
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.9])
    assert adjusted == [0.04, 0.09, 0.09, 0.9]
    assert holm_adjust([]) == []


def test_guardrail_suite_uses_familywise_bounds_and_rejects_insufficient_coverage():
    comparisons = {
        "relative_rmse_increase": {
            "differences": np.full((3, 8), 0.02),
            "margin": 0.05,
            "direction": "upper",
        },
        "ssim_delta": {
            "differences": np.full((3, 8), 0.002),
            "margin": -0.01,
            "direction": "lower",
        },
    }
    result = evaluate_guardrail_suite(
        comparisons,
        n_boot=1000,
        seed=12,
        minimum_valid_groups=4,
        minimum_valid_fraction=0.5,
    )

    assert result["passes_all"] is True
    assert result["familywise_alpha"] == 0.05
    assert result["per_guardrail"]["relative_rmse_increase"]["alpha"] == 0.025

    sparse = np.full((3, 8), np.nan)
    sparse[:, :3] = 0.01
    failed = evaluate_guardrail_suite(
        {
            "bright_error": {
                "differences": sparse,
                "margin": 0.05,
                "direction": "upper",
            }
        },
        n_boot=1000,
        seed=12,
        minimum_valid_groups=4,
        minimum_valid_fraction=0.5,
    )
    assert failed["passes_all"] is False
    assert failed["per_guardrail"]["bright_error"]["passes_guardrail"] is False
