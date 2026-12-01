import json
from pathlib import Path

import pytest

from experiments.phase_g_sar_jdsr_20261201.gates import assess_candidate_screen


def test_screen_gate_requires_psnr_ci_m2_and_every_l4_guardrail():
    rows = []
    for group_id in range(4):
        baseline = {
            "psnr_db": 25.0,
            "ssim": 0.70,
            "edge_correlation": 0.50,
            "edge_strength_ratio": 1.0,
            "flat_region_mae": 0.04,
            "bright_point_mean_absolute_error": 0.10,
            "background_mae": 0.03,
        }
        m2 = {**baseline, "psnr_db": 25.02}
        m3 = {**baseline, "psnr_db": 25.06}
        for looks in (4, 1):
            for method, metrics in (("EDSR_joint", baseline), ("M2_single_path", m2), ("M3_multiscale", m3)):
                rows.append({"group_id": group_id, "looks": looks, "method": method, **metrics})
    protocol = {
        "screen": {
            "best_baseline_selected_without_screen": "EDSR_joint",
            "primary_gate": {"M3_minus_best_baseline_mean_psnr_db_min": 0.05},
        },
        "guardrails": {
            "ssim_delta_ci95_lower_min": -0.005,
            "edge_correlation_delta_ci95_lower_min": -0.02,
            "edge_strength_absolute_ratio_deviation_delta_ci95_upper_max": 0.05,
            "flat_region_mae_delta_ci95_upper_max": 0.005,
            "bright_point_mean_absolute_error_delta_ci95_upper_max": 0.01,
            "background_mae_delta_ci95_upper_max": 0.005,
        },
    }
    result = assess_candidate_screen(
        rows,
        protocol,
        expected_group_ids=(0, 1, 2, 3),
        seed=9,
        resamples=200,
    )
    assert result["main"]["promotion_pass"] is True
    assert result["main"]["candidate_vs_baseline"]["mean_difference"] == pytest.approx(0.06)
    assert result["main"]["candidate_vs_m2"]["ci95_lower"] > 0
    assert result["pressure"]["all_guardrails_pass"] is True
    assert result["robustness_supported_in_task_a_pressure_condition"] is True


def test_screen_gate_fails_when_candidate_misses_minimum_gain():
    rows = []
    for group_id in range(4):
        for looks in (4, 1):
            rows.extend(
                [
                    {"group_id": group_id, "looks": looks, "method": "EDSR_joint", "psnr_db": 25.0,
                     "ssim": 0.70, "edge_correlation": 0.50, "edge_strength_ratio": 1.0,
                     "flat_region_mae": 0.04, "bright_point_mean_absolute_error": 0.1, "background_mae": 0.03},
                    {"group_id": group_id, "looks": looks, "method": "M2_single_path", "psnr_db": 25.01,
                     "ssim": 0.70, "edge_correlation": 0.50, "edge_strength_ratio": 1.0,
                     "flat_region_mae": 0.04, "bright_point_mean_absolute_error": 0.1, "background_mae": 0.03},
                    {"group_id": group_id, "looks": looks, "method": "M3_multiscale", "psnr_db": 25.03,
                     "ssim": 0.70, "edge_correlation": 0.50, "edge_strength_ratio": 1.0,
                     "flat_region_mae": 0.04, "bright_point_mean_absolute_error": 0.1, "background_mae": 0.03},
                ]
            )
    protocol = {
        "screen": {
            "best_baseline_selected_without_screen": "EDSR_joint",
            "primary_gate": {"M3_minus_best_baseline_mean_psnr_db_min": 0.05},
        },
        "guardrails": {
            "ssim_delta_ci95_lower_min": -0.005,
            "edge_correlation_delta_ci95_lower_min": -0.02,
            "edge_strength_absolute_ratio_deviation_delta_ci95_upper_max": 0.05,
            "flat_region_mae_delta_ci95_upper_max": 0.005,
            "bright_point_mean_absolute_error_delta_ci95_upper_max": 0.01,
            "background_mae_delta_ci95_upper_max": 0.005,
        },
    }
    result = assess_candidate_screen(
        rows,
        protocol,
        expected_group_ids=(0, 1, 2, 3),
        seed=9,
        resamples=200,
    )
    assert result["main"]["candidate_vs_baseline"]["mean_difference"] == pytest.approx(0.03)
    assert result["main"]["promotion_pass"] is False


def test_frozen_candidate_protocol_contains_the_gate_interface():
    protocol_path = (
        Path(__file__).resolve().parents[1]
        / "protocols/mmcanet_phase_g/task_a_candidates_v1.json"
    )
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    assert protocol["screen"]["best_baseline_selected_without_screen"] == "EDSR_joint"
    assert protocol["screen"]["primary_gate"]["resamples"] == 10000
    assert protocol["guardrails"]["ssim_delta_ci95_lower_min"] == -0.005
    assert protocol["screen"]["test_set_accessed"] is False
