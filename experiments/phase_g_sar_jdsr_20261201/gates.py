"""预登记 Task A 一次性候选 screen 决策规则。"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from experiments.phase_g_sar_jdsr_20261201.statistics import paired_group_bootstrap


_GUARDRAIL_RULES = (
    ("ssim", "ssim_delta_ci95_lower_min", "lower_min"),
    ("edge_correlation", "edge_correlation_delta_ci95_lower_min", "lower_min"),
    (
        "edge_strength_absolute_ratio_deviation",
        "edge_strength_absolute_ratio_deviation_delta_ci95_upper_max",
        "upper_max",
    ),
    ("flat_region_mae", "flat_region_mae_delta_ci95_upper_max", "upper_max"),
    (
        "bright_point_mean_absolute_error",
        "bright_point_mean_absolute_error_delta_ci95_upper_max",
        "upper_max",
    ),
    ("background_mae", "background_mae_delta_ci95_upper_max", "upper_max"),
)


def _guardrails(
    rows: list[Mapping[str, Any]],
    candidate: str,
    baseline: str,
    looks: int,
    expected_group_ids: tuple[int, ...],
    thresholds: Mapping[str, Any],
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for metric, threshold_key, comparison in _GUARDRAIL_RULES:
        statistics = paired_group_bootstrap(
            rows,
            method_a=candidate,
            method_b=baseline,
            metric=metric,
            looks=looks,
            expected_group_ids=expected_group_ids,
            seed=seed,
            resamples=resamples,
        )
        threshold = float(thresholds[threshold_key])
        if comparison == "lower_min":
            passed = statistics["ci95_lower"] >= threshold
            observed = statistics["ci95_lower"]
        else:
            passed = statistics["ci95_upper"] <= threshold
            observed = statistics["ci95_upper"]
        results[metric] = {
            "statistics": statistics,
            "threshold": threshold,
            "comparison": comparison,
            "passed": bool(passed),
        }
    return {"items": results, "all_pass": all(item["passed"] for item in results.values())}


def assess_candidate_screen(
    rows: list[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    *,
    expected_group_ids: Iterable[int],
    seed: int = 20261201,
    resamples: int = 10000,
    candidate_method: str = "M3_multiscale",
    control_method: str = "M2_single_path",
) -> dict[str, Any]:
    """Apply frozen L=4 promotion criteria and separately report L=1 guards."""
    expected = tuple(int(group_id) for group_id in expected_group_ids)
    screen_protocol = protocol["screen"]
    baseline_method = screen_protocol["best_baseline_selected_without_screen"]
    gate = screen_protocol["primary_gate"]
    thresholds = protocol["guardrails"]

    comparisons: dict[str, Any] = {}
    for looks in (4, 1):
        versus_baseline = paired_group_bootstrap(
            rows,
            method_a=candidate_method,
            method_b=baseline_method,
            metric="psnr_db",
            looks=looks,
            expected_group_ids=expected,
            seed=seed,
            resamples=resamples,
        )
        versus_m2 = paired_group_bootstrap(
            rows,
            method_a=candidate_method,
            method_b=control_method,
            metric="psnr_db",
            looks=looks,
            expected_group_ids=expected,
            seed=seed,
            resamples=resamples,
        )
        guards = _guardrails(rows, candidate_method, baseline_method, looks, expected, thresholds, seed, resamples)
        comparisons[looks] = {
            "candidate_vs_baseline": versus_baseline,
            "candidate_vs_m2": versus_m2,
            "guardrails_vs_baseline": guards,
        }

    min_gain = float(gate["M3_minus_best_baseline_mean_psnr_db_min"])
    baseline_ci_lower_min = float(gate.get("M3_minus_best_baseline_group_bootstrap_ci95_lower_min", 0.0))
    m2_ci_lower_min = float(gate.get("M3_minus_M2_group_bootstrap_ci95_lower_min", 0.0))
    main = comparisons[4]
    mean_gate = main["candidate_vs_baseline"]["mean_difference"] >= min_gain
    baseline_ci_gate = main["candidate_vs_baseline"]["ci95_lower"] > baseline_ci_lower_min
    m2_ci_gate = main["candidate_vs_m2"]["ci95_lower"] > m2_ci_lower_min
    guardrail_gate = main["guardrails_vs_baseline"]["all_pass"]
    main_result = {
        **main,
        "minimum_psnr_gain_db": min_gain,
        "mean_gain_pass": bool(mean_gate),
        "baseline_ci_pass": bool(baseline_ci_gate),
        "m2_ci_pass": bool(m2_ci_gate),
        "guardrails_pass": bool(guardrail_gate),
        "promotion_pass": bool(mean_gate and baseline_ci_gate and m2_ci_gate and guardrail_gate),
    }
    pressure = comparisons[1]
    pressure_result = {
        **pressure,
        "all_guardrails_pass": pressure["guardrails_vs_baseline"]["all_pass"],
        "interpretation": "L=1 is a pressure condition; passing L=4 cannot replace it.",
    }
    return {
        "candidate_method": candidate_method,
        "best_baseline_selected_without_screen": baseline_method,
        "capacity_matched_control": control_method,
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "main": main_result,
        "pressure": pressure_result,
        "robustness_supported_in_task_a_pressure_condition": bool(pressure_result["all_guardrails_pass"]),
    }
