"""Phase K 按独立 scene group 配对的重采样统计与阶段 gate。"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def paired_group_bootstrap(
    paired_differences: Any,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
    null_value: float = 0.0,
) -> dict[str, float]:
    """输入 `[paired_seed, independent_group]` 成对差值，执行两层百分位 bootstrap。"""
    values = np.asarray(paired_differences, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("paired_differences 必须是非空 [seed,group] 矩阵")
    if not np.isfinite(values).all():
        raise ValueError("paired_differences 必须为 finite")
    if isinstance(n_boot, bool) or n_boot < 100:
        raise ValueError("n_boot 至少为 100")
    if not math.isfinite(alpha) or not 0.0 < alpha < 0.5:
        raise ValueError("alpha 必须位于 (0,0.5)")
    if not math.isfinite(null_value):
        raise ValueError("null_value 必须为 finite")
    seed_count, group_count = values.shape
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_boot), dtype=np.float64)
    for index in range(int(n_boot)):
        seed_indices = rng.integers(0, seed_count, size=seed_count)
        group_indices = rng.integers(0, group_count, size=group_count)
        draws[index] = values[np.ix_(seed_indices, group_indices)].mean(dtype=np.float64)
    point = float(values.mean(dtype=np.float64))
    lower = float(np.quantile(draws, alpha))
    upper = float(np.quantile(draws, 1.0 - alpha))
    # 将 bootstrap 分布平移到零假设下，再比较观测统计量；
    # 直接统计未中心化 draws <= null 会在偏斜分布下给错单侧尾概率。
    null_centered_draws = draws - point + float(null_value)
    p_value = float((1 + np.count_nonzero(null_centered_draws >= point)) / (len(draws) + 1))
    return {
        "point_estimate": point,
        "lower": lower,
        "upper": upper,
        "alpha": float(alpha),
        "null_value": float(null_value),
        "p_one_sided_improvement": p_value,
        "seed_count": float(seed_count),
        "group_count": float(group_count),
        "bootstrap_replicates": float(n_boot),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = [float(value) for value in p_values]
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("p_values 必须是 [0,1] 中的 finite 值")
    count = len(values)
    if count == 0:
        return []
    order = sorted(range(count), key=lambda index: values[index])
    adjusted_sorted: list[float] = []
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * values[index])
        running = max(running, candidate)
        adjusted_sorted.append(running)
    adjusted = [0.0] * count
    for index, value in zip(order, adjusted_sorted):
        adjusted[index] = value
    return adjusted


def route_b_noninferiority(
    paired_psnr_differences: Any,
    *,
    margin_db: float = -0.15,
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    result = paired_group_bootstrap(
        paired_psnr_differences,
        n_boot=n_boot,
        seed=seed,
        null_value=margin_db,
    )
    result["noninferiority_margin_db"] = float(margin_db)
    result["passes_noninferiority"] = bool(result["lower"] > margin_db)
    return result


def evaluate_guardrail_suite(
    comparisons: dict[str, dict[str, Any]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    familywise_alpha: float = 0.05,
    minimum_valid_groups: int = 100,
    minimum_valid_fraction: float = 0.2,
) -> dict[str, Any]:
    """对预登记的配对差值执行 Bonferroni 单侧界限和成组覆盖检查。

    每个差值矩阵形状为 `[seed, group]`。只保留所有 seed 都有有效配对值的
    group；任何 guardrail 未达到预设覆盖率都会 fail closed。
    """
    if not comparisons:
        raise ValueError("guardrail suite 不能为空")
    if not math.isfinite(familywise_alpha) or not 0.0 < familywise_alpha < 0.5:
        raise ValueError("familywise_alpha 必须位于 (0,0.5)")
    if isinstance(minimum_valid_groups, bool) or minimum_valid_groups < 1:
        raise ValueError("minimum_valid_groups 必须为正整数")
    if not math.isfinite(minimum_valid_fraction) or not 0.0 < minimum_valid_fraction <= 1.0:
        raise ValueError("minimum_valid_fraction 必须位于 (0,1]")
    per_test_alpha = familywise_alpha / len(comparisons)
    results: dict[str, Any] = {}
    for offset, (name, specification) in enumerate(comparisons.items()):
        differences = np.asarray(specification["differences"], dtype=np.float64)
        if differences.ndim != 2 or min(differences.shape) < 1:
            raise ValueError(f"{name}: differences 必须为非空 [seed,group] 矩阵")
        if specification.get("direction") not in {"upper", "lower"}:
            raise ValueError(f"{name}: direction 必须是 upper 或 lower")
        margin = float(specification["margin"])
        if not math.isfinite(margin):
            raise ValueError(f"{name}: margin 必须为 finite")
        valid_groups = np.isfinite(differences).all(axis=0)
        valid_count = int(valid_groups.sum())
        total_count = int(differences.shape[1])
        coverage = valid_count / total_count
        result: dict[str, Any] = {
            "direction": specification["direction"],
            "margin": margin,
            "familywise_alpha": float(familywise_alpha),
            "alpha": float(per_test_alpha),
            "valid_group_count": valid_count,
            "total_group_count": total_count,
            "valid_group_fraction": float(coverage),
            "minimum_valid_groups": int(minimum_valid_groups),
            "minimum_valid_fraction": float(minimum_valid_fraction),
            "passes_guardrail": False,
        }
        enough_coverage = valid_count >= minimum_valid_groups and coverage >= minimum_valid_fraction
        if not enough_coverage:
            result["failure_reason"] = "insufficient paired group coverage"
            results[name] = result
            continue
        estimate = paired_group_bootstrap(
            differences[:, valid_groups],
            n_boot=n_boot,
            seed=seed + offset,
            alpha=per_test_alpha,
            null_value=margin,
        )
        result.update(estimate)
        result["passes_guardrail"] = bool(
            estimate["upper"] < margin
            if specification["direction"] == "upper"
            else estimate["lower"] > margin
        )
        results[name] = result
    return {
        "familywise_alpha": float(familywise_alpha),
        "per_guardrail_alpha": float(per_test_alpha),
        "guardrail_count": len(comparisons),
        "passes_all": all(result["passes_guardrail"] for result in results.values()),
        "per_guardrail": results,
    }


def route_a_primary_tests(
    *,
    psnr_differences: dict[str, Any],
    edge_error_reductions: dict[str, Any],
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
    psnr_effect_threshold_db: float = 0.05,
    edge_effect_threshold: float = 0.05,
) -> dict[str, Any]:
    cohorts = ("screen_a", "screen_b")
    if set(psnr_differences) != set(cohorts) or set(edge_error_reductions) != set(cohorts):
        raise ValueError("Route A 主检验必须同时包含 Screen-A 与 Screen-B")
    raw: list[tuple[str, str, dict[str, float]]] = []
    for offset, cohort in enumerate(cohorts):
        psnr = paired_group_bootstrap(
            psnr_differences[cohort], n_boot=n_boot, seed=seed + offset,
        )
        edge = paired_group_bootstrap(
            edge_error_reductions[cohort], n_boot=n_boot, seed=seed + 11 + offset,
        )
        raw.extend(((cohort, "psnr", psnr), (cohort, "edge", edge)))
    adjusted = holm_adjust([item[2]["p_one_sided_improvement"] for item in raw])
    results: dict[str, Any] = {}
    for (cohort, metric, value), p_adjusted in zip(raw, adjusted):
        value["p_holm_adjusted"] = p_adjusted
        if metric == "psnr":
            value["effect_threshold"] = float(psnr_effect_threshold_db)
            value["passes_effect_path"] = bool(
                value["point_estimate"] >= psnr_effect_threshold_db
                and value["lower"] > 0.0
                and p_adjusted < alpha
            )
        else:
            value["effect_threshold"] = float(edge_effect_threshold)
            value["passes_effect_path"] = bool(
                value["point_estimate"] >= edge_effect_threshold
                and value["lower"] > 0.0
                and p_adjusted < alpha
            )
        results[f"{cohort}_{metric}"] = value
    psnr_path = all(results[f"{cohort}_psnr"]["passes_effect_path"] for cohort in cohorts)
    edge_path = all(results[f"{cohort}_edge"]["passes_effect_path"] for cohort in cohorts)
    return {
        "tests": results,
        "familywise_alpha": float(alpha),
        "holm_test_count": len(raw),
        "psnr_path_passes_both_generators": psnr_path,
        "edge_path_passes_both_generators": edge_path,
        "primary_improvement_gate_passes": psnr_path or edge_path,
    }
