"""Phase H 种子/场景两向配对统计与完整性检查。"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from experiments.phase_g_sar_jdsr_20261201.statistics import (
    paired_group_bootstrap,
    paired_seed_group_bootstrap,
)


METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale")
SUMMARY_METRICS = (
    "psnr_db",
    "rmse",
    "mae",
    "ssim",
    "edge_correlation",
    "edge_strength_absolute_ratio_deviation",
    "flat_region_mae",
    "background_mae",
    "bright_point_signed_mean_bias",
    "bright_point_absolute_mean_bias",
    "bright_point_pixel_mae",
    "prediction_clipped_fraction",
)
PRIMARY_GUARDRAILS = (
    "ssim",
    "edge_correlation",
    "edge_strength_absolute_ratio_deviation",
    "flat_region_mae",
    "background_mae",
    "bright_point_absolute_mean_bias",
    "bright_point_pixel_mae",
)


def _value(row: Mapping[str, Any], metric: str) -> float:
    if metric == "edge_strength_absolute_ratio_deviation":
        raw = row.get("edge_strength_ratio")
        if raw is None:
            raise ValueError("edge_strength_absolute_ratio_deviation 缺少 edge_strength_ratio")
        value = abs(float(raw) - 1.0)
    else:
        raw = row.get(metric)
        if raw is None:
            raise ValueError(f"必需统计指标缺失：{metric}")
        value = float(raw)
    if not np.isfinite(value):
        raise ValueError(f"统计指标必须为有限值：{metric}")
    return value


def _comparison_matrix(
    rows: Sequence[Mapping[str, Any]],
    *,
    method_a: str,
    method_b: str,
    metric: str,
    looks: int,
    seeds: Sequence[int],
    group_ids: Sequence[int],
) -> np.ndarray:
    by_key: dict[tuple[str, int, int], float] = {}
    selected_groups = {int(group_id) for group_id in group_ids}
    selected_seeds = {int(seed) for seed in seeds}
    for row in rows:
        if int(row["looks"]) != looks:
            continue
        method = str(row["method"])
        if method not in (method_a, method_b):
            continue
        model_seed = int(row["seed"])
        group_id = int(row["group_id"])
        if model_seed not in selected_seeds or group_id not in selected_groups:
            continue
        key = (method, model_seed, group_id)
        if key in by_key:
            raise ValueError(f"重复 seed/group 指标行：{key}")
        by_key[key] = _value(row, metric)
    expected = {
        (method, seed, group_id)
        for method in (method_a, method_b)
        for seed in seeds
        for group_id in group_ids
    }
    if set(by_key) != expected:
        missing = len(expected - set(by_key))
        extra = len(set(by_key) - expected)
        raise ValueError(f"seed/group 指标集不完整：missing={missing} extra={extra}")
    return np.asarray(
        [
            [by_key[(method_a, seed, group_id)] - by_key[(method_b, seed, group_id)] for group_id in group_ids]
            for seed in seeds
        ],
        dtype=np.float64,
    )


def _cluster_intervals(
    differences: np.ndarray,
    *,
    seed: int,
    resamples: int,
) -> tuple[dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    group_means = differences.mean(axis=0)
    sampled_groups = rng.integers(0, len(group_means), size=(resamples, len(group_means)))
    group_bootstrap = group_means[sampled_groups].mean(axis=1)
    group_lower, group_upper = np.percentile(group_bootstrap, (2.5, 97.5))

    seed_means = differences.mean(axis=1)
    sampled_seeds = rng.integers(0, len(seed_means), size=(resamples, len(seed_means)))
    seed_bootstrap = seed_means[sampled_seeds].mean(axis=1)
    seed_lower, seed_upper = np.percentile(seed_bootstrap, (2.5, 97.5))
    return (
        {"ci95_lower": float(group_lower), "ci95_upper": float(group_upper)},
        {"ci95_lower": float(seed_lower), "ci95_upper": float(seed_upper)},
    )


def summarize_h1(
    rows: Sequence[Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    group_ids: Sequence[int],
    looks_levels: Sequence[int],
    scene_by_group: Mapping[int, str],
    bootstrap_seed: int,
    bootstrap_resamples: int,
) -> dict[str, Any]:
    """拒绝缺失/重复样本，并生成 H1 预登记的完整配对统计表。"""
    expected_methods = set(METHODS)
    if not seeds or len(set(seeds)) != len(seeds) or not group_ids or len(set(group_ids)) != len(group_ids):
        raise ValueError("seed 与 group 集合必须非空且唯一")
    expected_keys = {
        (method, int(seed), int(group_id), int(looks))
        for method in METHODS
        for seed in seeds
        for group_id in group_ids
        for looks in looks_levels
    }
    observed: set[tuple[str, int, int, int]] = set()
    for row in rows:
        key = (str(row["method"]), int(row["seed"]), int(row["group_id"]), int(row["looks"]))
        if key not in expected_keys or key in observed:
            raise ValueError(f"evaluation 行集合含非法或重复条目：{key}")
        observed.add(key)
    if observed != expected_keys:
        raise ValueError(f"evaluation seed/group 集合不完整：missing={len(expected_keys - observed)}")
    if set(scene_by_group) != set(int(group_id) for group_id in group_ids):
        raise ValueError("scene_by_group 必须精确覆盖冻结 evaluation groups")
    if not expected_methods.issubset({str(row["method"]) for row in rows}):
        raise ValueError("evaluation 缺少一项预登记基线方法")

    for row in rows:
        for metric in SUMMARY_METRICS:
            _value(row, metric)

    seed_summaries: list[dict[str, Any]] = []
    for method in METHODS:
        for model_seed in seeds:
            for looks in looks_levels:
                selected = [
                    row for row in rows
                    if row["method"] == method and int(row["seed"]) == int(model_seed) and int(row["looks"]) == int(looks)
                ]
                for metric in SUMMARY_METRICS:
                    values = np.asarray([_value(row, metric) for row in selected], dtype=np.float64)
                    seed_summaries.append(
                        {
                            "method": method,
                            "seed": int(model_seed),
                            "looks": int(looks),
                            "metric": metric,
                            "groups": int(values.size),
                            "mean": float(values.mean()),
                            "sample_std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                            "median": float(np.median(values)),
                        }
                    )

    pair_definitions = (
        ("M3_multiscale", "EDSR_joint"),
        ("M3_multiscale", "M2_single_path"),
    )
    pairwise: list[dict[str, Any]] = []
    pair_lookup: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    loo_rows: list[dict[str, Any]] = []
    for looks in looks_levels:
        for method_a, method_b in pair_definitions:
            for metric_index, metric in enumerate(SUMMARY_METRICS):
                bootstrap = paired_seed_group_bootstrap(
                    rows,
                    method_a=method_a,
                    method_b=method_b,
                    metric=metric,
                    looks=int(looks),
                    expected_seeds=seeds,
                    expected_group_ids=group_ids,
                    seed=bootstrap_seed,
                    resamples=bootstrap_resamples,
                )
                matrix = _comparison_matrix(
                    rows,
                    method_a=method_a,
                    method_b=method_b,
                    metric=metric,
                    looks=int(looks),
                    seeds=seeds,
                    group_ids=group_ids,
                )
                per_seed = []
                for index, seed_record in enumerate(bootstrap["per_seed"]):
                    seed_differences = matrix[index]
                    per_seed.append(
                        {
                            **seed_record,
                            "sample_std_difference": float(seed_differences.std(ddof=1))
                            if len(seed_differences) > 1
                            else 0.0,
                        }
                    )
                group_interval, seed_interval = _cluster_intervals(
                    matrix,
                    seed=bootstrap_seed + 1 + metric_index,
                    resamples=bootstrap_resamples,
                )
                record = {
                    **bootstrap,
                    "per_seed": per_seed,
                    "group_only_ci95_lower": group_interval["ci95_lower"],
                    "group_only_ci95_upper": group_interval["ci95_upper"],
                    "seed_only_ci95_lower": seed_interval["ci95_lower"],
                    "seed_only_ci95_upper": seed_interval["ci95_upper"],
                }
                key = (method_a, method_b, int(looks), metric)
                pair_lookup[key] = record
                pairwise.append(
                    {
                        **{key_name: value for key_name, value in record.items() if key_name != "per_seed"},
                        "per_seed_json": record["per_seed"],
                    }
                )

            psnr_matrix = _comparison_matrix(
                rows,
                method_a=method_a,
                method_b=method_b,
                metric="psnr_db",
                looks=int(looks),
                seeds=seeds,
                group_ids=group_ids,
            )
            for omitted_index, omitted_seed in enumerate(seeds):
                kept = np.delete(psnr_matrix, omitted_index, axis=0)
                group_means = kept.mean(axis=0)
                rng = np.random.default_rng(bootstrap_seed + 100 + omitted_index)
                sampled_groups = rng.integers(0, len(group_means), size=(bootstrap_resamples, len(group_means)))
                bootstrap_means = group_means[sampled_groups].mean(axis=1)
                lower, upper = np.percentile(bootstrap_means, (2.5, 97.5))
                loo_rows.append(
                    {
                        "method_a": method_a,
                        "method_b": method_b,
                        "looks": int(looks),
                        "metric": "psnr_db",
                        "omitted_seed": int(omitted_seed),
                        "mean_difference": float(group_means.mean()),
                        "group_only_ci95_lower": float(lower),
                        "group_only_ci95_upper": float(upper),
                        "positive_group_fraction": float(np.mean(group_means > 0.0)),
                    }
                )

    scene_rows: list[dict[str, Any]] = []
    for looks in looks_levels:
        for method_a, method_b in pair_definitions:
            for scene in dict.fromkeys(scene_by_group[int(group_id)] for group_id in group_ids):
                scene_groups = [int(group_id) for group_id in group_ids if scene_by_group[int(group_id)] == scene]
                for metric in SUMMARY_METRICS:
                    matrix = _comparison_matrix(
                        rows,
                        method_a=method_a,
                        method_b=method_b,
                        metric=metric,
                        looks=int(looks),
                        seeds=seeds,
                        group_ids=scene_groups,
                    )
                    scene_rows.append(
                        {
                            "method_a": method_a,
                            "method_b": method_b,
                            "looks": int(looks),
                            "scene_type": scene,
                            "metric": metric,
                            "groups": len(scene_groups),
                            "mean_difference": float(matrix.mean()),
                            "median_difference": float(np.median(matrix)),
                            "positive_fraction": float(np.mean(matrix > 0.0)),
                        }
                    )

    gate_metrics = {
        "M3_minus_EDSR_psnr_db": pair_lookup[("M3_multiscale", "EDSR_joint", 4, "psnr_db")],
        "M3_minus_M2_psnr_db": pair_lookup[("M3_multiscale", "M2_single_path", 4, "psnr_db")],
    }
    for metric in PRIMARY_GUARDRAILS:
        gate_metrics[metric] = pair_lookup[("M3_multiscale", "EDSR_joint", 4, metric)]
    pressure_metrics = {
        metric: pair_lookup[("M3_multiscale", "EDSR_joint", 1, metric)]
        for metric in PRIMARY_GUARDRAILS
    }
    absolute_summaries = {
        f"{method}:L{looks}:{metric}": record["mean"]
        for record in seed_summaries
        for method in [record["method"]]
        for looks in [record["looks"]]
        for metric in [record["metric"]]
        if record["seed"] == seeds[0]
    }
    return {
        "gate_metrics": gate_metrics,
        "pressure_guardrail_metrics": pressure_metrics,
        "pairwise_summary": pairwise,
        "seed_level_summary": seed_summaries,
        "scene_category_summary": scene_rows,
        "leave_one_seed_out": loo_rows,
        "first_seed_absolute_values": absolute_summaries,
    }
