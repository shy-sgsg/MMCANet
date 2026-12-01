"""固定场景组配对统计工具。"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import numpy as np


def _metric_value(row: Mapping[str, Any], metric: str) -> float:
    if metric == "edge_strength_absolute_ratio_deviation":
        value = row.get("edge_strength_ratio")
        if value is None:
            raise ValueError(f"metric {metric} has missing edge strength ratio")
        result = abs(float(value) - 1.0)
    else:
        value = row.get(metric)
        if value is None:
            raise ValueError(f"metric {metric} is missing")
        result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"metric {metric} must be finite")
    return result


def paired_group_bootstrap(
    rows: Iterable[Mapping[str, Any]],
    *,
    method_a: str,
    method_b: str,
    metric: str,
    looks: int,
    expected_group_ids: Iterable[int],
    seed: int = 20261201,
    resamples: int = 10000,
) -> dict[str, Any]:
    """Compute equal-group paired differences and a percentile bootstrap CI."""
    if not method_a or not method_b or method_a == method_b:
        raise ValueError("paired comparison requires two distinct method names")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    expected = tuple(int(group_id) for group_id in expected_group_ids)
    expected_set = set(expected)
    if not expected or len(expected_set) != len(expected):
        raise ValueError("expected_group_ids must be non-empty and unique")

    by_method: dict[str, dict[int, float]] = {method_a: {}, method_b: {}}
    for row in rows:
        if row.get("looks") != looks:
            continue
        method = row.get("method")
        if method not in by_method:
            continue
        group_id = int(row["group_id"])
        if group_id in by_method[method]:
            raise ValueError(f"duplicate group row for method={method}, group_id={group_id}")
        by_method[method][group_id] = _metric_value(row, metric)

    for method, values in by_method.items():
        if set(values) != expected_set:
            missing = sorted(expected_set - set(values))
            extra = sorted(set(values) - expected_set)
            raise ValueError(
                f"group set for {method} does not match expected groups; missing={missing}, extra={extra}"
            )
    differences = np.asarray(
        [by_method[method_a][group_id] - by_method[method_b][group_id] for group_id in expected],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(differences), size=(resamples, len(differences)))
    bootstrap_means = differences[sampled].mean(axis=1)
    lower, upper = np.percentile(bootstrap_means, (2.5, 97.5))
    return {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "looks": int(looks),
        "groups": len(differences),
        "mean_difference": float(differences.mean()),
        "median_difference": float(np.median(differences)),
        "sample_std_difference": float(differences.std(ddof=1)) if len(differences) > 1 else 0.0,
        "positive_fraction": float(np.mean(differences > 0.0)),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "interval_method": "two_sided_percentile_95_percentile",
    }


def paired_seed_group_bootstrap(
    rows: Iterable[Mapping[str, Any]],
    *,
    method_a: str,
    method_b: str,
    metric: str,
    looks: int,
    expected_seeds: Iterable[int],
    expected_group_ids: Iterable[int],
    seed: int = 20261201,
    resamples: int = 10000,
) -> dict[str, Any]:
    """Bootstrap paired model seeds and source groups as separate clusters.

    The two-way resampling keeps each method paired within both a model seed
    and a source group. It does not treat the seed-by-group cells as IID.
    """
    if not method_a or not method_b or method_a == method_b:
        raise ValueError("paired comparison requires two distinct method names")
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    expected_seed_values = tuple(int(value) for value in expected_seeds)
    expected_group_values = tuple(int(value) for value in expected_group_ids)
    if not expected_seed_values or len(set(expected_seed_values)) != len(expected_seed_values):
        raise ValueError("expected_seeds must be non-empty and unique")
    if not expected_group_values or len(set(expected_group_values)) != len(expected_group_values):
        raise ValueError("expected_group_ids must be non-empty and unique")

    selected_methods = {method_a, method_b}
    values: dict[str, dict[tuple[int, int], float]] = {method_a: {}, method_b: {}}
    for row in rows:
        if row.get("looks") != looks or row.get("method") not in selected_methods:
            continue
        try:
            model_seed = int(row["seed"])
            group_id = int(row["group_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("seeded metric rows require integer seed and group_id") from exc
        if model_seed not in expected_seed_values:
            raise ValueError(f"unexpected model seed {model_seed}")
        if group_id not in expected_group_values:
            raise ValueError(f"unexpected group id {group_id}")
        method = str(row["method"])
        key = (model_seed, group_id)
        if key in values[method]:
            raise ValueError(f"duplicate seed/group row for method={method}, key={key}")
        values[method][key] = _metric_value(row, metric)

    expected_keys = {
        (model_seed, group_id)
        for model_seed in expected_seed_values
        for group_id in expected_group_values
    }
    for method, method_values in values.items():
        if set(method_values) != expected_keys:
            missing = sorted(expected_keys - set(method_values))
            extra = sorted(set(method_values) - expected_keys)
            raise ValueError(
                f"seed/group set for {method} does not match expected pairs; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )

    differences = np.asarray(
        [
            [
                values[method_a][(model_seed, group_id)]
                - values[method_b][(model_seed, group_id)]
                for group_id in expected_group_values
            ]
            for model_seed in expected_seed_values
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    sampled_seeds = rng.integers(0, len(expected_seed_values), size=(resamples, len(expected_seed_values)))
    sampled_groups = rng.integers(0, len(expected_group_values), size=(resamples, len(expected_group_values)))
    sampled = differences[sampled_seeds[:, :, None], sampled_groups[:, None, :]]
    bootstrap_means = sampled.mean(axis=(1, 2))
    lower, upper = np.percentile(bootstrap_means, (2.5, 97.5))
    per_seed = []
    for index, model_seed in enumerate(expected_seed_values):
        seed_differences = differences[index]
        per_seed.append(
            {
                "seed": model_seed,
                "mean_difference": float(seed_differences.mean()),
                "median_difference": float(np.median(seed_differences)),
                "positive_fraction": float(np.mean(seed_differences > 0.0)),
            }
        )
    seed_means = np.asarray([item["mean_difference"] for item in per_seed], dtype=np.float64)
    return {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "looks": int(looks),
        "seeds": len(expected_seed_values),
        "groups_per_seed": len(expected_group_values),
        "mean_difference": float(differences.mean()),
        "seed_mean_std": float(seed_means.std(ddof=1)) if len(seed_means) > 1 else 0.0,
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "bootstrap_resamples": resamples,
        "bootstrap_seed": seed,
        "interval_method": "two_way_percentile_95_percent_seed_and_group_cluster_bootstrap",
        "per_seed": per_seed,
    }
