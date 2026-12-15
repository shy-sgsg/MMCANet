from __future__ import annotations

import pytest

from scripts.phase_k_screen_validation import validate_screen_rows


def test_screen_validator_allows_distinct_frozen_group_id_namespaces_by_cohort():
    expected_runs = {("K-A0", 11), ("K-A1", 11)}
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    rows = []
    for cohort, start in starts.items():
        for method, seed in expected_runs:
            for offset in (0, 1):
                rows.append({
                    "method_id": method,
                    "seed": str(seed),
                    "cohort": cohort,
                    "group_id": str(start + offset),
                })

    validate_screen_rows(rows, expected_runs, expected_groups_per_cohort=2)


def test_screen_validator_rejects_missing_pairs_inside_any_cohort():
    expected_runs = {("K-A0", 11), ("K-A1", 11)}
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    rows = [
        {"method_id": method, "seed": "11", "cohort": cohort, "group_id": str(start + offset)}
        for cohort, start in starts.items()
        for method, _ in expected_runs
        for offset in (0, 1)
    ]
    rows.remove({"method_id": "K-A1", "seed": "11", "cohort": "screen_b", "group_id": "730000001"})
    with pytest.raises(ValueError, match="样本集合不完整|样本数不完整"):
        validate_screen_rows(rows, expected_runs, expected_groups_per_cohort=2)


def test_screen_validator_rejects_group_ids_outside_frozen_cohort():
    expected_runs = {("K-A0", 11)}
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    rows = [
        {"method_id": method, "seed": "11", "cohort": cohort, "group_id": str(start)}
        for cohort, start in starts.items()
        for method, _ in expected_runs
    ]
    for row in rows:
        row.update({"scene_type": "uniform", "looks": "1", "psf_sigma": "0.0", "noise_correlation_scale": "1.0"})
    metadata = {role: {start: {"scene_type": "uniform", "looks": 1, "psf_sigma": 0.0, "noise_correlation_scale": 1.0}} for role, start in starts.items()}
    rows[1]["group_id"] = str(starts["screen_b"] + 1)
    with pytest.raises(ValueError, match="group_id 集合"):
        validate_screen_rows(rows, expected_runs, expected_groups_per_cohort=1, expected_group_metadata=metadata)


def test_screen_validator_rejects_metadata_mismatch_with_frozen_cohort():
    expected_runs = {("K-A0", 11)}
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    rows = [
        {
            "method_id": method,
            "seed": "11",
            "cohort": cohort,
            "group_id": str(start),
            "scene_type": "wrong-scene",
            "looks": "1",
            "psf_sigma": "0.0",
            "noise_correlation_scale": "1.0",
        }
        for cohort, start in starts.items()
        for method, _ in expected_runs
    ]
    metadata = {role: {start: {"scene_type": "uniform", "looks": 1, "psf_sigma": 0.0, "noise_correlation_scale": 1.0}} for role, start in starts.items()}
    with pytest.raises(ValueError, match="scene_type 与冻结清单不符"):
        validate_screen_rows(rows, expected_runs, expected_groups_per_cohort=1, expected_group_metadata=metadata)
