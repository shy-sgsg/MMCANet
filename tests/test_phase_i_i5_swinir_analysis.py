from __future__ import annotations

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_swinir_analysis import (
    aggregate_swinir_noise_replicates,
    summarize_swinir_seeds,
)


def _rows(seed: int, replicate: int, group_ids: list[int]) -> list[dict[str, object]]:
    result = []
    for group_id in group_ids:
        for look in (1, 4):
            result.append({
                "model_id": f"SwinIR_seed{seed}",
                "condition_mode": "not_applicable",
                "condition_looks": "",
                "look": look,
                "group_id": group_id,
                "seed": seed,
                "scene_type": "step_edge",
                "generator_mode": "independent",
                "psnr_db": 20.0 + group_id + look + replicate,
                "test_set_accessed": "False",
                "test_set_used": "False",
            })
    return result


def test_aggregate_averages_noise_replicates_without_increasing_group_count() -> None:
    seed = 202612101
    groups = [140000000, 140000001]
    rows = aggregate_swinir_noise_replicates(
        {rep: _rows(seed, rep, groups) for rep in (1, 2, 3)},
        expected_group_ids=groups,
        seed=seed,
        looks=(1, 4),
        metrics=("psnr_db",),
    )
    assert len(rows) == 4
    assert rows[0]["psnr_db"] == pytest.approx(22.0 + rows[0]["group_id"] + rows[0]["look"])
    assert {row["noise_replicates_averaged"] for row in rows} == {3}
    assert {row["test_set_used"] for row in rows} == {False}


def test_aggregate_rejects_incomplete_group_look_coverage() -> None:
    seed = 202612101
    groups = [140000000, 140000001]
    by_rep = {rep: _rows(seed, rep, groups) for rep in (1, 2, 3)}
    by_rep[2] = by_rep[2][:-1]
    with pytest.raises(ValueError, match="coverage"):
        aggregate_swinir_noise_replicates(
            by_rep,
            expected_group_ids=groups,
            seed=seed,
            looks=(1, 4),
            metrics=("psnr_db",),
        )


def test_aggregate_rejects_different_metric_applicability_across_replicates() -> None:
    seed = 202612101
    groups = [140000000]
    by_rep = {rep: _rows(seed, rep, groups) for rep in (1, 2, 3)}
    by_rep[2][0]["psnr_db"] = ""
    with pytest.raises(ValueError, match="applicability"):
        aggregate_swinir_noise_replicates(
            by_rep,
            expected_group_ids=groups,
            seed=seed,
            looks=(1, 4),
            metrics=("psnr_db",),
        )


def test_seed_summary_reports_group_denominator_and_seed_spread() -> None:
    rows = []
    for seed, offset in ((202612101, 0.0), (202612102, 1.0), (202612103, 2.0)):
        for group_id in (140000000, 140000001):
            for look in (1, 4):
                rows.append({"seed": seed, "group_id": group_id, "look": look, "psnr_db": 20.0 + offset + group_id % 10, "edge_amplitude_mae": None})
    result = summarize_swinir_seeds(rows, metrics=("psnr_db", "edge_amplitude_mae"))
    psnr = next(row for row in result if row["look"] == 1 and row["metric"] == "psnr_db")
    assert psnr["n_seeds"] == 3
    assert psnr["n_groups_per_seed"] == 2
    assert psnr["mean_of_seed_means"] == pytest.approx(21.5)
    assert psnr["std_between_seed_means"] == pytest.approx(1.0)
