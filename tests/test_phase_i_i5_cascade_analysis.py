from __future__ import annotations

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_cascade_analysis import (
    aggregate_noise_replicates,
    mean_across_seeds,
)


def _rows(model: str, seed: int, offset: float = 0.0) -> dict[int, list[dict[str, object]]]:
    by_rep: dict[int, list[dict[str, object]]] = {}
    for replicate in (1, 2, 3):
        current = []
        for group_id in (10, 11):
            for look in (1, 2):
                current.append({
                    "model_id": f"{model}_seed{seed}",
                    "seed": seed,
                    "group_id": group_id,
                    "look": look,
                    "scene_type": "step_edge",
                    "generator_mode": "independent",
                    "psnr_db": 20.0 + replicate + group_id / 100.0 + look + offset,
                    "edge_amplitude_mae": 0.1,
                    "bright_peak_abs_error": 0.2 if group_id == 10 else "",
                    "test_set_accessed": False,
                    "test_set_used": False,
                })
        by_rep[replicate] = current
    return by_rep


def test_aggregate_noise_replicates_averages_within_group_and_look() -> None:
    rows = aggregate_noise_replicates(
        _rows("cascade_dn_sr", 202612201),
        expected_group_ids=(10, 11),
        model_name="cascade_dn_sr",
        seed=202612201,
        looks=(1, 2),
        metrics=("psnr_db", "edge_amplitude_mae", "bright_peak_abs_error"),
    )
    assert len(rows) == 4
    first = next(row for row in rows if row["group_id"] == 10 and row["look"] == 1)
    assert first["psnr_db"] == pytest.approx(23.1)
    assert first["bright_peak_abs_error"] == pytest.approx(0.2)
    second_group = next(row for row in rows if row["group_id"] == 11 and row["look"] == 1)
    assert second_group["bright_peak_abs_error"] is None


def test_aggregate_rejects_missing_replicate_or_duplicate_group_look() -> None:
    incomplete = _rows("cascade_dn_sr", 202612201)
    del incomplete[3]
    with pytest.raises(ValueError):
        aggregate_noise_replicates(
            incomplete,
            expected_group_ids=(10, 11), model_name="cascade_dn_sr",
            seed=202612201, looks=(1, 2), metrics=("psnr_db",),
        )
    duplicate = _rows("cascade_dn_sr", 202612201)
    duplicate[1].append(dict(duplicate[1][0]))
    with pytest.raises(ValueError):
        aggregate_noise_replicates(
            duplicate,
            expected_group_ids=(10, 11), model_name="cascade_dn_sr",
            seed=202612201, looks=(1, 2), metrics=("psnr_db",),
        )


def test_aggregate_rejects_metric_applicability_drift_across_replicates() -> None:
    data = _rows("cascade_dn_sr", 202612201)
    data[2][0]["bright_peak_abs_error"] = ""
    with pytest.raises(ValueError):
        aggregate_noise_replicates(
            data,
            expected_group_ids=(10, 11), model_name="cascade_dn_sr",
            seed=202612201, looks=(1, 2), metrics=("bright_peak_abs_error",),
        )


def test_mean_across_seeds_requires_complete_matching_coverage() -> None:
    averaged = []
    for seed, offset in ((202612201, 0.0), (202612202, 1.0), (202612203, 2.0)):
        averaged.extend(aggregate_noise_replicates(
            _rows("cascade_dn_sr", seed, offset),
            expected_group_ids=(10, 11), model_name="cascade_dn_sr",
            seed=seed, looks=(1, 2), metrics=("psnr_db",),
        ))
    rows = mean_across_seeds(
        averaged,
        model_name="cascade_dn_sr",
        expected_seeds=(202612201, 202612202, 202612203),
        expected_group_ids=(10, 11),
        looks=(1, 2),
        metrics=("psnr_db",),
    )
    assert len(rows) == 4
    first = next(row for row in rows if row["group_id"] == 10 and row["look"] == 1)
    assert first["psnr_db"] == pytest.approx(24.1)
    with pytest.raises(ValueError):
        mean_across_seeds(
            averaged[:-1], model_name="cascade_dn_sr",
            expected_seeds=(202612201, 202612202, 202612203),
            expected_group_ids=(10, 11), looks=(1, 2), metrics=("psnr_db",),
        )
