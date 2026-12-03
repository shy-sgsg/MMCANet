from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_i_structure_speckle_20261202_code.phase_i_evaluation import (
    aggregate_group_metrics,
    evaluate_fixed_noise,
)


class _ConditionProbe(nn.Module):
    conditioned = True

    def forward(self, image: torch.Tensor, looks: torch.Tensor | None = None) -> torch.Tensor:
        assert looks is not None
        scale = looks.reshape(-1, 1, 1, 1) / 4.0
        return F.interpolate(image * scale, scale_factor=2, mode="nearest")


class _UnconditionedProbe(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return F.interpolate(image, scale_factor=2, mode="nearest")


def _fixture_inputs():
    y, x = np.mgrid[:32, :32]
    reference = np.stack(
        [
            (0.15 + 0.65 * (x >= 16)).astype(np.float32),
            (0.1 + 0.7 * (y >= 20)).astype(np.float32),
        ],
        axis=0,
    )[:, None]
    speckle = np.ones((2, 1, 16, 16), dtype=np.float32)
    ids = [880_000_001, 880_000_002]
    metadata = {
        ids[0]: {"scene_type": "fixture_vertical_edge", "generator_mode": "fixture", "bright_regions": []},
        ids[1]: {"scene_type": "fixture_horizontal_edge", "generator_mode": "fixture", "bright_regions": []},
    }
    return reference, {1: speckle}, ids, metadata


def test_condition_ablation_uses_same_fixed_inputs_and_groups_noise_levels():
    reference, speckle, ids, metadata = _fixture_inputs()
    rows = evaluate_fixed_noise(
        _ConditionProbe(),
        reference,
        speckle,
        ids,
        model_id="condition_probe",
        seed=7,
        metadata_by_group=metadata,
        condition_modes=("correct", "fixed_l4", "wrong"),
        device="cpu",
        batch_size=2,
    )

    assert len(rows) == 6
    assert {row["group_id"] for row in rows} == set(ids)
    assert {row["look"] for row in rows} == {1}
    condition_values = {row["condition_mode"]: row["condition_looks"] for row in rows}
    assert condition_values == {"correct": 1, "fixed_l4": 4, "wrong": 8}
    assert all(row["generator_mode"] == "fixture" for row in rows)
    assert all(np.isfinite(row["psnr_db"]) for row in rows)

    aggregate = aggregate_group_metrics(rows)
    assert len(aggregate) == 3
    assert all(row["n_groups"] == 2 for row in aggregate)
    assert {row["condition_mode"] for row in aggregate} == {"correct", "fixed_l4", "wrong"}


def test_unconditioned_evaluation_records_one_group_metric_per_fixed_look():
    reference, speckle, ids, metadata = _fixture_inputs()
    noise = speckle[1]
    rows = evaluate_fixed_noise(
        _UnconditionedProbe(),
        reference[:1],
        {1: noise[1:], 3: noise[:1]},
        ids[:1],
        model_id="plain_probe",
        seed=11,
        metadata_by_group={ids[0]: metadata[ids[0]]},
        device="cpu",
        batch_size=1,
    )

    assert len(rows) == 2
    assert {(row["group_id"], row["look"], row["condition_mode"]) for row in rows} == {
        (ids[0], 1, "not_applicable"),
        (ids[0], 3, "not_applicable"),
    }
    assert all(row["condition_looks"] is None for row in rows)


def test_evaluator_rejects_nonmatching_group_and_noise_shapes():
    reference, speckle, ids, _ = _fixture_inputs()
    with pytest.raises(ValueError, match="one group ID per reference"):
        evaluate_fixed_noise(
            _UnconditionedProbe(), reference, speckle, ids[:1], model_id="bad", seed=1, device="cpu"
        )
    with pytest.raises(ValueError, match="speckle shape"):
        evaluate_fixed_noise(
            _UnconditionedProbe(), reference, {1: speckle[1][0]}, ids, model_id="bad", seed=1, device="cpu"
        )
