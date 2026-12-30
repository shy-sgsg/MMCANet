from __future__ import annotations

import pytest
import torch
from torch import nn

from scripts.phase_l_supervision import (
    combine_reference_targets,
    empirical_reference_gradient_variance,
    estimate_reference_change_mask,
    equal_reference_weights,
    oracle_reliability_weights,
    reference_mean_variance,
    reliability_reference_weights,
    simulate_reference_mean_variance,
)


def test_equal_and_robust_reference_targets_handle_outlier_pixel():
    references = torch.tensor([0.2, 0.21, 0.19, 0.95], dtype=torch.float32).view(1, 4, 1, 1, 1)

    equal = combine_reference_targets(references, method="mean")
    median = combine_reference_targets(references, method="median")
    trimmed = combine_reference_targets(references, method="trimmed_mean", trim_fraction=0.25)

    assert equal.item() == pytest.approx(0.3875)
    assert median.item() == pytest.approx(0.2)
    assert trimmed.item() == pytest.approx(0.205)


def test_reliability_weights_downweight_inconsistent_reference_and_normalize():
    references = torch.tensor([0.2, 0.21, 0.19, 0.95], dtype=torch.float32).view(1, 4, 1, 1, 1)
    weights = reliability_reference_weights(references)
    target = combine_reference_targets(references, method="reliability")

    assert weights.shape == references.shape
    assert torch.allclose(weights.sum(dim=1), torch.ones((1, 1, 1, 1)))
    assert weights[0, 3, 0, 0, 0] < weights[0, 0, 0, 0, 0]
    assert target.item() < 0.3


def test_invalid_reference_mask_or_oracle_weights_fail_closed():
    references = torch.ones((1, 2, 1, 2, 2))
    invalid_mask = torch.zeros_like(references, dtype=torch.bool)

    with pytest.raises(ValueError, match="至少有一个有效参考"):
        equal_reference_weights(references, valid_mask=invalid_mask)
    with pytest.raises(ValueError, match="必须显式提供"):
        combine_reference_targets(references, method="oracle")
    with pytest.raises(ValueError, match="权重之和"):
        combine_reference_targets(
            references,
            method="oracle",
            weights=torch.zeros_like(references),
        )


def test_change_mask_detects_reference_local_change_and_oracle_excludes_it():
    base = torch.full((1, 1, 32, 32), 0.2)
    clean_references = base.unsqueeze(1).repeat(1, 4, 1, 1, 1)
    changed = torch.zeros((32, 32), dtype=torch.bool)
    changed[12:20, 12:20] = True
    clean_references[0, 3, 0][changed] = 0.4
    noisy_references = clean_references * 1.05

    estimated = estimate_reference_change_mask(noisy_references, robust_z=3.0, dilation_size=1)
    weights, loss_mask = oracle_reliability_weights(
        noisy_references,
        clean_references,
        base,
        looks=4,
    )

    assert estimated[0, 0, 15, 15]
    assert weights[0, 3, 0, 15, 15] == 0.0
    assert weights[0, :3, 0, 15, 15].sum().item() == pytest.approx(1.0)
    assert loss_mask[0, 0, 15, 15]


def test_oracle_change_mask_excludes_pixels_with_no_stable_reference():
    references = torch.full((1, 2, 1, 8, 8), 0.3)
    reference_clean = torch.full_like(references, 0.3)
    clean_target = torch.full((1, 1, 8, 8), 0.2)

    weights, loss_mask = oracle_reliability_weights(
        references,
        reference_clean,
        clean_target,
        looks=4,
    )

    assert not loss_mask.any()
    assert torch.allclose(weights.sum(dim=1), torch.ones_like(clean_target))


@pytest.mark.parametrize("correlation", [0.0, 0.3, 0.8])
def test_equicorrelated_mean_variance_matches_monte_carlo(correlation):
    expected = reference_mean_variance(
        variance=0.25,
        reference_count=8,
        pairwise_correlation=correlation,
    )
    empirical = simulate_reference_mean_variance(
        variance=0.25,
        reference_count=8,
        pairwise_correlation=correlation,
        trials=120_000,
        seed=81,
    )

    assert empirical == pytest.approx(expected, rel=0.02)
    if correlation == 0.0:
        assert expected == pytest.approx(0.25 / 8)
    else:
        assert expected > 0.25 / 8


def test_empirical_reference_gradient_variance_is_finite_and_seeded():
    class _Upsample(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2)

        def forward(self, values):
            return self.layer(values)

    torch.manual_seed(12)
    model = _Upsample()
    inputs = torch.rand((3, 1, 4, 4))
    reference_bank = torch.rand((3, 4, 1, 8, 8))
    first = empirical_reference_gradient_variance(
        model,
        inputs,
        reference_bank,
        reference_count=2,
        draws=8,
        seed=91,
    )
    second = empirical_reference_gradient_variance(
        model,
        inputs,
        reference_bank,
        reference_count=2,
        draws=8,
        seed=91,
    )

    assert first == second
    assert first["coordinate_count"] > 0
    assert first["mean_gradient_coordinate_variance"] >= 0.0
    assert first["mean_gradient_norm"] > 0.0
