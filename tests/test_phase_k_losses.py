from __future__ import annotations

import pytest
import torch

from scripts.phase_k_losses import compute_csd_loss, supervision_loss
from scripts.phase_k_models import PhaseKOutput


def test_csd_auxiliary_losses_match_hand_calculated_values():
    reference = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    pred = PhaseKOutput(
        prediction=torch.tensor([[[[0.5, 0.1], [0.1, 0.1]]]], requires_grad=True),
        coarse=torch.tensor([[[[0.5]]]], requires_grad=True),
        proportions=torch.tensor([[[[0.5]], [[0.25]], [[0.125]], [[0.125]]]], requires_grad=True),
    )

    losses = compute_csd_loss(pred, reference, lambda_coarse=0.5, lambda_structure=0.1)

    assert losses["coarse"].item() == pytest.approx(0.25)
    assert losses["structure"].item() == pytest.approx(-torch.log(torch.tensor(0.5)).item())
    assert losses["pixel"].item() == pytest.approx(0.2)
    assert losses["total"].item() == pytest.approx(0.2 + 0.5 * 0.25 + 0.1 * (-torch.log(torch.tensor(0.5)).item()))
    losses["total"].backward()
    assert torch.isfinite(pred.prediction.grad).all()
    assert torch.isfinite(pred.coarse.grad).all()
    assert torch.isfinite(pred.proportions.grad).all()


def test_structure_auxiliary_is_zero_when_every_block_is_below_threshold():
    reference = torch.full((1, 1, 2, 2), 1e-7)
    pred = PhaseKOutput(
        prediction=torch.zeros_like(reference),
        coarse=torch.full((1, 1, 1, 1), 1e-7),
        proportions=torch.full((1, 4, 1, 1), 0.25),
    )

    losses = compute_csd_loss(pred, reference, lambda_coarse=0.0, lambda_structure=1.0)

    assert losses["valid_structure_fraction"].item() == 0.0
    assert losses["structure"].item() == 0.0
    assert torch.isfinite(losses["total"])


def test_clean_noisy_losses_and_gamma_nll_are_finite_and_match_definitions():
    prediction = torch.tensor([0.25, 0.5, 0.75], requires_grad=True)
    target = torch.tensor([0.5, 0.5, 1.0])
    noisy = torch.tensor([0.2, 0.4, 0.8])

    assert supervision_loss(prediction, target, "clean_l1").item() == pytest.approx(1.0 / 6.0)
    assert supervision_loss(prediction, target, "clean_mse").item() == pytest.approx(0.0416666667)
    expected_nll = 4.0 * (torch.log(prediction.detach() + 1e-8) + noisy / (prediction.detach() + 1e-8)).mean()
    actual_nll = supervision_loss(prediction, noisy, "gamma_nll", looks=4)
    assert actual_nll.item() == pytest.approx(expected_nll.item())
    actual_nll.backward()
    assert torch.isfinite(prediction.grad).all()


def test_gamma_nll_rejects_nonpositive_prediction_and_invalid_looks():
    with pytest.raises(ValueError, match="strictly positive"):
        supervision_loss(torch.tensor([0.0]), torch.tensor([0.2]), "gamma_nll", looks=4)
    with pytest.raises(ValueError, match="looks"):
        supervision_loss(torch.tensor([0.2]), torch.tensor([0.2]), "gamma_nll", looks=3)
