from __future__ import annotations

import pytest
import torch

from scripts.phase_k_theory import decompose_subpixels, reconstruct_subpixels


def test_decomposition_uses_tl_tr_bl_br_order_and_reconstructs_known_blocks():
    source = torch.tensor(
        [[[[1.0, 2.0, 2.0, 2.0], [3.0, 4.0, 2.0, 2.0],
           [0.0, 0.0, 1e-6, 1e-6], [0.0, 0.0, 1e-6, 1e-6]]]],
        dtype=torch.float32,
    )

    coarse, proportions, valid = decompose_subpixels(source, intensity_threshold=1e-4)

    assert coarse.shape == (1, 1, 2, 2)
    assert torch.equal(coarse, torch.tensor([[[[2.5, 2.0], [0.0, 1e-6]]]]))
    assert torch.allclose(
        proportions[0, :, 0, 0], torch.tensor([0.1, 0.2, 0.3, 0.4]), atol=1e-7
    )
    assert torch.equal(proportions[0, :, 0, 1], torch.full((4,), 0.25))
    assert torch.equal(proportions[0, :, 1, 0], torch.zeros(4))
    assert torch.equal(proportions[0, :, 1, 1], torch.full((4,), 0.25))
    assert torch.equal(valid, torch.tensor([[[[True, True], [False, False]]]]))
    assert torch.allclose(reconstruct_subpixels(coarse, proportions), source, atol=1e-7)


def test_uniform_and_bright_pixel_blocks_have_exact_mean_conservation():
    source = torch.zeros((1, 1, 4, 4), dtype=torch.float32)
    source[:, :, :2, :2] = 0.375
    source[:, :, 2, 2] = 4.0

    coarse, proportions, valid = decompose_subpixels(source)
    reconstructed = reconstruct_subpixels(coarse, proportions)

    assert torch.equal(coarse, torch.tensor([[[[0.375, 0.0], [0.0, 1.0]]]]))
    assert torch.equal(proportions[0, :, 0, 0], torch.full((4,), 0.25))
    assert torch.equal(proportions[0, :, 1, 1], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert bool(valid[0, 0, 0, 0]) and bool(valid[0, 0, 1, 1])
    assert torch.allclose(reconstructed, source, atol=1e-6)
    assert torch.allclose(reconstructed.unfold(2, 2, 2).unfold(3, 2, 2).mean(dim=(-1, -2)), coarse)


def test_subpixel_decomposition_rejects_invalid_intensity_inputs():
    with pytest.raises(ValueError, match="non-negative"):
        decompose_subpixels(torch.tensor([[[[-1.0, 0.0], [0.0, 0.0]]]]))
    with pytest.raises(ValueError, match="finite"):
        decompose_subpixels(torch.tensor([[[[float("nan"), 0.0], [0.0, 0.0]]]]))
    with pytest.raises(ValueError, match="偶数"):
        decompose_subpixels(torch.ones((1, 1, 3, 4)))


def test_subpixel_reconstruction_backpropagates_finite_gradients():
    coarse = torch.tensor([[[[0.25, 0.7], [0.0, 1e-5]]]], requires_grad=True)
    logits = torch.tensor(
        [[[[0.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]],
          [[2.0, -1.0], [0.0, 0.0]], [[3.0, 2.0], [0.0, 0.0]]]],
        requires_grad=True,
    )
    proportions = torch.softmax(logits.float(), dim=1)
    output = reconstruct_subpixels(coarse, proportions)
    output.square().mean().backward()

    assert output.shape == (1, 1, 4, 4)
    assert torch.isfinite(output).all()
    assert torch.isfinite(coarse.grad).all()
    assert torch.isfinite(logits.grad).all()
    assert coarse.grad.abs().sum() > 0
    assert logits.grad.abs().sum() > 0


def test_subpixel_reconstruction_is_stable_for_low_precision_inputs():
    source = torch.tensor([[[[0.75, 0.25], [1e-3, 1e-3]]]], dtype=torch.float16)
    coarse, proportions, valid = decompose_subpixels(source)
    output = reconstruct_subpixels(coarse, proportions)

    assert output.dtype == torch.float32
    assert torch.isfinite(output).all()
    assert torch.allclose(output, source.float(), atol=1e-6, rtol=1e-3)
    assert valid.dtype == torch.bool


def test_step_edges_and_large_dynamic_range_survive_decompose_reconstruct():
    source = torch.tensor(
        [[[[0.2, 0.2, 0.8, 0.8], [0.2, 0.2, 0.8, 0.8],
           [1e-6, 1e6, 1e-6, 1e6], [1e-6, 1e6, 1e-6, 1e6]]]],
        dtype=torch.float32,
    )

    coarse, proportions, valid = decompose_subpixels(source, intensity_threshold=1e-4)
    reconstructed = reconstruct_subpixels(coarse, proportions)

    assert torch.equal(coarse[0, 0, 0], torch.tensor([0.2, 0.8]))
    assert torch.allclose(reconstructed[:,:,:2], source[:,:,:2], atol=1e-7)
    assert torch.allclose(reconstructed[:,:,2:], source[:,:,2:], atol=1e-2, rtol=1e-6)
    assert bool(valid[0, 0, 1, 0]) and bool(valid[0, 0, 1, 1])
    assert torch.isfinite(proportions).all()


def test_noisy_target_monte_carlo_matches_mse_gradient_and_variance_theory():
    from scripts.phase_k_theory import monte_carlo_supervision

    result = monte_carlo_supervision(
        true_intensity=0.4,
        prediction=0.5,
        looks=4,
        noisy_draws=250_000,
        reference_replicates=4,
        seed=901,
    )

    assert result["clean_mse_gradient"] == pytest.approx(0.2)
    assert result["noisy_mse_gradient_mean"] == pytest.approx(0.2, abs=0.01)
    assert result["noisy_mse_gradient_variance"] == pytest.approx(0.16, abs=0.01)
    assert result["noisy_mse_gradient_variance_theory"] == pytest.approx(0.16)
    assert result["four_reference_gradient_variance_theory"] == pytest.approx(0.04)
    assert result["gamma_nll_gradient_at_truth_mean"] == pytest.approx(0.0, abs=0.02)
    assert result["noisy_l1_gradient_mean"] != pytest.approx(result["clean_l1_gradient"], abs=0.5)
