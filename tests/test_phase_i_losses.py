from __future__ import annotations

import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import compute_loss_components


def test_loss_components_are_zero_for_exact_reconstruction():
    target = torch.rand(2, 1, 32, 32)
    parts = compute_loss_components(target, target)
    assert parts["pixel"].item() == 0.0
    assert parts["edge"].item() == 0.0
    assert parts["bright"].item() == 0.0
    assert parts["radiometric"].item() == 0.0


def test_loss_components_have_expected_order_and_finite_gradients():
    target = torch.rand(2, 1, 32, 32)
    prediction = (target + 0.01 * torch.randn_like(target)).requires_grad_(True)
    parts = compute_loss_components(prediction, target)
    assert set(parts) == {"pixel", "edge", "bright", "radiometric"}
    assert all(torch.isfinite(value) and value.item() >= 0.0 for value in parts.values())
    total = parts["pixel"] + 0.1 * parts["edge"] + 0.2 * parts["bright"] + 0.1 * parts["radiometric"]
    total.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_conditioned_edsr_starts_as_identity_control():
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import ConditionedEDSR

    model = ConditionedEDSR(num_feat=8, num_blocks=2, conditioned=True).eval()
    image = torch.rand(2, 1, 16, 16)
    looks = torch.tensor([1.0, 8.0])
    with torch.inference_mode():
        expected = model.network(image)
        actual = model(image, looks)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_ssdc_candidates_have_valid_shapes_and_capacity_variant_is_plain():
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import SSDCNet

    ordinary = SSDCNet(channels=8, blocks=2, multiscale=False, dual_branch=False).eval()
    candidate = SSDCNet(channels=8, blocks=2, multiscale=True, dual_branch=True).eval()
    image = torch.rand(2, 1, 16, 16)
    with torch.inference_mode():
        ordinary_output = ordinary(image)
        candidate_output = candidate(image)
    assert ordinary_output.shape == (2, 1, 32, 32)
    assert candidate_output.shape == (2, 1, 32, 32)
    assert ordinary.structure3 is None
    assert ordinary.speckle is None
    assert sum(p.numel() for p in candidate.parameters()) > sum(p.numel() for p in ordinary.parameters())


def test_amp_training_keeps_final_bias_gradient_finite(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA required for AMP overflow regression")
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import train_model

    from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import make_phase_i_scene

    class StopAfterRegressionWindow(Exception):
        pass

    optimizer_steps = 0
    original_step = torch.optim.Adam.step

    def stop_after_18_updates(optimizer, *args, **kwargs):
        nonlocal optimizer_steps
        result = original_step(optimizer, *args, **kwargs)
        optimizer_steps += 1
        if optimizer_steps == 18:
            raise StopAfterRegressionWindow
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", stop_after_18_updates)

    train_ids = list(range(10_000_000, 10_000_512))
    train_bank = np.stack([
        make_phase_i_scene(group_id, generator_mode="phase_g_port" if group_id % 2 == 0 else "independent")["reference"][None]
        for group_id in train_ids
    ])
    selection_ids = list(range(20_000_000, 20_000_004))
    selection_bank = np.stack([
        make_phase_i_scene(group_id, generator_mode="phase_g_port" if group_id % 2 == 0 else "independent")["reference"][None]
        for group_id in selection_ids
    ])
    fixed_noise = np.ones((4, 4, 1, 64, 64), dtype=np.float32)
    with pytest.raises(StopAfterRegressionWindow):
        train_model(
            run_dir=tmp_path / "amp_regression",
            train_bank=train_bank,
            train_group_ids=list(range(10_000_000, 10_000_512)),
            selection_bank=selection_bank,
            selection_fixed_noise=fixed_noise,
            seed=20261203,
            # Preserve the original 5,000-step schedule and 500-step warmup.
            updates=5000,
            batch_size=8,
            model_name="edsr",
            loss_name="pixel",
            look_levels=(4,),
            online_noise=True,
            channels=16,
            blocks=4,
            selection_every=500,
            device="cuda",
            use_amp=True,
        )
    assert optimizer_steps == 18
