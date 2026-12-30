from __future__ import annotations

import pytest
import torch

from scripts.phase_l_models import build_dn_sr_stages, build_phase_l_model


@pytest.mark.parametrize(
    "architecture",
    ("Direct-HR", "EDSR-Joint", "DN→SR"),
)
def test_phase_l_model_architectures_return_two_times_hr(architecture):
    model = build_phase_l_model(architecture, features=8, blocks=1).cpu().eval()
    inputs = torch.full((1, 1, 16, 16), 0.25, dtype=torch.float32)

    with torch.inference_mode():
        output = model(inputs)

    prediction = output.prediction if hasattr(output, "prediction") else output
    assert tuple(prediction.shape) == (1, 1, 32, 32)
    assert torch.isfinite(prediction).all().item()


def test_dn_sr_stages_have_explicit_lr_denoising_and_hr_super_resolution_shapes():
    denoiser, super_resolver = build_dn_sr_stages(features=8, blocks=1)
    low_resolution = torch.full((1, 1, 16, 16), 0.25, dtype=torch.float32)

    with torch.inference_mode():
        denoised = denoiser(low_resolution)
        high_resolution = super_resolver(denoised)

    assert tuple(denoised.shape) == (1, 1, 16, 16)
    assert tuple(high_resolution.shape) == (1, 1, 32, 32)
