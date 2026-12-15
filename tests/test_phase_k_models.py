from __future__ import annotations

import pytest
import torch

from scripts.phase_k_models import build_phase_k_model, parameter_counts


def test_csd_output_is_nonnegative_and_uses_phase_sum_constraints():
    model = build_phase_k_model("csd_jdsr", features=16, blocks=2)
    output = model(torch.rand(2, 1, 64, 64))

    assert output.prediction.shape == (2, 1, 128, 128)
    assert output.coarse.shape == (2, 1, 64, 64)
    assert output.proportions.shape == (2, 4, 64, 64)
    assert torch.isfinite(output.prediction).all()
    assert bool((output.prediction >= 0).all())
    assert torch.allclose(output.proportions.sum(dim=1), torch.ones(2, 64, 64), atol=1e-6)
    hr_blocks = torch.stack(
        (
            output.prediction[..., 0::2, 0::2], output.prediction[..., 0::2, 1::2],
            output.prediction[..., 1::2, 0::2], output.prediction[..., 1::2, 1::2],
        ), dim=1
    )
    assert torch.allclose(hr_blocks.mean(dim=1), output.coarse, atol=1e-6)


def test_capacity_matched_direct_model_stays_within_five_percent_of_csd():
    direct = build_phase_k_model("direct_hr", features=32, blocks=8)
    csd = build_phase_k_model("csd_jdsr", features=32, blocks=8)

    direct_total, direct_trainable = parameter_counts(direct)
    csd_total, csd_trainable = parameter_counts(csd)
    assert direct_total == direct_trainable
    assert csd_total == csd_trainable
    assert abs(direct_total - csd_total) / max(direct_total, csd_total) <= 0.05
    assert 150_000 <= csd_total <= 500_000


def test_phase_k_model_rejects_wrong_input_contract():
    model = build_phase_k_model("csd_jdsr", features=8, blocks=1)
    with pytest.raises(ValueError, match=r"\[B,1,H,W\]"):
        model(torch.rand(1, 3, 64, 64))
    with pytest.raises(ValueError, match="finite"):
        model(torch.full((1, 1, 64, 64), float("nan")))
    with pytest.raises(ValueError, match="偶数"):
        model(torch.rand(1, 1, 63, 64))


def test_baseline_adapter_and_cascade_share_the_same_output_contract():
    edsr = build_phase_k_model("edsr_joint", features=8, blocks=1)
    cascade = build_phase_k_model("dn_sr_cascade", features=8, blocks=1)
    image = torch.rand(1, 1, 16, 16)

    assert edsr(image).prediction.shape == (1, 1, 32, 32)
    assert cascade(image).prediction.shape == (1, 1, 32, 32)


def test_convolution_macs_match_hand_calculated_direct_model():
    from scripts.phase_k_models import estimate_convolution_macs

    model = build_phase_k_model("direct_hr", features=4, blocks=1)
    result = estimate_convolution_macs(model, input_shape=(1, 1, 8, 8))

    assert result["convolution_macs"] == 39_168
    assert result["input_shape"] == [1, 1, 8, 8]
    assert result["coverage"] == "all Conv2d operations"
