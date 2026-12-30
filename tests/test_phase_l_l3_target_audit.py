from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.phase_l_l3_target_audit import build_l3_target_banks, summarize_target_errors


def test_l3_target_audit_matches_six_screen_targets_and_reports_bias():
    generator = torch.Generator(device="cpu").manual_seed(77)
    clean = 0.1 + 0.8 * torch.rand((2, 1, 24, 24), generator=generator)
    reference_scene = clean.unsqueeze(1).expand(-1, 8, -1, -1, -1).clone()
    noise = 0.01 * torch.randn(reference_scene.shape, generator=generator)
    references = (reference_scene + noise).clamp_min(0.0)
    train = {
        "group_ids": np.asarray([1_000_000_000, 1_000_000_001], dtype=np.int64),
        "clean_hr": clean.numpy(),
        "noisy_reference_hr": references.numpy(),
        "reference_hr_clean": reference_scene.numpy(),
    }

    banks = build_l3_target_banks(train, looks=4)
    rows, summary = summarize_target_errors(train["group_ids"], train["clean_hr"], banks)

    assert list(banks) == [
        "L3-A-single", "L3-B-equal", "L3-C-median", "L3-D-rrns", "L3-E-rrns-mask", "L3-F-oracle"
    ]
    assert banks["L3-A-single"]["target_bank"].shape == (2, 1, 1, 24, 24)
    assert np.allclose(banks["L3-B-equal"]["target"], references.mean(dim=1).numpy())
    assert np.allclose(banks["L3-C-median"]["target"], torch.nanmedian(references, dim=1).values.numpy())
    assert np.allclose(banks["L3-F-oracle"]["target"], references.mean(dim=1).numpy(), atol=1e-6)
    assert banks["L3-F-oracle"]["inference_available"] is False
    assert len(rows) == 12
    rrns = summary["L3-D-rrns"]
    assert rrns["pooled_all_pixel_target_mse"] == pytest.approx(
        rrns["pooled_all_pixel_error_variance"] + rrns["pooled_all_pixel_signed_bias"] ** 2,
        abs=1e-8,
    )
    assert summary["L3-E-rrns-mask"]["mean_loss_mask_fraction"] >= 0.0
