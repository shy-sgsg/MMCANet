from __future__ import annotations

import torch
from torch import nn

from scripts.phase_l_gradient_variance import measure_gradient_draw_variance


def test_reference_draw_gradient_variance_is_zero_for_fixed_targets_and_positive_for_m1_draws():
    model = nn.Conv2d(1, 1, kernel_size=1, bias=False)
    inputs = torch.ones((2, 1, 2, 2), dtype=torch.float32)
    references = torch.zeros((2, 2, 1, 2, 2), dtype=torch.float32)
    references[:, 1] = 1.0

    fixed = measure_gradient_draw_variance(
        model,
        inputs,
        references,
        reference_count=2,
        target_strategy="fixed_reference_mean",
        repeats=16,
        seed=7,
        device="cpu",
    )
    single_draw = measure_gradient_draw_variance(
        model,
        inputs,
        references,
        reference_count=1,
        target_strategy="dynamic_reference_mean",
        repeats=32,
        seed=7,
        device="cpu",
    )

    assert fixed["gradient_covariance_trace"] < 1e-8
    assert single_draw["gradient_covariance_trace"] > 0.1
