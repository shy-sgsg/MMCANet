from __future__ import annotations

import math

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import learning_rate_multiplier


def test_short_diagnostic_can_keep_the_original_full_run_lr_horizon():
    learning_rate = 3e-4
    warmup_updates = 500
    horizon = 20000
    assert learning_rate_multiplier(0, learning_rate, warmup_updates, horizon) == pytest.approx(1 / warmup_updates)
    assert learning_rate_multiplier(499, learning_rate, warmup_updates, horizon) == pytest.approx(1.0)
    assert learning_rate_multiplier(500, learning_rate, warmup_updates, horizon) == pytest.approx(1.0)

    scheduler_step = 4106
    progress = (scheduler_step - warmup_updates) / (horizon - warmup_updates)
    expected = (1e-6 / learning_rate) + (1.0 - 1e-6 / learning_rate) * 0.5 * (1.0 + math.cos(math.pi * progress))
    assert learning_rate_multiplier(scheduler_step, learning_rate, warmup_updates, horizon) == pytest.approx(expected)


def test_learning_rate_multiplier_rejects_invalid_schedule_contract():
    with pytest.raises(ValueError, match="schedule"):
        learning_rate_multiplier(0, learning_rate=0.0, warmup_updates=500, schedule_horizon_updates=20000)
