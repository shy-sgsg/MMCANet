from __future__ import annotations

import csv

import numpy as np
import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import LOOKS_LEVELS
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import train_model


def test_training_log_records_weighted_losses_and_component_gradient_norms(tmp_path):
    train_bank = np.linspace(0.02, 0.98, 2 * 16 * 16, dtype=np.float32).reshape(2, 1, 16, 16)
    fixed_noise = np.ones((2, len(LOOKS_LEVELS), 1, 8, 8), dtype=np.float32)
    run = train_model(
        run_dir=tmp_path / "loss_diagnostics",
        train_bank=train_bank,
        train_group_ids=(101, 102),
        selection_bank=train_bank.copy(),
        selection_fixed_noise=fixed_noise,
        train_fixed_noise=fixed_noise,
        seed=314159,
        updates=2,
        batch_size=2,
        model_name="edsr",
        loss_name="pixel_edge_bright_radiometric",
        loss_weights={"edge": 0.1, "bright": 0.2, "radiometric": 0.1},
        look_levels=(1,),
        online_noise=False,
        channels=8,
        blocks=1,
        selection_every=1,
        device="cpu",
        use_amp=False,
        warmup_updates=1,
        schedule_horizon_updates=2,
        gradient_diagnostic_steps=(1,),
    )

    with (tmp_path / "loss_diagnostics" / "train_log.csv").open(newline="", encoding="utf-8") as stream:
        first = next(csv.DictReader(stream))

    expected_columns = {
        "weighted_pixel", "weighted_edge", "weighted_bright", "weighted_radiometric",
        "grad_norm_pixel", "grad_norm_edge", "grad_norm_bright", "grad_norm_radiometric",
        "weighted_grad_norm_pixel", "weighted_grad_norm_edge", "weighted_grad_norm_bright", "weighted_grad_norm_radiometric",
    }
    assert expected_columns <= first.keys()
    for name, weight in {"pixel": 1.0, "edge": 0.1, "bright": 0.2, "radiometric": 0.1}.items():
        assert float(first[f"weighted_{name}"]) == pytest.approx(float(first[name]) * weight, rel=1e-5)
        assert float(first[f"grad_norm_{name}"]) > 0.0
        assert float(first[f"weighted_grad_norm_{name}"]) == pytest.approx(float(first[f"grad_norm_{name}"]) * weight, rel=1e-5)
    assert run["test_set_accessed"] is False
    assert run["test_set_used"] is False
