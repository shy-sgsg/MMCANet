import numpy as np
import torch
import csv
from pathlib import Path
import pytest
import experiments.phase_f5_optical_utility as f5_module

from experiments.phase_f5_optical_utility import (
    _paired_differences,
    bicubic_upsample,
    bootstrap_group_summary,
    evaluate_f5_gate,
    fixed_group_permutation,
    shift_zero_lr,
)


def test_fixed_group_permutation_is_reproducible_and_has_no_fixed_points():
    groups = [f"roi{index}" for index in range(20)]

    first = fixed_group_permutation(groups, seed=20261130)
    second = fixed_group_permutation(list(reversed(groups)), seed=20261130)

    assert first == second
    assert set(first) == set(groups)
    assert set(first.values()) == set(groups)
    assert all(group != donor for group, donor in first.items())


def test_shift_zero_lr_moves_pixels_and_fills_boundaries_with_zero():
    image = np.arange(12, dtype=np.float32).reshape(1, 3, 4)

    shifted = shift_zero_lr(image, dy=0, dx=1)

    np.testing.assert_array_equal(shifted[:, :, 0], 0.0)
    np.testing.assert_array_equal(shifted[:, :, 1:], image[:, :, :-1])


def test_bicubic_reference_has_fixed_double_size_and_normalized_domain():
    sar_lr = torch.linspace(0.0, 1.0, 2 * 8 * 8).reshape(1, 2, 8, 8)

    prediction = bicubic_upsample(sar_lr)

    assert prediction.shape == (1, 2, 16, 16)
    assert float(prediction.min()) >= 0.0
    assert float(prediction.max()) <= 1.0


def test_bootstrap_group_summary_is_paired_group_level_and_seeded():
    values = np.array([1.0, 2.0, 3.0, 4.0])

    first = bootstrap_group_summary(values, iterations=2000, seed=20261201)
    second = bootstrap_group_summary(values, iterations=2000, seed=20261201)

    assert first == second
    assert first["groups"] == 4
    assert first["mean"] == 2.5
    assert first["median"] == 2.5
    assert first["positive_fraction"] == 1.0
    assert first["ci95_lower"] < first["mean"] < first["ci95_upper"]


def test_f5_primary_gate_runs_without_optional_m0_and_passes_fixed_positive_case():
    groups = [f"roi{index:03}" for index in range(160)]
    common = {
        "rmse": 0.1,
        "mae": 0.1,
        "ssim": 0.8,
        "epi_corr": 0.6,
        "edge_strength_ratio": 1.0,
        "bright_mean_ratio": 1.0,
        "bright_mean_absolute_error": 0.1,
        "background_mae": 0.1,
        "lr_projection_mae": 0.1,
        "saturation_fraction": 0.02,
    }
    psnr = {
        "M1": 20.0,
        "M2_matched": 20.10,
        "M2_permuted": 20.05,
        "M2_missing": 20.02,
        "M2_shift_horizontal": 20.03,
        "M2_shift_vertical": 20.03,
    }
    groups_by_condition = {
        condition: [
            {
                "source_group_id": group,
                "sample_count": 1,
                "psnr_db": score,
                **common,
            }
            for group in groups
        ]
        for condition, score in psnr.items()
    }

    _, summaries = _paired_differences(groups_by_condition)
    gate = evaluate_f5_gate(groups_by_condition, summaries)

    assert gate["状态"] == "OPTICAL_UTILITY_SCREEN_PASS"
    assert gate["全部通过"] is True


def test_f5_rejects_checkpoint_that_is_not_best_pt():
    validator = getattr(f5_module, "_validate_checkpoint_selection", None)
    assert callable(validator), "F5必须提供最佳checkpoint选择校验"
    with pytest.raises(ValueError, match="best.pt"):
        validator(Path("epoch_010.pt"), {"epoch": 10, "best_epoch": 10})


def test_f5_rejects_checkpoint_epoch_that_is_not_selected_best_epoch():
    validator = getattr(f5_module, "_validate_checkpoint_selection", None)
    assert callable(validator), "F5必须提供最佳checkpoint选择校验"
    with pytest.raises(ValueError, match="best_epoch"):
        validator(Path("best.pt"), {"epoch": 10, "best_epoch": 9})


def test_f5_loader_uses_frozen_final_screen_evaluation_role(tmp_path):
    from experiments.phase_f5_optical_utility import _load_and_validate_f4_rows

    manifest = tmp_path / "固定输入清单.csv"
    rows = []
    for index in range(1000):
        rows.append({"split": "train", "development_role": "", "sample_id": f"train-{index}", "source_group_id": f"train-group-{index // 4}"})
    for index in range(40):
        rows.append({"split": "development", "development_role": "checkpoint_selection", "sample_id": f"selection-{index}", "source_group_id": f"selection-group-{index}"})
    for index in range(160):
        rows.append({"split": "development", "development_role": "final_screen_evaluation", "sample_id": f"screen-{index}", "source_group_id": f"screen-group-{index}"})
    with manifest.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    screen, summary = _load_and_validate_f4_rows(manifest)

    assert len(screen) == 160
    assert summary["screen_evaluation_groups"] == 160
    assert {row["development_role"] for row in screen} == {"final_screen_evaluation"}
