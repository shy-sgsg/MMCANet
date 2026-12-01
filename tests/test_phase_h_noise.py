import csv

import numpy as np
import pytest
import torch


def test_h4_sample_uses_new_group_and_noise_namespace_with_shared_hr():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_noise import make_h4_sample
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import make_phase_h_sample

    l1 = make_h4_sample(300000, 1)
    l4 = make_h4_sample(300000, 4)
    h1 = make_phase_h_sample(200000, 4)

    assert l1["role"] == "h4_train"
    assert l1["generator_version"] == "phase_h_noise_adaptation_v1"
    assert l1["scene_seed"] != h1["scene_seed"]
    assert np.array_equal(l1["reference"], l4["reference"])
    assert np.array_equal(l1["clean_lr"], l4["clean_lr"])
    assert not np.array_equal(l1["speckle"], l4["speckle"])
    assert np.array_equal(l1["observation"], (l1["clean_lr"] * l1["speckle"]).astype(np.float32))
    with pytest.raises(ValueError):
        make_h4_sample(200640, 4)


def test_h4_materialized_tensor_order_is_reference_then_observation():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_noise import _materialize, _tensors

    samples = _materialize([300512], [1, 4])
    reference, observation = _tensors(samples, [300512], [4])

    assert torch.equal(reference[0, 0], torch.from_numpy(samples[(300512, 4)]["reference"]))
    assert torch.equal(observation[0, 0], torch.from_numpy(samples[(300512, 4)]["observation"]))


def test_h4_manifests_fingerprint_input_and_mask_separately(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_noise import _materialize, _write_manifests

    samples = _materialize([300000], [1, 4])
    result = _write_manifests(tmp_path, "h4_train", [300000], [1, 4], samples)

    with (tmp_path / result["input_path"]).open(encoding="utf-8-sig", newline="") as stream:
        input_rows = list(csv.DictReader(stream))
    with (tmp_path / result["mask_path"]).open(encoding="utf-8-sig", newline="") as stream:
        mask_rows = list(csv.DictReader(stream))
    assert len(input_rows) == len(mask_rows) == 2
    assert {row["looks"] for row in input_rows} == {"1", "4"}
    assert all(len(row["observation_sha256"]) == 64 for row in input_rows)
    assert all(len(row["high_intensity_roi_sha256"]) == 64 for row in mask_rows)


def test_h4_two_way_statistics_use_complete_paired_seed_group_matrix():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_noise import _statistics

    rows = []
    for regime, offset in (("L4_only", 0.0), ("mixed_equal", 0.1), ("L1_only", 0.2)):
        for seed_index, seed in enumerate((11, 12, 13)):
            for group in range(4):
                for looks in ((1,) if regime == "L1_only" else (1, 4)):
                    rows.append({
                        "regime": regime, "method": "EDSR_joint", "seed": str(seed),
                        "group_id": str(300640 + group), "scene_type": "piecewise_regions",
                        "looks": str(looks), "psnr_db": str(20.0 + offset + seed_index * 0.01 + group * 0.001),
                        "rmse": "0.1", "mae": "0.1",
                        "ssim": "0.5", "edge_correlation": "0.4", "edge_strength_ratio": "1.0",
                        "flat_region_mae": "0.1", "background_mae": "0.1",
                        "bright_point_absolute_mean_bias": "0.1", "bright_point_pixel_mae": "0.1",
                        "bright_point_signed_mean_bias": "0.0", "prediction_clipped_fraction": "0.0",
                    })
    protocol = {
        "training": {"seeds": [11, 12, 13]},
        "groups": {"evaluation": {"group_ids_half_open": [300640, 300644]}},
        "decision_rules": {
            "guardrails": {
                "ssim": {"endpoint": "ci95_lower", "min": -0.005},
                "edge_correlation": {"endpoint": "ci95_lower", "min": -0.02},
                "edge_strength_absolute_ratio_deviation": {"endpoint": "ci95_upper", "max": 0.05},
                "flat_region_mae": {"endpoint": "ci95_upper", "max": 0.005},
                "background_mae": {"endpoint": "ci95_upper", "max": 0.005},
                "bright_point_absolute_mean_bias": {"endpoint": "ci95_upper", "max": 0.01},
                "bright_point_pixel_mae": {"endpoint": "ci95_upper", "max": 0.01},
            },
            "l1_gain_mean_min_db": 0.05,
            "l1_gain_ci95_lower_gt_db": 0.0,
            "l4_retention_ci95_lower_gt_db": -0.05,
            "seed": 20261224,
            "resamples": 100,
        },
    }
    result = _statistics(rows, protocol)
    assert result["comparisons"]["D_minus_A_L1"]["psnr_db"]["mean_difference"] == pytest.approx(0.1)
    assert result["decisions"]["training_noise_mismatch_supported"]
    assert result["decisions"]["mixed_training_l1_gain_supported"]
    assert result["decisions"]["mixed_training_l4_retention_supported"]
