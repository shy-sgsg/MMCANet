import pytest


def _rows():
    rows = []
    for seed in (11, 12, 13):
        for group in range(200640, 200645):
            for looks in (1, 4):
                for method, offset in (("EDSR_joint", 0.0), ("M2_single_path", -0.05), ("M3_multiscale", 0.1)):
                    rows.append(
                        {
                            "seed": seed,
                            "group_id": group,
                            "looks": looks,
                            "method": method,
                            "scene_type": "piecewise_regions",
                            "psnr_db": 20.0 + offset,
                            "rmse": 0.1 - offset / 100,
                            "mae": 0.05,
                            "ssim": 0.9,
                            "edge_correlation": 0.8,
                            "edge_strength_ratio": 1.0,
                            "flat_region_mae": 0.03,
                            "background_mae": 0.04,
                            "bright_point_signed_mean_bias": offset / 100,
                            "bright_point_absolute_mean_bias": abs(offset / 100),
                            "bright_point_pixel_mae": 0.06,
                            "prediction_clipped_fraction": 0.0,
                        }
                    )
    return rows


def test_phase_h_statistics_reports_seed_group_and_scene_summaries():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_statistics import summarize_h1

    result = summarize_h1(
        _rows(),
        seeds=[11, 12, 13],
        group_ids=list(range(200640, 200645)),
        looks_levels=[4, 1],
        scene_by_group={group: "piecewise_regions" for group in range(200640, 200645)},
        bootstrap_seed=14,
        bootstrap_resamples=200,
    )

    main = result["gate_metrics"]["M3_minus_EDSR_psnr_db"]
    assert main["mean_difference"] == pytest.approx(0.1)
    assert main["ci95_lower"] == pytest.approx(0.1)
    assert main["group_only_ci95_lower"] == pytest.approx(0.1)
    assert main["seed_only_ci95_upper"] == pytest.approx(0.1)
    assert len(result["seed_level_summary"]) == 3 * 3 * 2 * 12
    assert len(result["leave_one_seed_out"]) == 2 * 2 * 3
    assert any(row["scene_type"] == "piecewise_regions" for row in result["scene_category_summary"])


def test_phase_h_statistics_fails_closed_on_missing_seed_group_pair():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_statistics import summarize_h1

    rows = _rows()
    rows.pop()
    with pytest.raises(ValueError, match="seed/group"):
        summarize_h1(
            rows,
            seeds=[11, 12, 13],
            group_ids=list(range(200640, 200645)),
            looks_levels=[4, 1],
            scene_by_group={group: "piecewise_regions" for group in range(200640, 200645)},
            bootstrap_seed=14,
            bootstrap_resamples=200,
        )
