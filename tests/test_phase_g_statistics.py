import pytest


def test_group_bootstrap_uses_paired_groups_and_reports_ci():
    from experiments.phase_g_sar_jdsr_20261201.statistics import paired_group_bootstrap

    rows = []
    for group, baseline, candidate in zip((11, 12, 13, 14), (1.0, 3.0, 2.0, 4.0), (2.0, 4.0, 3.0, 5.0)):
        rows.extend(
            [
                {"group_id": group, "method": "baseline", "looks": 4, "psnr_db": baseline},
                {"group_id": group, "method": "candidate", "looks": 4, "psnr_db": candidate},
            ]
        )
    result = paired_group_bootstrap(
        rows,
        method_a="candidate",
        method_b="baseline",
        metric="psnr_db",
        looks=4,
        expected_group_ids=(11, 12, 13, 14),
        seed=7,
        resamples=200,
    )
    assert result["mean_difference"] == pytest.approx(1.0)
    assert result["median_difference"] == pytest.approx(1.0)
    assert result["ci95_lower"] == pytest.approx(1.0)
    assert result["ci95_upper"] == pytest.approx(1.0)
    assert result["positive_fraction"] == 1.0


def test_group_bootstrap_fails_closed_on_missing_duplicate_or_invalid_values():
    from experiments.phase_g_sar_jdsr_20261201.statistics import paired_group_bootstrap

    rows = [
        {"group_id": 11, "method": "baseline", "looks": 4, "psnr_db": 1.0},
        {"group_id": 11, "method": "candidate", "looks": 4, "psnr_db": 2.0},
    ]
    with pytest.raises(ValueError, match="group set"):
        paired_group_bootstrap(
            rows,
            method_a="candidate",
            method_b="baseline",
            metric="psnr_db",
            looks=4,
            expected_group_ids=(11, 12),
        )
    duplicate_rows = rows + [rows[0]]
    with pytest.raises(ValueError, match="duplicate"):
        paired_group_bootstrap(
            duplicate_rows,
            method_a="candidate",
            method_b="baseline",
            metric="psnr_db",
            looks=4,
            expected_group_ids=(11,),
        )
    invalid_rows = [dict(row, psnr_db=float("nan")) for row in rows]
    with pytest.raises(ValueError, match="finite"):
        paired_group_bootstrap(
            invalid_rows,
            method_a="candidate",
            method_b="baseline",
            metric="psnr_db",
            looks=4,
            expected_group_ids=(11,),
        )


def test_seed_group_bootstrap_resamples_model_seeds_and_source_groups_as_separate_units():
    from experiments.phase_g_sar_jdsr_20261201.statistics import paired_seed_group_bootstrap

    rows = []
    for seed in (1, 2, 3):
        for group, baseline, candidate in zip((11, 12, 13, 14), (1.0, 3.0, 2.0, 4.0), (2.0, 4.0, 3.0, 5.0)):
            rows.extend(
                [
                    {"group_id": group, "seed": seed, "method": "baseline", "looks": 4, "psnr_db": baseline},
                    {"group_id": group, "seed": seed, "method": "candidate", "looks": 4, "psnr_db": candidate},
                ]
            )

    result = paired_seed_group_bootstrap(
        rows,
        method_a="candidate",
        method_b="baseline",
        metric="psnr_db",
        looks=4,
        expected_seeds=(1, 2, 3),
        expected_group_ids=(11, 12, 13, 14),
        seed=7,
        resamples=200,
    )
    assert result["mean_difference"] == pytest.approx(1.0)
    assert result["ci95_lower"] == pytest.approx(1.0)
    assert result["ci95_upper"] == pytest.approx(1.0)
    assert [row["mean_difference"] for row in result["per_seed"]] == [1.0, 1.0, 1.0]


def test_seed_group_bootstrap_fails_closed_on_missing_seed_group_pair():
    from experiments.phase_g_sar_jdsr_20261201.statistics import paired_seed_group_bootstrap

    rows = [
        {"group_id": group, "seed": 1, "method": method, "looks": 4, "psnr_db": value}
        for group in (11, 12)
        for method, value in (("baseline", 1.0), ("candidate", 2.0))
    ]
    with pytest.raises(ValueError, match="seed/group set"):
        paired_seed_group_bootstrap(
            rows,
            method_a="candidate",
            method_b="baseline",
            metric="psnr_db",
            looks=4,
            expected_seeds=(1, 2),
            expected_group_ids=(11, 12),
            resamples=10,
        )
