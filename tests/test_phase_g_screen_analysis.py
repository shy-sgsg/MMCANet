import pytest

from experiments.phase_g_sar_jdsr_20261201.screen_analysis import compare_screen_pairs


def test_screen_pair_analysis_reports_group_bootstrap_for_both_directions():
    rows = []
    for group_id in range(4):
        for method, value in (("M3", 1.1 + group_id * 0.01), ("Cascade", 1.0 + group_id * 0.01)):
            rows.append(
                {"role": "screen", "group_id": group_id, "looks": 4, "method": method, "psnr_db": value}
            )

    result = compare_screen_pairs(
        rows,
        expected_group_ids=(0, 1, 2, 3),
        pairs=(("M3", "Cascade"),),
        looks=(4,),
        seed=7,
        resamples=200,
    )

    assert result[0]["mean_difference"] == pytest.approx(0.1)
    assert result[0]["ci95_lower"] == pytest.approx(0.1)
    assert result[0]["ci95_upper"] == pytest.approx(0.1)
    assert result[0]["groups"] == 4


def test_screen_pair_analysis_rejects_missing_groups_and_non_screen_roles():
    incomplete = [
        {"role": "screen", "group_id": 0, "looks": 4, "method": "M3", "psnr_db": 1.0},
        {"role": "screen", "group_id": 0, "looks": 4, "method": "Cascade", "psnr_db": 1.0},
    ]
    with pytest.raises(ValueError, match="group set"):
        compare_screen_pairs(
            incomplete,
            expected_group_ids=(0, 1),
            pairs=(("M3", "Cascade"),),
            looks=(4,),
            resamples=20,
        )

    selection_rows = [
        {"role": "selection", "group_id": group_id, "looks": 4, "method": method, "psnr_db": 1.0}
        for group_id in (0, 1)
        for method in ("M3", "Cascade")
    ]
    with pytest.raises(ValueError, match="role"):
        compare_screen_pairs(
            selection_rows,
            expected_group_ids=(0, 1),
            pairs=(("M3", "Cascade"),),
            looks=(4,),
            resamples=20,
        )
