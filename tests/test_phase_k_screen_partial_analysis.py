from scripts.phase_k_screen_partial_analysis import _edge_pair_coverage


def test_edge_pair_coverage_counts_only_both_defined_pairs_and_complete_groups():
    rows = []
    for seed in (1, 2):
        for group_id, value in ((10, "0.1"), (20, "")):
            rows.extend(
                [
                    {"cohort": "screen_a", "method_id": "K-A1", "seed": str(seed), "group_id": str(group_id), "edge_amplitude_mae": value},
                    {"cohort": "screen_a", "method_id": "K-A3-C2", "seed": str(seed), "group_id": str(group_id), "edge_amplitude_mae": value},
                ]
            )

    result = _edge_pair_coverage(
        rows, cohort="screen_a", baseline_method="K-A1", candidate_method="K-A3-C2"
    )

    assert result["paired_seed_group_rows"] == 4
    assert result["both_finite"] == 2
    assert result["both_undefined"] == 2
    assert result["baseline_only_finite"] == 0
    assert result["candidate_only_finite"] == 0
    assert result["complete_groups_across_all_seeds"] == 1


def test_edge_pair_coverage_keeps_one_sided_missingness_visible():
    rows = [
        {"cohort": "screen_b", "method_id": "K-A1", "seed": "1", "group_id": "30", "edge_amplitude_mae": "0.1"},
        {"cohort": "screen_b", "method_id": "K-A3-C2", "seed": "1", "group_id": "30", "edge_amplitude_mae": ""},
    ]

    result = _edge_pair_coverage(
        rows, cohort="screen_b", baseline_method="K-A1", candidate_method="K-A3-C2"
    )

    assert result["baseline_only_finite"] == 1
    assert result["candidate_only_finite"] == 0
    assert result["both_undefined"] == 0
