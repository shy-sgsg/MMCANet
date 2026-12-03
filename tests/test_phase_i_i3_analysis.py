from experiments.phase_i_structure_speckle_20261202_code.phase_i_i3_analysis import _bootstrap_pair


def test_i3_bootstrap_pairs_same_base_groups_across_conditions():
    values = {}
    for group_id, delta in ((1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)):
        values[("N2", "not_applicable", 1, group_id)] = {"psnr_db": 20.0}
        values[("N3", "correct", 1, group_id)] = {"psnr_db": 20.0 + delta}
    result = _bootstrap_pair(values, "N3", "correct", "N2", "not_applicable", 1, "psnr_db", seed=4, resamples=1000)
    assert result["n_groups"] == 4
    assert result["mean_delta"] == 2.5
    assert result["ci95_low"] >= 1.0
    assert result["ci95_high"] <= 4.0


def test_i3_bootstrap_drops_unpaired_missing_metric_groups():
    values = {
        ("N2", "not_applicable", 4, 1): {"edge_amplitude_mae": 0.2},
        ("N3", "correct", 4, 1): {"edge_amplitude_mae": 0.1},
        ("N2", "not_applicable", 4, 2): {"edge_amplitude_mae": None},
        ("N3", "correct", 4, 2): {"edge_amplitude_mae": 0.5},
    }
    result = _bootstrap_pair(values, "N3", "correct", "N2", "not_applicable", 4, "edge_amplitude_mae", seed=9, resamples=1000)
    assert result["n_groups"] == 1
    assert result["mean_delta"] == -0.1
