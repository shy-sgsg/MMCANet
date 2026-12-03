import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap


def test_paired_group_bootstrap_uses_group_level_differences():
    result = paired_group_bootstrap([1.0, 2.0, 3.0], [3.0, 4.0, 5.0], seed=17, resamples=500)

    assert result["mean_delta"] == pytest.approx(2.0)
    assert result["ci95_low"] == pytest.approx(2.0)
    assert result["ci95_high"] == pytest.approx(2.0)
    assert result["n_groups"] == 3


@pytest.mark.parametrize(
    "baseline,candidate",
    [([1.0, float("nan")], [1.0, 2.0]), ([1.0], [1.0, 2.0]), ([], [])],
)
def test_paired_group_bootstrap_rejects_invalid_pairs(baseline, candidate):
    with pytest.raises(ValueError):
        paired_group_bootstrap(baseline, candidate, seed=17, resamples=100)
