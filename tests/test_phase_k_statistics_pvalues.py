from __future__ import annotations

import numpy as np

from scripts.phase_k_statistics import paired_group_bootstrap


def test_one_sided_bootstrap_p_value_uses_null_centered_tail_for_skewed_data():
    # 对 [0, 0, 10]，重抽样均值偏斜；H0 下观测均值右尾概率约为 7/27。
    result = paired_group_bootstrap(
        np.array([[0.0, 0.0, 10.0]]), n_boot=50_000, seed=19, null_value=0.0,
    )
    assert 0.22 < result["p_one_sided_improvement"] < 0.30


def test_one_sided_bootstrap_p_value_respects_nonzero_null():
    positive = paired_group_bootstrap(
        np.full((2, 8), 0.2), n_boot=1000, seed=5, null_value=0.1,
    )
    negative = paired_group_bootstrap(
        np.full((2, 8), 0.0), n_boot=1000, seed=5, null_value=0.1,
    )
    assert positive["p_one_sided_improvement"] < 0.01
    assert negative["p_one_sided_improvement"] > 0.99
