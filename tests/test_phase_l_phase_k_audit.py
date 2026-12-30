from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_l_phase_k_audit import paired_group_bootstrap


def test_independent_bootstrap_reports_central_90_interval_and_one_sided_95_lower_bound():
    differences = np.asarray([[1.0, 3.0]], dtype=np.float64)

    result = paired_group_bootstrap(
        differences,
        n_boot=1000,
        seed=17,
        alpha=0.05,
    )

    assert result["point_estimate"] == 2.0
    assert result["lower"] == 1.0
    assert result["upper"] == 3.0
    assert result["two_sided_interval_level"] == 0.90
    assert result["one_sided_lower_bound_level"] == 0.95


@pytest.mark.parametrize(
    "bad_values",
    [
        np.asarray([1.0, 2.0]),
        np.asarray([[1.0, np.nan]]),
        np.empty((0, 2)),
    ],
)
def test_independent_bootstrap_rejects_invalid_paired_matrices(bad_values):
    with pytest.raises(ValueError):
        paired_group_bootstrap(bad_values, n_boot=1000, seed=0)


def test_recovery_audit_confirms_only_exact_duplicate_rows_were_removed(tmp_path):
    import gzip

    from scripts.phase_l_phase_k_audit import verify_lossless_dedup

    header = "method_id,seed,cohort,group_id,psnr_db\n"
    first = "K-B1,11,screen_a,720000001,30.0\n"
    second = "K-B1,11,screen_a,720000002,31.0\n"
    canonical = tmp_path / "canonical.csv.gz"
    failed = tmp_path / "failed.csv.gz"
    with gzip.open(canonical, "wt", encoding="utf-8", newline="") as stream:
        stream.write(header + first + second)
    with gzip.open(failed, "wt", encoding="utf-8", newline="") as stream:
        stream.write(header + first + first + second)

    result = verify_lossless_dedup(
        canonical,
        failed,
        expected_raw_rows=3,
        expected_unique_rows=2,
        expected_histogram={"1": 1, "2": 1},
    )

    assert result["raw_row_count"] == 3
    assert result["unique_row_count"] == 2
    assert result["all_repeated_rows_exact"] is True


def test_recovery_audit_rejects_nonidentical_rows_sharing_one_identity_key(tmp_path):
    import gzip

    from scripts.phase_l_phase_k_audit import verify_lossless_dedup

    header = "method_id,seed,cohort,group_id,psnr_db\n"
    canonical = tmp_path / "canonical.csv.gz"
    failed = tmp_path / "failed.csv.gz"
    with gzip.open(canonical, "wt", encoding="utf-8", newline="") as stream:
        stream.write(header + "K-B1,11,screen_a,720000001,30.0\n")
    with gzip.open(failed, "wt", encoding="utf-8", newline="") as stream:
        stream.write(
            header
            + "K-B1,11,screen_a,720000001,30.0\n"
            + "K-B1,11,screen_a,720000001,30.1\n"
        )

    with pytest.raises(ValueError, match="重复身份键"):
        verify_lossless_dedup(canonical, failed)
