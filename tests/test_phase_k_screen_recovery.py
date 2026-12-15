import pytest

from scripts.phase_k_screen_recovery import ExactDuplicateFilter


FIELDS = ("method_id", "seed", "cohort", "group_id", "psnr_db")


def test_exact_duplicate_filter_keeps_first_identical_row():
    deduplicator = ExactDuplicateFilter(FIELDS)
    row = {"method_id": "K-A0", "seed": "1", "cohort": "screen_a", "group_id": "10", "psnr_db": "30.5"}

    assert deduplicator.accept(row) is True
    assert deduplicator.accept(dict(row)) is False
    assert deduplicator.input_rows == 2
    assert deduplicator.multiplicity_histogram() == {"2": 1}


def test_exact_duplicate_filter_rejects_metric_conflicts():
    deduplicator = ExactDuplicateFilter(FIELDS)
    first = {"method_id": "K-A0", "seed": "1", "cohort": "screen_a", "group_id": "10", "psnr_db": "30.5"}
    conflicting = {**first, "psnr_db": "30.6"}

    assert deduplicator.accept(first) is True
    with pytest.raises(ValueError, match="指标字段不完全一致"):
        deduplicator.accept(conflicting)
