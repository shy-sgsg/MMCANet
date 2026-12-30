from __future__ import annotations

import csv

import pytest

from scripts.phase_l_screen_writer import PhaseLScreenWriter


FIELDS = ("method_id", "seed", "cohort", "group_id", "psnr_db")


def _row(group_id: int, value: float) -> dict[str, object]:
    return {
        "method_id": "L1-A",
        "seed": 11,
        "cohort": "development",
        "group_id": group_id,
        "psnr_db": value,
    }


def test_screen_writer_writes_each_batch_once_and_closes_complete_file(tmp_path):
    destination = tmp_path / "screen.csv"
    expected = {
        ("L1-A", 11, "development", 720_000_001),
        ("L1-A", 11, "development", 720_000_002),
        ("L1-A", 11, "development", 720_000_003),
    }
    writer = PhaseLScreenWriter(destination, FIELDS, expected)
    writer.append_batch([_row(720_000_001, 30.0), _row(720_000_002, 31.0)])
    writer.append_batch([_row(720_000_003, 32.0)])

    assert writer.finalize() == 3
    with destination.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    keys = [
        (row["method_id"], int(row["seed"]), row["cohort"], int(row["group_id"]))
        for row in rows
    ]
    assert keys == [
        ("L1-A", 11, "development", 720_000_001),
        ("L1-A", 11, "development", 720_000_002),
        ("L1-A", 11, "development", 720_000_003),
    ]


def test_screen_writer_rejects_duplicate_key_across_batches(tmp_path):
    writer = PhaseLScreenWriter(
        tmp_path / "screen.csv",
        FIELDS,
        {("L1-A", 11, "development", 720_000_001)},
    )
    writer.append_batch([_row(720_000_001, 30.0)])

    with pytest.raises(ValueError, match="重复"):
        writer.append_batch([_row(720_000_001, 99.0)])


def test_screen_writer_refuses_to_complete_when_an_expected_key_is_missing(tmp_path):
    writer = PhaseLScreenWriter(
        tmp_path / "screen.csv",
        FIELDS,
        {
            ("L1-A", 11, "development", 720_000_001),
            ("L1-A", 11, "development", 720_000_002),
        },
    )
    writer.append_batch([_row(720_000_001, 30.0)])

    with pytest.raises(ValueError, match="缺少"):
        writer.finalize()


def test_screen_writer_rejects_rows_outside_the_frozen_key_set(tmp_path):
    writer = PhaseLScreenWriter(
        tmp_path / "screen.csv",
        FIELDS,
        {("L1-A", 11, "development", 720_000_001)},
    )

    with pytest.raises(ValueError, match="冻结"):
        writer.append_batch([_row(720_000_002, 30.0)])
