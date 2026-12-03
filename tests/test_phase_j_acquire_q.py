from __future__ import annotations

import numpy as np

import phase_j_acquire_q as acquire
import json


def test_mask_summary_counts_only_value_one_as_valid():
    mask = np.array([[0, 1, 1], [2, 1, 0]], dtype=np.uint8)

    summary = acquire.mask_summary(mask)

    assert summary["valid_count"] == 3
    assert summary["valid_fraction"] == 0.5
    assert summary["codes"] == {"0": 2, "1": 3, "2": 1}


def test_group_cache_requires_matching_freeze_and_sha(tmp_path):
    cache_path = tmp_path / "group.npz"
    entry = acquire.write_group_cache(
        cache_path,
        freeze_sha256="freeze-a",
        group_label="Tanzania_natural",
        vv=np.ones((2, 4, 4), dtype=np.float32),
        mask=np.ones((2, 4, 4), dtype=np.uint8),
        member_ids=["a", "b"],
    )

    arrays = acquire.read_verified_group_cache(cache_path, entry, expected_freeze_sha256="freeze-a")

    assert arrays["vv"].shape == (2, 4, 4)
    assert arrays["mask"].dtype == np.uint8
    assert entry["complete"] is True

    try:
        acquire.read_verified_group_cache(cache_path, entry, expected_freeze_sha256="freeze-b")
    except ValueError as exc:
        assert "freeze" in str(exc)
    else:
        raise AssertionError("a cache from another data freeze must not be reused")


def test_group_cache_rejects_zero_valid_mask_member(tmp_path):
    entry = acquire.write_group_cache(
        tmp_path / "empty_mask.npz",
        freeze_sha256="freeze-a",
        group_label="Empty_mask",
        vv=np.full((1, 4, 4), np.nan, dtype=np.float32),
        mask=np.zeros((1, 4, 4), dtype=np.uint8),
        member_ids=["q1"],
        expected_member_ids=["q1"],
        member_records=[{"status": "INVALID_MASK", "mask": {"valid_count": 0}}],
    )

    assert entry["complete"] is False


def test_safe_group_key_rejects_path_segments():
    assert acquire.safe_group_key("Tanzania_natural") == "Tanzania_natural"
    try:
        acquire.safe_group_key("../Tanzania")
    except ValueError:
        pass
    else:
        raise AssertionError("group labels must not escape the run directory")


def test_acquire_q_groups_writes_flat_verified_archive_and_only_reads_q(tmp_path, monkeypatch):
    freeze = {
        "groups": [
            {
                "label": "Test_group",
                "role": "development",
                "pixel_window": {"row_off": 10, "col_off": 20, "height": 4, "width": 4},
                "role_assignment": {
                    "members": {
                        "Q": [{"item_id": "q1", "date": "2025-01-01T00:00:00Z", "mask_href": "mask-q1", "vv_href": "vv-q1"}],
                        "A": [{"item_id": "a1"}],
                        "B": [{"item_id": "b1"}],
                        "I": [{"item_id": "i1"}],
                    }
                },
            }
        ]
    }
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps(freeze), encoding="utf-8")
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps({
        "frozen_at_utc": "2026-12-03T08:32:28Z",
        "protocol_id": "TEST",
        "transfer": {"overall_deadline_seconds": 18000},
        "budget": {"response_body_bytes": 1000},
    }), encoding="utf-8")
    calls = []

    class FakeBudget:
        received_bytes = 0

    class FakeDownloader:
        budget = FakeBudget()

    def fake_read(_downloader, href, **_kwargs):
        calls.append(href)
        if href.startswith("mask"):
            return np.ones((4, 4), dtype=np.uint8)
        return np.full((4, 4), 0.25, dtype=np.float32)

    monkeypatch.setattr(acquire, "read_cog_window", fake_read)
    result = acquire.acquire_q_groups(
        freeze_path=freeze_path,
        protocol_path=protocol_path,
        run_dir=tmp_path,
        downloader=FakeDownloader(),
    )

    assert calls == ["mask-q1", "vv-q1"]
    assert result["groups_complete"] == 1
    assert result["groups_incomplete"] == 0
    with np.load(tmp_path / "q_windows.npz", allow_pickle=False) as archive:
        assert set(archive.files) == {"Test_group_vv", "Test_group_mask", "Test_group_member_ids"}
        assert archive["Test_group_vv"].shape == (1, 4, 4)
        assert archive["Test_group_member_ids"].astype(str).tolist() == ["q1"]
    assert not (tmp_path / "q_cache_Test_group.npz").exists()
    assert not (tmp_path / "q_acquisition_checkpoint.json").exists()


def test_acquire_q_records_failed_member_without_retrying_or_stopping_other_groups(tmp_path, monkeypatch):
    groups = []
    for label, prefix in (("Failed_group", "f"), ("Good_group", "g")):
        groups.append({
            "label": label,
            "role": "development",
            "pixel_window": {"row_off": 0, "col_off": 0, "height": 4, "width": 4},
            "role_assignment": {
                "members": {
                    "Q": [
                        {"item_id": prefix + "1", "date": "2025-01-01T00:00:00Z", "mask_href": "mask-" + prefix + "1", "vv_href": "vv-" + prefix + "1"},
                        {"item_id": prefix + "2", "date": "2025-02-01T00:00:00Z", "mask_href": "mask-" + prefix + "2", "vv_href": "vv-" + prefix + "2"},
                    ],
                    "A": [], "B": [], "I": [],
                }
            },
        })
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps({"groups": groups}), encoding="utf-8")
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps({
        "frozen_at_utc": "2026-12-03T08:32:28Z", "protocol_id": "TEST",
        "transfer": {"overall_deadline_seconds": 18000}, "budget": {"response_body_bytes": 1000},
    }), encoding="utf-8")
    calls = []

    class FakeBudget:
        received_bytes = 0

    class FakeDownloader:
        budget = FakeBudget()

    def fake_read(_downloader, href, **_kwargs):
        calls.append(href)
        if href == "mask-f1":
            raise TimeoutError("mock timeout")
        if href.startswith("mask"):
            return np.ones((4, 4), dtype=np.uint8)
        return np.full((4, 4), 0.5, dtype=np.float32)

    monkeypatch.setattr(acquire, "read_cog_window", fake_read)
    result = acquire.acquire_q_groups(
        freeze_path=freeze_path, protocol_path=protocol_path, run_dir=tmp_path,
        downloader=FakeDownloader(),
    )

    assert "mask-f1" in calls and "mask-f2" in calls and "mask-g1" in calls
    assert calls.count("mask-f1") == 1
    assert result["groups_complete"] == 1
    assert result["groups_incomplete"] == 1
    with np.load(tmp_path / "q_windows.npz", allow_pickle=False) as archive:
        assert "Failed_group_vv_partial" in archive.files
        assert "Good_group_vv" in archive.files
        assert np.isnan(archive["Failed_group_vv_partial"][0]).all()
    manifest = json.loads((tmp_path / "q_ingest_manifest_v2.json").read_text(encoding="utf-8"))
    failed = next(row for row in manifest["groups"] if row["label"] == "Failed_group")
    assert failed["status"] == "INCOMPLETE"
    assert failed["member_records"][0]["status"] == "READ_FAILED"


def test_acquire_q_marks_zero_valid_mask_as_incomplete(tmp_path, monkeypatch):
    freeze_path = tmp_path / "freeze.json"
    freeze_path.write_text(json.dumps({"groups": [{
        "label": "Empty_mask", "role": "development",
        "pixel_window": {"row_off": 0, "col_off": 0, "height": 4, "width": 4},
        "role_assignment": {"members": {"Q": [{
            "item_id": "q1", "date": "2025-01-01T00:00:00Z",
            "mask_href": "mask-q1", "vv_href": "vv-q1",
        }], "A": [], "B": [], "I": []}},
    }]}), encoding="utf-8")
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps({
        "frozen_at_utc": "2026-12-03T08:32:28Z", "protocol_id": "TEST",
        "transfer": {"overall_deadline_seconds": 18000}, "budget": {"response_body_bytes": 1000},
    }), encoding="utf-8")

    class FakeBudget:
        received_bytes = 0

    class FakeDownloader:
        budget = FakeBudget()

    calls = []

    def fake_read(_downloader, href, **_kwargs):
        calls.append(href)
        return np.zeros((4, 4), dtype=np.uint8)

    monkeypatch.setattr(acquire, "read_cog_window", fake_read)
    result = acquire.acquire_q_groups(
        freeze_path=freeze_path, protocol_path=protocol_path,
        run_dir=tmp_path, downloader=FakeDownloader(),
    )

    assert calls == ["mask-q1"]
    assert result["status"] == "NO_COMPLETE_Q_GROUPS"
    assert result["groups"]["Empty_mask"]["member_records"][0]["status"] == "INVALID_MASK"
