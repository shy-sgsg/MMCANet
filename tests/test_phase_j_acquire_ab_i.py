from __future__ import annotations

import hashlib
import json

import numpy as np

import phase_j_acquire_ab_i as acquire


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_no_q_stage_pass_means_no_ab_i_raster_reads(tmp_path, monkeypatch):
    freeze_path = _write_json(tmp_path / "freeze.json", {"groups": []})
    rules_path = _write_json(tmp_path / "rules.json", {"protocol_id": "Q-RULES"})
    q_path = _write_json(tmp_path / "q.json", {
        "protocol_id": "Q-RULES", "freeze_sha256": _sha(freeze_path), "rules_sha256": _sha(rules_path), "groups": []
    })
    protocol_path = _write_json(tmp_path / "protocol.json", {})
    monkeypatch.setattr(acquire, "read_cog_window", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not read")))

    result = acquire.acquire_ab_i(
        freeze_path=freeze_path, q_analysis_path=q_path, rules_path=rules_path,
        protocol_path=protocol_path, run_dir=tmp_path,
    )

    assert result["status"] == "NO_Q_STAGE_PASS_GROUPS"
    assert not (tmp_path / "ab_i_windows.npz").exists()


def test_q_pass_reads_only_frozen_ab_i_members_and_verifies_archive(tmp_path, monkeypatch):
    members = {
        "A": [{"item_id": "a1", "date": "2024-01-01T00:00:00Z", "role": "A", "mask_href": "mask-a", "vv_href": "vv-a"}],
        "B": [{"item_id": "b1", "date": "2024-02-01T00:00:00Z", "role": "B", "mask_href": "mask-b", "vv_href": "vv-b"}],
        "I": [{"item_id": "i1", "date": "2024-03-01T00:00:00Z", "role": "I", "mask_href": "mask-i", "vv_href": "vv-i"}],
    }
    freeze_path = _write_json(tmp_path / "freeze.json", {"groups": [{
        "label": "Test_group", "role_assignment": {"members": members},
        "pixel_window": {"row_off": 0, "col_off": 0, "height": 4, "width": 4},
    }]})
    rules_path = _write_json(tmp_path / "rules.json", {"protocol_id": "Q-RULES"})
    q_path = _write_json(tmp_path / "q.json", {
        "protocol_id": "Q-RULES", "freeze_sha256": _sha(freeze_path), "rules_sha256": _sha(rules_path),
        "groups": [{"label": "Test_group", "q_stage_status": "Q_STAGE_PASS"}],
    })
    protocol_path = _write_json(tmp_path / "protocol.json", {
        "frozen_at_utc": "2026-12-03T08:32:28Z", "transfer": {"overall_deadline_seconds": 18000},
        "budget": {"response_body_bytes": 1000},
    })
    calls = []

    class FakeBudget:
        received_bytes = 0

    class FakeDownloader:
        budget = FakeBudget()

    def fake_read(_downloader, href, **_kwargs):
        calls.append(href)
        if href.startswith("mask"):
            return np.ones((4, 4), dtype=np.uint8)
        return np.full((4, 4), 0.2, dtype=np.float32)

    monkeypatch.setattr(acquire, "read_cog_window", fake_read)
    result = acquire.acquire_ab_i(
        freeze_path=freeze_path, q_analysis_path=q_path, rules_path=rules_path,
        protocol_path=protocol_path, run_dir=tmp_path, downloader=FakeDownloader(),
    )

    assert calls == ["mask-a", "vv-a", "mask-b", "vv-b", "mask-i", "vv-i"]
    assert result["status"] == "AB_I_ACQUIRED"
    with np.load(tmp_path / "ab_i_windows.npz", allow_pickle=False) as archive:
        assert archive["Test_group_roles"].astype(str).tolist() == ["A", "B", "I"]
        assert archive["Test_group_member_ids"].astype(str).tolist() == ["a1", "b1", "i1"]
        assert archive["Test_group_vv"].shape == (3, 4, 4)


def test_zero_valid_ab_i_member_keeps_group_incomplete(tmp_path, monkeypatch):
    members = {
        role: [{
            "item_id": role.lower() + "1", "date": f"2024-0{index + 1}-01T00:00:00Z",
            "role": role, "mask_href": "mask-" + role, "vv_href": "vv-" + role,
        }]
        for index, role in enumerate(("A", "B", "I"))
    }
    freeze_path = _write_json(tmp_path / "freeze.json", {"groups": [{
        "label": "Empty_mask", "role_assignment": {"members": members},
        "pixel_window": {"row_off": 0, "col_off": 0, "height": 4, "width": 4},
    }]})
    rules_path = _write_json(tmp_path / "rules.json", {"protocol_id": "Q-RULES"})
    q_path = _write_json(tmp_path / "q.json", {
        "protocol_id": "Q-RULES", "freeze_sha256": _sha(freeze_path),
        "rules_sha256": _sha(rules_path), "groups": [{"label": "Empty_mask", "q_stage_status": "Q_STAGE_PASS"}],
    })
    protocol_path = _write_json(tmp_path / "protocol.json", {
        "frozen_at_utc": "2026-12-03T08:32:28Z", "transfer": {"overall_deadline_seconds": 18000},
        "budget": {"response_body_bytes": 1000},
    })

    class FakeBudget:
        received_bytes = 0

    class FakeDownloader:
        budget = FakeBudget()

    calls = []

    def fake_read(_downloader, href, **_kwargs):
        calls.append(href)
        return np.zeros((4, 4), dtype=np.uint8)

    monkeypatch.setattr(acquire, "read_cog_window", fake_read)
    result = acquire.acquire_ab_i(
        freeze_path=freeze_path, q_analysis_path=q_path, rules_path=rules_path,
        protocol_path=protocol_path, run_dir=tmp_path, downloader=FakeDownloader(),
    )

    assert calls == ["mask-A", "mask-B", "mask-I"]
    assert result["groups_incomplete"] == 1
    assert result["groups"][0]["status"] == "INCOMPLETE"
    assert all(row["status"] == "INVALID_MASK" for row in result["groups"][0]["member_records"])
