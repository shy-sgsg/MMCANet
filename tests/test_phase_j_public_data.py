from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest

import phase_j_public_data as public_data


class FakeResponse:
    def __init__(self, status: int, headers: dict[str, str], body: bytes = b""):
        self.status = status
        self.headers = headers
        self._body = body
        self._offset = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._body) - self._offset
        result = self._body[self._offset : self._offset + size]
        self._offset += len(result)
        return result

    def close(self) -> None:
        pass


class FakeConnection:
    def close(self) -> None:
        pass


def _range_server(payload: bytes, etag: str = '"abc123"', *, fail_on_start: int | None = None, bad_range: bool = False):
    def request(url, method, headers, connect_timeout_seconds, read_timeout_seconds):
        if method == "HEAD":
            return FakeResponse(200, {"Content-Length": str(len(payload)), "ETag": etag}), FakeConnection()
        start_text, end_text = headers["Range"].removeprefix("bytes=").split("-")
        start, end = int(start_text), int(end_text)
        if fail_on_start == start:
            return FakeResponse(503, {"Content-Length": "0", "ETag": etag}), FakeConnection()
        body = payload[start : end + 1]
        content_range = f"bytes {start + 1}-{end + 1}/{len(payload)}" if bad_range else f"bytes {start}-{end}/{len(payload)}"
        return FakeResponse(
            206,
            {"Content-Length": str(len(body)), "Content-Range": content_range, "ETag": etag},
            body,
        ), FakeConnection()

    return request


def _downloader(tmp_path: Path, budget: int = 100, chunk_size: int = 4):
    transfer_budget = public_data.TransferBudget(budget, state_path=tmp_path / "budget.json")
    downloader = public_data.PublicCOGDownloader(
        budget=transfer_budget,
        access_log_path=tmp_path / "access.jsonl",
        chunk_size=chunk_size,
        connect_timeout_seconds=1,
        read_timeout_seconds=1,
    )
    return downloader, transfer_budget


def test_url_allowlist_accepts_only_the_public_bucket_and_stac_host():
    url, key = public_data.public_object_url("s3://deafrica-sentinel-1/s1_rtc/N00E041/test_VV.tif")

    assert url == "https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/s1_rtc/N00E041/test_VV.tif"
    assert key == "s1_rtc/N00E041/test_VV.tif"
    with pytest.raises(ValueError):
        public_data.public_object_url("https://evil.example/data.tif")
    with pytest.raises(ValueError):
        public_data.public_object_url("https://deafrica-sentinel-1.s3.af-south-1.amazonaws.com/x?token=secret")


def test_transfer_budget_persists_and_refuses_bytes_over_the_frozen_limit(tmp_path):
    budget = public_data.TransferBudget(5, state_path=tmp_path / "budget.json")
    budget.consume(4)

    with pytest.raises(RuntimeError):
        budget.consume(2)
    assert budget.received_bytes == 4
    assert json.loads((tmp_path / "budget.json").read_text())["received_response_body_bytes"] == 4


def test_range_download_verifies_metadata_and_promotes_only_complete_file(tmp_path, monkeypatch):
    payload = b"0123456789"
    monkeypatch.setattr(public_data, "_request", _range_server(payload))
    downloader, budget = _downloader(tmp_path)
    destination = tmp_path / "vv.tif"

    result = downloader.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/vv.tif", destination)

    assert destination.read_bytes() == payload
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["etag"] == '"abc123"'
    assert result["response_body_bytes"] == len(payload)
    assert budget.received_bytes == len(payload)
    assert not Path(str(destination) + ".part").exists()
    assert json.loads(Path(str(destination) + ".manifest.json").read_text())["sha256"] == result["sha256"]


def test_failed_transfer_keeps_verified_offset_and_resumes_after_etag_check(tmp_path, monkeypatch):
    payload = b"abcdefghij"
    destination = tmp_path / "vv.tif"
    downloader, budget = _downloader(tmp_path)
    monkeypatch.setattr(public_data, "_request", _range_server(payload, fail_on_start=4))

    with pytest.raises(RuntimeError):
        downloader.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/vv.tif", destination)
    resume_path = Path(str(destination) + ".resume.json")
    record = json.loads(resume_path.read_text())
    assert record["completed_bytes"] == 4
    assert Path(str(destination) + ".part").read_bytes() == payload[:4]

    monkeypatch.setattr(public_data, "_request", _range_server(payload))
    result = downloader.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/vv.tif", destination)

    assert result["resumed_from_bytes"] == 4
    assert destination.read_bytes() == payload
    assert budget.received_bytes == len(payload)


def test_bad_content_range_is_rejected_without_promoting_partial_file(tmp_path, monkeypatch):
    payload = b"abcdefghij"
    monkeypatch.setattr(public_data, "_request", _range_server(payload, bad_range=True))
    downloader, _ = _downloader(tmp_path)
    destination = tmp_path / "bad.tif"

    with pytest.raises(RuntimeError, match="Content-Range"):
        downloader.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/bad.tif", destination)
    assert not destination.exists()
    assert Path(str(destination) + ".part").exists()


def test_partial_file_without_matching_resume_record_is_not_reused(tmp_path, monkeypatch):
    payload = b"abcdefghij"
    monkeypatch.setattr(public_data, "_request", _range_server(payload))
    downloader, _ = _downloader(tmp_path)
    destination = tmp_path / "orphan.tif"
    Path(str(destination) + ".part").write_bytes(b"junk")

    with pytest.raises(RuntimeError, match="resume"):
        downloader.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/orphan.tif", destination)


def test_deadline_and_cancellation_stop_before_network_request(tmp_path, monkeypatch):
    calls = []

    def forbidden_request(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("request should not start")

    monkeypatch.setattr(public_data, "_request", forbidden_request)
    expired = public_data.PublicCOGDownloader(
        budget=public_data.TransferBudget(100),
        access_log_path=tmp_path / "expired.jsonl",
        deadline_monotonic=0.0,
    )
    with pytest.raises(TimeoutError):
        expired.download_object("s3://deafrica-sentinel-1/s1_rtc/N00E041/vv.tif", tmp_path / "a.tif")
    assert calls == []


def test_body_read_timeout_is_capped_by_remaining_overall_deadline(tmp_path, monkeypatch):
    class RecordingSocket:
        timeout = None

        def settimeout(self, value):
            self.timeout = value

    class RecordingConnection:
        sock = RecordingSocket()

        def close(self):
            pass

    monkeypatch.setattr(
        public_data, "_request",
        lambda *_args, **_kwargs: (FakeResponse(200, {"Content-Length": "0"}), RecordingConnection()),
    )
    connection = RecordingConnection()
    downloader = public_data.PublicCOGDownloader(
        budget=public_data.TransferBudget(100),
        access_log_path=tmp_path / "deadline.jsonl",
        read_timeout_seconds=10.0,
        deadline_monotonic=time.monotonic() + 0.2,
    )
    downloader.fetch_metadata("https://explorer.digitalearth.africa/test", maximum_response_bytes=10)

    assert 0.0 < connection.sock.timeout <= 0.2
