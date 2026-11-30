import pytest

from experiments.phase_f_allclear_payload import (
    find_unique_archive_member,
    select_requested_rows,
    validate_download_workers,
)


def test_selected_rows_rejects_protected_roles():
    rows = [
        {
            "split": "test",
            "sample_id": "受保护样本",
            "roi_id": "roi-test",
            "sar_path": "roi-test/s1.tif",
            "optical_path": "roi-test/s2.tif",
            "optical_cloud_shadow_mask_path": "roi-test/mask.tif",
        }
    ]

    with pytest.raises(ValueError, match="受保护角色"):
        select_requested_rows(rows, ["受保护样本"])


def test_archive_member_must_match_the_frozen_relative_path():
    names = [
        "allclear/roi850/2022_1/s1/scene.tif",
        "allclear/roi850/2022_1/s1/scene_backup.tif",
    ]

    assert find_unique_archive_member(
        names, "roi850/2022_1/s1/scene.tif"
    ) == "allclear/roi850/2022_1/s1/scene.tif"


def test_archive_member_ambiguity_fails_closed():
    names = ["roi850/scene.tif", "mirror/roi850/scene.tif"]

    with pytest.raises(ValueError, match="多个"):
        find_unique_archive_member(names, "roi850/scene.tif")


def test_grid_check_does_not_treat_missing_authority_as_matching_crs():
    from experiments.phase_f_allclear_payload import check_sample_grid

    base = {
        "width": 256,
        "height": 256,
        "crs_authority_code": None,
        "projection_wkt": "PROJCS[\"坐标系A\"]",
        "geotransform": [0.0, 10.0, 0.0, 2560.0, 0.0, -10.0],
        "pixel_spacing_magnitude": [10.0, 10.0],
        "band_count": 2,
        "bands": [{"valid_percentage": 100.0}] * 2,
    }
    optical = {
        **base,
        "band_count": 13,
        "bands": [{"valid_percentage": 100.0}] * 13,
    }
    mask = {
        **base,
        "band_count": 5,
        "bands": [{"valid_percentage": 100.0}] * 5,
    }
    different_crs = {**optical, "projection_wkt": "PROJCS[\"坐标系B\"]"}

    errors = check_sample_grid(
        {"sample_id": "样本"},
        {"sar": base, "optical": different_crs, "mask": mask},
    )

    assert any("CRS不同" in error for error in errors)


def test_grid_check_requires_frozen_sar_optical_and_mask_channel_counts():
    from experiments.phase_f_allclear_payload import check_sample_grid

    raster = {
        "width": 256,
        "height": 256,
        "crs_authority_code": "32632",
        "projection_wkt": "PROJCS[\"same\"]",
        "geotransform": [0.0, 10.0, 0.0, 2560.0, 0.0, -10.0],
        "pixel_spacing_magnitude": [10.0, 10.0],
        "band_count": 2,
        "bands": [{"valid_percentage": 100.0}] * 2,
    }
    wrong_sar = {**raster, "band_count": 1, "bands": [{"valid_percentage": 100.0}]}
    optical = {**raster, "band_count": 13, "bands": [{"valid_percentage": 100.0}] * 13}
    mask = {**raster, "band_count": 5, "bands": [{"valid_percentage": 100.0}] * 5}

    errors = check_sample_grid(
        {"sample_id": "样本"},
        {"sar": wrong_sar, "optical": optical, "mask": mask},
    )

    assert any("sar通道数不是2" in error for error in errors)


def test_parallel_download_worker_count_is_limited():
    assert validate_download_workers(4) == 4
    with pytest.raises(ValueError, match="1至8"):
        validate_download_workers(0)
    with pytest.raises(ValueError, match="1至8"):
        validate_download_workers(9)


def test_roi_package_download_uses_timeout_suitable_for_large_archives(tmp_path, monkeypatch):
    from experiments import phase_f_allclear_payload as payload

    class FakeResponse:
        headers = {"Content-Length": "4"}

        def __init__(self):
            self.reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size):
            self.reads += 1
            return b"data" if self.reads == 1 else b""

    seen = {}

    def fake_urlopen(request, timeout):
        seen["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr(payload, "urlopen", fake_urlopen)

    record = payload.download_roi_package("roi850", tmp_path / "roi850.tar.gz")

    assert seen["timeout"] == 300
    assert record["bytes"] == 4


def test_roi_package_download_resumes_interrupted_official_transfer(tmp_path, monkeypatch):
    import hashlib

    from experiments import phase_f_allclear_payload as payload

    class FakeResponse:
        def __init__(self, status, headers, chunks):
            self.status = status
            self.headers = headers
            self.chunks = iter(chunks)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def getcode(self):
            return self.status

        def read(self, size):
            value = next(self.chunks)
            if isinstance(value, Exception):
                raise value
            return value

    responses = [
        FakeResponse(200, {"Content-Length": "10"}, [b"abc", OSError("连接中断")]),
        FakeResponse(
            206,
            {"Content-Length": "7", "Content-Range": "bytes 3-9/10"},
            [b"defghij", b""],
        ),
    ]
    requested_ranges = []

    def fake_urlopen(request, timeout):
        requested_ranges.append(request.get_header("Range"))
        return responses.pop(0)

    monkeypatch.setattr(payload, "urlopen", fake_urlopen)
    monkeypatch.setattr(payload.time, "sleep", lambda seconds: None)
    archive = tmp_path / "roi850.tar.gz"

    record = payload.download_roi_package("roi850", archive)

    assert requested_ranges == [None, "bytes=3-"]
    assert archive.read_bytes() == b"abcdefghij"
    assert record["bytes"] == 10
    assert record["sha256"] == hashlib.sha256(b"abcdefghij").hexdigest()


def test_roi_package_download_falls_back_to_curl_after_python_tls_handshake_failures(tmp_path, monkeypatch):
    import hashlib
    from pathlib import Path
    import urllib.error
    import subprocess

    from experiments import phase_f_allclear_payload as payload

    python_attempts = []

    def failed_urlopen(request, timeout):
        python_attempts.append(timeout)
        raise urllib.error.URLError("TLS连接在响应头前断开")

    curl_commands = []

    def fake_run(command, **kwargs):
        curl_commands.append(command)
        if "--head" in command:
            return subprocess.CompletedProcess(
                command,
                0,
                stdout="HTTP/1.1 200 OK\r\nContent-Length: 10\r\nAccept-Ranges: bytes\r\n\r\n",
                stderr="",
            )
        archive_path = Path(command[command.index("--output") + 1])
        archive_path.write_bytes(b"abcdefghij")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(payload, "urlopen", failed_urlopen)
    monkeypatch.setattr(payload.subprocess, "run", fake_run)
    monkeypatch.setattr(payload.time, "sleep", lambda seconds: None)
    archive = tmp_path / "roi850.tar.gz"

    record = payload.download_roi_package("roi850", archive)

    assert len(python_attempts) == 4
    assert len(curl_commands) == 2
    assert record["transport"] == "curl_range_fallback"
    assert record["bytes"] == 10
    assert record["sha256"] == hashlib.sha256(b"abcdefghij").hexdigest()
