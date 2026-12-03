from __future__ import annotations

import hashlib
import io
import json

import numpy as np
import rasterio
import tifffile
from rasterio.io import MemoryFile
from rasterio.transform import from_origin

import phase_j_cog as cog
import phase_j_public_data as public_data


class FakeResponse:
    def __init__(self, status, headers, body=b""):
        self.status = status
        self.headers = headers
        self._body = body
        self._offset = 0

    def read(self, size=-1):
        if size < 0:
            size = len(self._body) - self._offset
        data = self._body[self._offset : self._offset + size]
        self._offset += len(data)
        return data

    def close(self):
        pass


class FakeConnection:
    def close(self):
        pass


def _make_tiff() -> tuple[bytes, np.ndarray]:
    array = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    output = io.BytesIO()
    tifffile.imwrite(output, array, tile=(16, 16), compression="deflate", metadata=None)
    return output.getvalue(), array


def test_reads_only_intersecting_tiff_tiles_through_verified_ranges(tmp_path, monkeypatch):
    payload, expected = _make_tiff()
    requests = []
    etag = '"fixture-etag"'

    def request(url, method, headers, connect_timeout_seconds, read_timeout_seconds):
        if method == "HEAD":
            return FakeResponse(200, {"Content-Length": str(len(payload)), "ETag": etag}), FakeConnection()
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        requests.append((start, end))
        data = payload[start : end + 1]
        return FakeResponse(
            206,
            {
                "Content-Length": str(len(data)),
                "Content-Range": f"bytes {start}-{end}/{len(payload)}",
                "ETag": etag,
            },
            data,
        ), FakeConnection()

    monkeypatch.setattr(public_data, "_request", request)
    budget = public_data.TransferBudget(1_000_000, state_path=tmp_path / "budget.json")
    downloader = public_data.PublicCOGDownloader(
        budget=budget,
        access_log_path=tmp_path / "access.jsonl",
        chunk_size=128,
    )

    result = cog.read_cog_window(
        downloader,
        "s3://deafrica-sentinel-1/s1_rtc/test_VV.tif",
        row_off=19,
        col_off=21,
        height=13,
        width=11,
    )

    np.testing.assert_array_equal(result, expected[19:32, 21:32])
    assert budget.received_bytes == sum(end - start + 1 for start, end in requests)
    assert all(end - start + 1 <= 128 for start, end in requests)
    assert budget.received_bytes < len(payload)
    record = json.loads((tmp_path / "access.jsonl").read_text().splitlines()[-1])
    assert record["operation"] == "RANGE_READ_COG"
    assert record["etag"] == etag
    assert record["window_sha256"] == hashlib.sha256(result.tobytes()).hexdigest()
    assert record["completed"] is True


def test_range_tiff_window_rejects_non_tiled_files_before_reading_image_data(tmp_path, monkeypatch):
    output = io.BytesIO()
    tifffile.imwrite(output, np.ones((64, 64), dtype=np.float32), metadata=None)
    payload = output.getvalue()
    etag = '"strip-etag"'
    requests = []

    def request(url, method, headers, connect_timeout_seconds, read_timeout_seconds):
        if method == "HEAD":
            return FakeResponse(200, {"Content-Length": str(len(payload)), "ETag": etag}), FakeConnection()
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        requests.append((start, end))
        data = payload[start : end + 1]
        return FakeResponse(
            206,
            {"Content-Length": str(len(data)), "Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": etag},
            data,
        ), FakeConnection()

    monkeypatch.setattr(public_data, "_request", request)
    downloader = public_data.PublicCOGDownloader(
        budget=public_data.TransferBudget(1_000_000),
        access_log_path=tmp_path / "access.jsonl",
        chunk_size=128,
    )

    try:
        cog.read_cog_window(downloader, "s3://deafrica-sentinel-1/s1_rtc/test_VV.tif", row_off=1, col_off=1, height=8, width=8)
    except ValueError as exc:
        assert "tiled" in str(exc)
    else:
        raise AssertionError("non-tiled TIFF should be rejected")

    assert sum(end - start + 1 for start, end in requests) < len(payload)


def test_float_predictor_three_tiles_decode_with_installed_gdal_codec(tmp_path, monkeypatch):
    expected = np.sqrt(np.arange(64 * 64, dtype=np.float32).reshape(64, 64))
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff", height=64, width=64, count=1, dtype="float32",
            tiled=True, blockxsize=16, blockysize=16, compress="deflate", predictor=3,
            transform=from_origin(0, 64, 1, 1),
        ) as dataset:
            dataset.write(expected, 1)
        payload = memory.read()
    etag = '"predictor-three-etag"'

    def request(url, method, headers, connect_timeout_seconds, read_timeout_seconds):
        if method == "HEAD":
            return FakeResponse(200, {"Content-Length": str(len(payload)), "ETag": etag}), FakeConnection()
        start, end = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        data = payload[start : end + 1]
        return FakeResponse(
            206,
            {"Content-Length": str(len(data)), "Content-Range": f"bytes {start}-{end}/{len(payload)}", "ETag": etag},
            data,
        ), FakeConnection()

    monkeypatch.setattr(public_data, "_request", request)
    downloader = public_data.PublicCOGDownloader(
        budget=public_data.TransferBudget(1_000_000),
        access_log_path=tmp_path / "predictor3.jsonl",
        chunk_size=128,
    )

    result = cog.read_cog_window(
        downloader,
        "s3://deafrica-sentinel-1/s1_rtc/test_VV_predictor3.tif",
        row_off=27,
        col_off=29,
        height=13,
        width=11,
    )

    np.testing.assert_array_equal(result, expected[27:40, 29:40])
