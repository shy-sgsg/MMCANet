from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest


try:
    raster_windows = importlib.import_module("scripts.phase_i6r_raster_windows")
except ModuleNotFoundError:
    raster_windows = None


def test_public_source_url_rejects_non_deafrica_host():
    assert raster_windows is not None, "Phase I6-R raster window helper is missing"

    with pytest.raises(ValueError, match="public DE Africa"):
        raster_windows.validate_public_source_url("https://example.org/scene.tif")


def test_frozen_auxiliary_raster_assets_are_supported_but_unknown_assets_are_rejected():
    assert raster_windows is not None, "Phase I6-R raster window helper is missing"

    assert raster_windows.validate_asset_name("ANGLE") == "angle"
    assert raster_windows.validate_asset_name("area") == "area"
    with pytest.raises(ValueError, match="frozen asset"):
        raster_windows.validate_asset_name("vh")


def test_window_writer_creates_geo_tiff_without_replacing_existing_file(tmp_path):
    assert raster_windows is not None, "Phase I6-R raster window helper is missing"
    destination = tmp_path / "window.tif"
    values = np.arange(16, dtype=np.float32).reshape(4, 4)
    profile = {
        "driver": "GTiff",
        "width": 4,
        "height": 4,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": raster_windows.Affine(0.0002, 0, 24, 0, -0.0002, -26),
        "nodata": float("nan"),
    }

    raster_windows.write_window_exclusive(destination, values, profile)

    import rasterio

    with rasterio.open(destination) as dataset:
        np.testing.assert_array_equal(dataset.read(1), values)
        assert dataset.width == dataset.height == 4

    with pytest.raises(FileExistsError):
        raster_windows.write_window_exclusive(destination, values, profile)
    assert destination.stat().st_size > 0


def test_acquire_windows_uses_frozen_local_window_with_mocked_cog(monkeypatch, tmp_path):
    assert raster_windows is not None, "Phase I6-R raster window helper is missing"
    item_id = "S27E024_2023_01_04_TEST"
    protocol_hash = "frozen-protocol"
    transform = raster_windows.Affine(0.1, 0, 24.0, 0, -0.1, -26.0)
    url = f"https://{raster_windows.ALLOWED_HOST}/s1_rtc/test.tif"
    series_path = tmp_path / "series.json"
    candidates_path = tmp_path / "candidates.json"
    window_path = tmp_path / "window.json"
    series_path.write_text(json.dumps({
        "protocol_sha256": protocol_hash,
        "chronological_members": [{"item_id": item_id, "date": "2023-01-04", "role": "input"}],
    }))
    candidates_path.write_text(json.dumps({
        "items": [{"item_id": item_id, "assets": {"vv": {"href": url, "etag": "\"etag\""}}}],
    }))
    window_path.write_text(json.dumps({
        "status": "FROZEN_BEFORE_ANY_RASTER_PIXEL_READ",
        "protocol_sha256": protocol_hash,
        "grid": {"width": 5, "height": 5, "crs": "EPSG:4326", "transform": list(transform)[:6]},
        "window": {"col_off": 1, "row_off": 1, "width": 2, "height": 2,
                   "affine_transform": list((transform * raster_windows.Affine.translation(1, 1)))[:6]},
    }))

    real_open = raster_windows.rasterio.open
    read_windows = []

    class FakeSource:
        def __init__(self):
            self.width = self.height = 5
            self.crs = raster_windows.rasterio.crs.CRS.from_epsg(4326)
            self.transform = transform
            self.nodata = float("nan")
            self.profile = {
                "driver": "GTiff", "width": 5, "height": 5, "count": 1,
                "dtype": "float32", "crs": "EPSG:4326", "transform": transform,
                "nodata": float("nan"),
            }

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, index, *, window, masked):
            assert index == 1 and masked is False
            assert (window.col_off, window.row_off, window.width, window.height) == (1, 1, 2, 2)
            read_windows.append(window)
            return np.arange(4, dtype=np.float32).reshape(2, 2)

        def window_transform(self, window):
            return transform * raster_windows.Affine.translation(window.col_off, window.row_off)

    def fake_open(path, *args, **kwargs):
        return FakeSource() if str(path).startswith("https://") else real_open(path, *args, **kwargs)

    monkeypatch.setattr(raster_windows.rasterio, "open", fake_open)
    records = raster_windows.acquire_windows(
        series_path=series_path,
        candidates_path=candidates_path,
        window_path=window_path,
        output_dir=tmp_path / "windows",
        access_log=tmp_path / "access.jsonl",
        item_ids=[item_id],
        assets=["vv"],
    )

    assert len(records) == 1
    assert len(read_windows) == 1
    assert records[0]["shape"] == [2, 2]
    assert records[0]["http_byte_accounting"] == "pending_gdal_curl_log_parse"
    with raster_windows.rasterio.open(Path(records[0]["local_path"])) as dataset:
        np.testing.assert_array_equal(dataset.read(1), np.arange(4, dtype=np.float32).reshape(2, 2))
