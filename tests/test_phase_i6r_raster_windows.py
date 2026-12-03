from __future__ import annotations

import importlib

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
