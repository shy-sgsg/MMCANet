from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import numpy as np
from osgeo import gdal, osr

from experiments.phase_i_structure_speckle_20261202_code.phase_i_real_sar import (
    download_selected_rasters,
    inspect_opera_geotiffs,
    _file_links,
)


class _AccessHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
        status = int(self.server.status_code)  # type: ignore[attr-defined]
        body = b"fixture-raster-bytes" if status == 200 else b""
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        return


def test_blocked_download_is_recorded_once_and_same_empty_directory_can_retry(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AccessHandler)
    server.status_code = 403  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/candidate.tif"
        manifest = {
            "products": [
                {
                    "asf_product_name": "fixture-product",
                    "cmr_granule_size_mb": 0.0001,
                    "download_urls": {"VV": url},
                }
            ]
        }
        destination = tmp_path / "download"

        with pytest.raises(PermissionError) as failure:
            download_selected_rasters(manifest, destination, maximum_bytes=1024, layers=("VV",))

        assert len(failure.value.results) == 1
        assert failure.value.results[0]["status"] == "AUTH_OR_HTTP_BLOCK"
        assert failure.value.results[0]["http_status"] == 403
        assert destination.is_dir()
        assert list(destination.iterdir()) == []

        server.status_code = 200  # type: ignore[attr-defined]
        results = download_selected_rasters(manifest, destination, maximum_bytes=1024, layers=("VV",))

        saved = destination / "candidate.tif"
        assert results[0]["status"] == "DOWNLOADED"
        assert saved.read_bytes() == b"fixture-raster-bytes"
        assert results[0]["sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _write_geotiff(path, values, *, transform=(500000.0, 30.0, 0.0, 4800000.0, 0.0, -30.0), nodata=None):
    gdal.UseExceptions()
    array = np.asarray(values)
    data_type = gdal.GDT_Byte if array.dtype == np.uint8 else gdal.GDT_Float32
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), array.shape[1], array.shape[0], 1, data_type)
    dataset.SetGeoTransform(transform)
    reference = osr.SpatialReference()
    # Keep this fixture independent of a locally installed EPSG database.
    reference.ImportFromWkt(
        'PROJCS["WGS 84 / UTM zone 30N",GEOGCS["WGS 84",'
        'DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],'
        'PARAMETER["central_meridian",-3],PARAMETER["scale_factor",0.9996],'
        'PARAMETER["false_easting",500000],PARAMETER["false_northing",0],'
        'UNIT["metre",1]]'
    )
    dataset.SetProjection(reference.ExportToWkt())
    band = dataset.GetRasterBand(1)
    band.WriteArray(array)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    band.FlushCache()
    dataset = None


def test_geotiff_inspection_checks_grid_values_and_preserves_unverified_semantics(tmp_path):
    vv = np.arange(256, dtype=np.float32).reshape(16, 16)
    vv[0, 0] = -9999.0
    vv[0, 1] = np.nan
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:8, 4:8] = 3
    vv_path, mask_path = tmp_path / "VV.tif", tmp_path / "mask.tif"
    _write_geotiff(vv_path, vv, nodata=-9999.0)
    _write_geotiff(mask_path, mask)

    report = inspect_opera_geotiffs(vv_path, mask_path)

    assert report["grid"]["same_grid"] is True
    assert report["grid"]["pixel_spacing_m"] == [30.0, 30.0]
    assert report["vv"]["finite_non_nodata_count"] == 254
    assert report["vv"]["nonfinite_count"] == 1
    assert report["mask"]["value_counts"] == {"0": 240, "3": 16}
    assert report["units_status"] == "UNVERIFIED"
    assert report["mask_semantics_status"] == "UNVERIFIED"
    assert report["registration_status"] == "NOT_ASSESSED_FROM_GEOREFERENCE_ONLY"


def test_geotiff_inspection_rejects_different_mask_grid(tmp_path):
    vv_path, mask_path = tmp_path / "VV.tif", tmp_path / "mask.tif"
    values = np.ones((16, 16), dtype=np.float32)
    mask = np.zeros((16, 16), dtype=np.uint8)
    _write_geotiff(vv_path, values)
    _write_geotiff(mask_path, mask, transform=(500001.0, 30.0, 0.0, 4800000.0, 0.0, -30.0))

    with pytest.raises(ValueError, match="same CRS and affine grid"):
        inspect_opera_geotiffs(vv_path, mask_path)


def test_file_links_accepts_official_cumulus_urls_from_asf_metadata_and_prefers_them():
    product = "OPERA_L2_RTC-S1_T106-225762-IW2_20260623T225902Z_20260811T182745Z_S1A_30_v1.0"
    old_vv = f"https://datapool.asf.alaska.edu/RTC/OPERA-S1/{product}/{product}_VV.tif"
    new_vv = f"https://cumulus.asf.earthdatacloud.nasa.gov/OPERA/OPERA_L2_RTC-S1/{product}/{product}_VV.tif"
    new_mask = f"https://cumulus.asf.earthdatacloud.nasa.gov/OPERA/OPERA_L2_RTC-S1/{product}/{product}_mask.tif"

    links = _file_links(
        {"links": [{"href": old_vv}]},
        {"opera": {"additionalUrls": [new_vv, new_mask]}},
    )

    assert links == {"VV": new_vv, "mask": new_mask}


def test_file_links_rejects_untrusted_hosts_and_plain_http():
    product = "OPERA_L2_RTC-S1_fixture"
    asf_row = {
        "opera": {
            "additionalUrls": [
                f"https://example.invalid/{product}_VV.tif",
                f"http://cumulus.asf.earthdatacloud.nasa.gov/{product}_mask.tif",
            ]
        }
    }

    assert _file_links({}, asf_row) == {}
