"""按 L5 v1a 边界读取一景单极化 Sentinel-1 RTC 窗口。"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from osgeo import _gdal, gdal, osr

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_asset_pilot_v1e_ctypes.json")
COLLECTION_ID = "sentinel-1-rtc"
ITEM_ID = "S1C_IW_GRDH_1SDV_20261217T165948_20261217T170013_010817_015A74_rtc"
BAND_NAME = "vv"
RANGE_SIZE = 65_536
WINDOW_SIZE = 256
TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{COLLECTION_ID}"
ITEM_URL = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{COLLECTION_ID}/items/{ITEM_ID}"
USER_AGENT = "JDSR-Phase-L5-window-probe/1.0"
_GDAL_LIBRARY = ctypes.CDLL(_gdal.__file__)
_VSI_SET_PATH_OPTION = _GDAL_LIBRARY.VSISetPathSpecificOption
_VSI_SET_PATH_OPTION.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p)
_VSI_SET_PATH_OPTION.restype = None
_VSI_CLEAR_PATH_OPTIONS = _GDAL_LIBRARY.VSIClearPathSpecificOptions
_VSI_CLEAR_PATH_OPTIONS.argtypes = (ctypes.c_char_p,)
_VSI_CLEAR_PATH_OPTIONS.restype = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _get_json(url: str) -> tuple[dict[str, Any], int]:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.load(response)
        if not isinstance(body, dict):
            raise ValueError("官方接口未返回 JSON 对象")
        return body, int(response.status)


def _transform_window(dataset: gdal.Dataset, lon: float, lat: float) -> tuple[int, int]:
    source = osr.SpatialReference()
    source.ImportFromWkt(dataset.GetProjectionRef())
    target = osr.SpatialReference()
    target.ImportFromEPSG(4326)
    if hasattr(source, "SetAxisMappingStrategy"):
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(target, source)
    x, y, _ = transform.TransformPoint(lon, lat)
    inverse = gdal.InvGeoTransform(dataset.GetGeoTransform())
    if inverse is None:
        raise ValueError("COG 仿射变换不可逆")
    pixel, line = gdal.ApplyGeoTransform(inverse, x, y)
    xoff = int(round(pixel - WINDOW_SIZE / 2))
    yoff = int(round(line - WINDOW_SIZE / 2))
    if xoff < 0 or yoff < 0 or xoff + WINDOW_SIZE > dataset.RasterXSize or yoff + WINDOW_SIZE > dataset.RasterYSize:
        raise ValueError("固定窗口超出 COG 栅格范围")
    return xoff, yoff


def _run(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(output_dir)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_RETRY":
        raise ValueError("L5 v1e GDAL 路径级查询选项补充尚未冻结")
    if output_dir.as_posix() != protocol["output_dir"]:
        raise ValueError("输出目录与L5 v1e冻结协议不匹配")
    output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = output_dir / "vv_window_manifest.json"
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "item_id": ITEM_ID,
        "band": BAND_NAME,
        "window_shape_pixels": [WINDOW_SIZE, WINDOW_SIZE],
        "range_preflight_limit_bytes": RANGE_SIZE,
        "credential_saved": False,
        "signed_url_saved": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(manifest_path, record)
    started = time.monotonic()
    query_option_cleared = False
    try:
        token_record, token_status = _get_json(TOKEN_URL)
        token = token_record.get("token")
        if not isinstance(token, str) or not token:
            raise PermissionError("匿名 SAS 接口未返回读取令牌")
        item, item_status = _get_json(ITEM_URL)
        properties = item.get("properties", {})
        asset = item.get("assets", {}).get(BAND_NAME)
        if item.get("id") != ITEM_ID or not asset or not asset.get("href"):
            raise ValueError("固定 STAC item 或 VV 资产不可用")
        if properties.get("platform") != "sentinel-1c" or properties.get("sat:relative_orbit") != 44 or properties.get("sat:orbit_state") != "ascending":
            raise ValueError("实时 item 平台/轨道与冻结协议不匹配")
        if properties.get("sar:instrument_mode") != "IW" or not {"VV", "VH"}.issubset(set(properties.get("sar:polarizations", []))):
            raise ValueError("实时 item 模式/极化与冻结协议不匹配")

        href = str(asset["href"])
        parsed_href = urllib.parse.urlsplit(href)
        source_href = urllib.parse.urlunsplit((parsed_href.scheme, parsed_href.netloc, parsed_href.path, "", ""))
        separator = "&" if "?" in source_href else "?"
        signed_href = source_href + separator + token.lstrip("?")
        range_request = urllib.request.Request(
            signed_href,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes=0-{RANGE_SIZE - 1}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            range_response = urllib.request.urlopen(range_request, timeout=30)
        except urllib.error.HTTPError as exc:
            range_response = exc
        with range_response:
            range_status = int(range_response.status)
            content_range = range_response.headers.get("Content-Range")
            header_bytes = range_response.read(RANGE_SIZE + 1) if range_status == 206 else b""
            if (
                range_status != 206
                or not isinstance(content_range, str)
                or not content_range.startswith(f"bytes 0-{RANGE_SIZE - 1}/")
                or len(header_bytes) != RANGE_SIZE
            ):
                raise PermissionError("资产 HTTP Range 未通过 64 KiB 边界检查；未调用 GDAL")
        print("64 KiB HTTP Range 检查通过；开始读取单个 VV 窗口。", flush=True)

        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", "30")
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
        gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "65536")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("VSI_CACHE", "FALSE")
        gdal.SetCacheMax(16 * 1024 * 1024)
        gdal_path = "/vsicurl/" + source_href
        _VSI_SET_PATH_OPTION(
            gdal_path.encode("utf-8"),
            b"VSICURL_QUERY_STRING",
            token.lstrip("?").encode("utf-8"),
        )
        dataset = None
        try:
            try:
                dataset = gdal.OpenEx(gdal_path, gdal.OF_RASTER | gdal.OF_READONLY)
            except RuntimeError:
                raise OSError("VSICURL_QUERY_STRING 方式未能打开 RTC COG") from None
            if dataset is None:
                raise OSError("GDAL 未能打开经 Range 验证的 COG")
            band = dataset.GetRasterBand(1)
            if band.DataType != gdal.GDT_Float32:
                raise ValueError("VV 资产数据类型不是 float32")
            block_size = band.GetBlockSize()
            xoff, yoff = _transform_window(dataset, 13.41, 52.525)
            print("COG 元数据检查完成；正在读取 256×256 像素窗口。", flush=True)
            values = band.ReadAsArray(xoff, yoff, WINDOW_SIZE, WINDOW_SIZE)
            if values is None or values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32:
                raise ValueError("VV 窗口 shape/dtype 不符合冻结合同")
            nodata = band.GetNoDataValue()
            raster_metadata = {
                "crs_wkt": dataset.GetProjectionRef(),
                "geo_transform": list(dataset.GetGeoTransform()),
                "block_size_pixels": [int(block_size[0]), int(block_size[1])],
            }
        finally:
            dataset = None
            _VSI_CLEAR_PATH_OPTIONS(gdal_path.encode("utf-8"))
            query_option_cleared = True
        valid = np.ones(values.shape, dtype=bool) if nodata is None else values != np.float32(nodata)
        if not valid.any() or not np.isfinite(values[valid]).all():
            raise ValueError("窗口有效像素为空或含 NaN/Inf")
        sample_path = output_dir / "vv_window_sample.npz"
        np.savez_compressed(sample_path, vv=values, valid_mask=valid.astype(np.uint8))
        record.update({
            "status": "complete",
            "anonymous_sas_http_status": token_status,
            "item_metadata_http_status": item_status,
            "sas_expiry_utc": token_record.get("msft:expiry"),
            "range_http_status": range_status,
            "range_content_range": content_range,
            "range_body_bytes_read": len(header_bytes),
            "range_body_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "gdal_query_option_name": "VSICURL_QUERY_STRING",
            "gdal_query_option_cleared_after_read": query_option_cleared,
            "cohort_attributes": {
                "datetime": properties.get("datetime"),
                "platform": properties.get("platform"),
                "relative_orbit": properties.get("sat:relative_orbit"),
                "orbit_state": properties.get("sat:orbit_state"),
                "instrument_mode": properties.get("sar:instrument_mode"),
                "polarizations": properties.get("sar:polarizations"),
            },
            "asset": {
                "href_without_query": source_href,
                "type": asset.get("type"),
                "raster_bands": asset.get("raster:bands"),
            },
            "raster": {
                **raster_metadata,
                "pixel_window_xy": [xoff, yoff],
                "pixel_spacing_m": [float(np.hypot(raster_metadata["geo_transform"][1], raster_metadata["geo_transform"][4])), float(np.hypot(raster_metadata["geo_transform"][2], raster_metadata["geo_transform"][5]))],
                "dtype": str(values.dtype),
                "shape": list(values.shape),
                "nodata": nodata,
                "valid_fraction": float(valid.mean()),
                "valid_min": float(values[valid].min()),
                "valid_median": float(np.median(values[valid])),
                "valid_max": float(values[valid].max()),
                "valid_quantiles_01_50_99": np.quantile(values[valid], [0.01, 0.5, 0.99]).tolist(),
            },
            "sample": {"path": sample_path.name, "sha256": _sha256(sample_path), "size_bytes": sample_path.stat().st_size},
            "source_code_sha256": _sha256(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        dataset = None
        _write_json(manifest_path, record)
        print("单窗口读取完成。", flush=True)
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_type": type(exc).__name__,
            "failure_message": str(exc) if "token" not in str(exc).lower() and "sig=" not in str(exc).lower() else "敏感授权内容已省略",
            "gdal_query_option_cleared_after_read": query_option_cleared,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(manifest_path, record)
        raise
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="按L5 v1e路径级查询串合同读取 Sentinel-1 RTC 的单个 VV 窗口")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = _run(Path(args.output_dir))
    print(json.dumps({key: result[key] for key in ("status", "item_id", "sample", "raster")}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
