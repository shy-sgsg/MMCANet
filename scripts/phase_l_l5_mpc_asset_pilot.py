"""读取少量公开 Sentinel-1 RTC COG 窗口并生成无凭据清单。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from osgeo import gdal, osr

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_asset_pilot_v1.json")
COLLECTION_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc"
SAS_URL = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
SEARCH_URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
USER_AGENT = "JDSR-Phase-L5-asset-pilot/1.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _request_json(url: str) -> tuple[dict[str, Any], int]:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=45) as response:
        payload = json.load(response)
        if not isinstance(payload, dict):
            raise ValueError("官方 STAC/SAS 接口未返回 JSON 对象")
        return payload, int(response.status)


def _signed_href(href: str, token: str) -> str:
    separator = "&" if "?" in href else "?"
    return href + separator + token.lstrip("?")


def _gdal_dataset(signed_href: str) -> gdal.Dataset:
    gdal.ErrorReset()
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        dataset = gdal.OpenEx(signed_href, gdal.OF_RASTER | gdal.OF_READONLY)
    finally:
        gdal.PopErrorHandler()
    if dataset is None:
        raise OSError("GDAL 无法读取已签名的 RTC COG 资产")
    return dataset


def _window_for_lon_lat(dataset: gdal.Dataset, lon: float, lat: float, width: int, height: int) -> tuple[int, int]:
    source = osr.SpatialReference()
    source.ImportFromWkt(dataset.GetProjectionRef())
    target = osr.SpatialReference()
    target.ImportFromEPSG(4326)
    if hasattr(source, "SetAxisMappingStrategy"):
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(target, source)
    x, y, _ = transform.TransformPoint(float(lon), float(lat))
    inverse = gdal.InvGeoTransform(dataset.GetGeoTransform())
    if inverse is None:
        raise ValueError("RTC COG 仿射变换不可逆")
    pixel, line = gdal.ApplyGeoTransform(inverse, x, y)
    xoff = int(round(pixel - width / 2))
    yoff = int(round(line - height / 2))
    if xoff < 0 or yoff < 0 or xoff + width > dataset.RasterXSize or yoff + height > dataset.RasterYSize:
        raise ValueError("固定坐标窗口超出 RTC COG 栅格范围")
    return xoff, yoff


def _clean_asset_metadata(asset: Mapping[str, Any]) -> dict[str, Any]:
    href = str(asset.get("href", ""))
    parsed = urllib.parse.urlsplit(href)
    return {
        "href_without_query_or_fragment": urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", "")),
        "type": asset.get("type"),
        "title": asset.get("title"),
        "roles": asset.get("roles"),
        "raster_bands": asset.get("raster:bands"),
    }


def run_asset_pilot(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_ASSET_READ":
        raise ValueError("L5资产小试点协议必须在读取资产前冻结")
    site = protocol["pilot_site"]
    wanted_ids = set(site["acquisition_ids"])
    root.mkdir(parents=True, exist_ok=False)
    manifest_path = root / "asset_sample_manifest.json"
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "started_utc": started,
        "credential_saved": False,
        "signed_urls_saved": False,
        "training_started": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(manifest_path, record)
    try:
        collection, collection_status = _request_json(COLLECTION_URL)
        if collection.get("id") != protocol["source"]["collection_id"]:
            raise ValueError("實時 STAC collection ID 與凍結協議不一致")
        if collection.get("license") != protocol["source"]["license"]:
            raise ValueError("實時 STAC license 與凍結協議不一致")

        token_record, token_status = _request_json(SAS_URL)
        token = token_record.get("token")
        if not isinstance(token, str) or not token:
            raise PermissionError("匿名 SAS 接口未返回有效讀取令牌")

        query = {
            "collections": protocol["source"]["collection_id"],
            "bbox": ",".join(str(value) for value in site["search_bbox_lon_lat"]),
            "datetime": site["search_datetime_utc"],
            "limit": "1000",
        }
        search_url = SEARCH_URL + "?" + urllib.parse.urlencode(query)
        search, search_status = _request_json(search_url)
        found: dict[str, dict[str, Any]] = {}
        for item in search.get("features", []):
            if item.get("id") in wanted_ids:
                found[str(item["id"])] = item
        if set(found) != wanted_ids:
            raise ValueError("實時 STAC 查詢未返回全部凍結 acquisition ID")

        polarizations = set(site["polarizations"])
        for item_id, item in found.items():
            properties = item.get("properties", {})
            if (
                properties.get("platform") != site["platform"]
                or properties.get("sat:relative_orbit") != site["relative_orbit"]
                or properties.get("sat:orbit_state") != site["orbit_state"]
                or properties.get("sar:instrument_mode") != protocol["source"]["required_mode"]
                or not polarizations.issubset(set(properties.get("sar:polarizations", [])))
            ):
                raise ValueError(f"STAC acquisition 關鍵屬性不符合凍結條件：{item_id}")

        width, height = map(int, protocol["asset_read"]["window_shape_pixels"])
        lon, lat = map(float, site["center_lon_lat"])
        arrays: dict[str, np.ndarray] = {}
        acquisition_records: list[dict[str, Any]] = []
        for item_id in site["acquisition_ids"]:
            item = found[item_id]
            properties = item["properties"]
            pol_records: dict[str, Any] = {}
            for band_name in protocol["asset_read"]["bands"]:
                asset = item.get("assets", {}).get(band_name)
                if not asset or not asset.get("href"):
                    raise FileNotFoundError(f"STAC acquisition 缺少凍結極化資產：{item_id} / {band_name}")
                ds = _gdal_dataset(_signed_href(str(asset["href"]), token))
                if ds.RasterCount != 1:
                    raise ValueError(f"COG 波段數不符合協議：{item_id} / {band_name}")
                band = ds.GetRasterBand(1)
                if band.DataType != gdal.GDT_Float32:
                    raise ValueError(f"COG dtype 不是 float32：{item_id} / {band_name}")
                if int(ds.RasterXSize) <= width or int(ds.RasterYSize) <= height:
                    raise ValueError(f"COG 尺寸小於試點窗口：{item_id} / {band_name}")
                xoff, yoff = _window_for_lon_lat(ds, lon, lat, width, height)
                values = band.ReadAsArray(xoff, yoff, width, height)
                if values is None or values.shape != (height, width) or values.dtype != np.float32:
                    raise ValueError(f"COG 窗口讀取 shape/dtype 不符：{item_id} / {band_name}")
                nodata = band.GetNoDataValue()
                nodata_mask = np.zeros(values.shape, dtype=bool) if nodata is None else values == np.float32(nodata)
                valid = ~nodata_mask
                if not np.isfinite(values[valid]).all():
                    raise FloatingPointError(f"RTC 有效像素包含 NaN 或 Inf：{item_id} / {band_name}")
                if valid.any() and float(values[valid].min()) < 0.0:
                    raise ValueError(f"有效 gamma-naught 像素包含負值：{item_id} / {band_name}")
                key = f"{item_id}__{band_name}"
                arrays[key] = values
                transform = list(ds.GetGeoTransform())
                pol_records[band_name] = {
                    "asset": _clean_asset_metadata(asset),
                    "array_key": key,
                    "dtype": str(values.dtype),
                    "shape": list(values.shape),
                    "nodata": nodata,
                    "valid_fraction": float(valid.mean()),
                    "valid_min": float(values[valid].min()) if valid.any() else None,
                    "valid_median": float(np.median(values[valid])) if valid.any() else None,
                    "valid_max": float(values[valid].max()) if valid.any() else None,
                    "valid_quantiles_01_50_99": np.quantile(values[valid], [0.01, 0.5, 0.99]).tolist() if valid.any() else None,
                    "pixel_window_xy": [xoff, yoff],
                    "center_lon_lat": [lon, lat],
                    "crs_wkt": ds.GetProjectionRef(),
                    "geo_transform": transform,
                    "pixel_spacing_m": [float(np.hypot(transform[1], transform[4])), float(np.hypot(transform[2], transform[5]))],
                    "valid_mask_key": key + "__valid",
                }
                arrays[key + "__valid"] = valid.astype(np.uint8)
                ds = None
            acquisition_records.append({
                "id": item_id,
                "datetime": properties.get("datetime"),
                "platform": properties.get("platform"),
                "relative_orbit": properties.get("sat:relative_orbit"),
                "orbit_state": properties.get("sat:orbit_state"),
                "instrument_mode": properties.get("sar:instrument_mode"),
                "polarizations": properties.get("sar:polarizations"),
                "assets": pol_records,
            })

        sample_path = root / "asset_sample.npz"
        np.savez_compressed(sample_path, **arrays)
        metadata_path = root / "collection_stac_snapshot.json"
        _write_json(metadata_path, collection)
        selected_metadata_path = root / "selected_items_metadata.json"
        selected_metadata = {
            item_id: {
                "id": found[item_id].get("id"),
                "geometry": found[item_id].get("geometry"),
                "properties": found[item_id].get("properties"),
                "assets": {name: _clean_asset_metadata(asset) for name, asset in found[item_id].get("assets", {}).items()},
            }
            for item_id in site["acquisition_ids"]
        }
        _write_json(selected_metadata_path, selected_metadata)
        record.update({
            "status": "complete",
            "collection_http_status": collection_status,
            "anonymous_sas_http_status": token_status,
            "sas_token_received": True,
            "sas_token_written_to_disk": False,
            "sas_expiry_utc": token_record.get("msft:expiry"),
            "search_http_status": search_status,
            "search_item_count": len(search.get("features", [])),
            "site_id": site["site_id"],
            "acquisition_count": len(acquisition_records),
            "acquisitions": acquisition_records,
            "output_sample": {
                "path": sample_path.name,
                "sha256": _sha256(sample_path),
                "size_bytes": sample_path.stat().st_size,
                "array_count": len(arrays),
                "array_keys": sorted(arrays),
            },
            "metadata_files": {
                metadata_path.name: _sha256(metadata_path),
                selected_metadata_path.name: _sha256(selected_metadata_path),
            },
            "source_code_sha256": _sha256(Path(__file__)),
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "gdal": gdal.VersionInfo("--version")},
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(manifest_path, record)
        return record
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_type": type(exc).__name__,
            "failure_message": str(exc) if "token" not in str(exc).lower() and "sig=" not in str(exc).lower() else "敏感 URL 已省略",
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(manifest_path, record)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="读取固定的 Planetary Computer Sentinel-1 RTC COG 小窗口")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = run_asset_pilot(args.output_dir)
    print(json.dumps({key: result[key] for key in ("status", "site_id", "acquisition_count", "output_sample", "sas_token_written_to_disk")}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
