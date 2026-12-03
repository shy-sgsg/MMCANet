"""Official metadata search and opt-in, credential-safe OPERA RTC-S1 acquisition."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

ASF_ENDPOINT = "https://api.daac.asf.alaska.edu/services/search/param"
CMR_ENDPOINT = "https://cmr.earthdata.nasa.gov/search/granules.json"
DATASET_SHORT_NAME = "OPERA_L2_RTC-S1_V1"
POINT = (-5.129049, 43.269661)  # Sames, Amieva; representative point only, not a boundary.
BURST = "T154-329451-IW2"


class DownloadAttemptError(PermissionError):
    """A failed raster download that retains its per-file diagnostics."""

    def __init__(self, message: str, results: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.results = results


def _get_json(url: str, *, timeout: int = 45) -> Any:
    request = Request(url, headers={"User-Agent": "JDSR-Phase-I-research/1.0", "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _flatten_asf(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if value.get("granuleName") or value.get("productName"):
            found.append(value)
        for child in value.values():
            if isinstance(child, (dict, list)):
                found.extend(_flatten_asf(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_flatten_asf(child))
    return found


def search_asf_candidates(
    *,
    start: str = "2023-01-01T00:00:00Z",
    end: str = "2024-01-01T00:00:00Z",
    burst: str = BURST,
    point: tuple[float, float] = POINT,
) -> list[dict[str, Any]]:
    params = {
        "dataset": "OPERA-S1",
        "processingLevel": "RTC",
        "operaBurstID": burst.replace("-", "_"),
        "intersectsWith": f"point({point[0]} {point[1]})",
        "start": start,
        "end": end,
        "output": "json",
        "maxResults": "100",
    }
    url = f"{ASF_ENDPOINT}?{urlencode(params)}"
    payload = _get_json(url)
    records = _flatten_asf(payload)
    unique: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        opera = row.get("opera") or {}
        burst_id = str(opera.get("operaBurstID", "")).replace("_", "-")
        if burst_id and burst_id != burst:
            continue
        name = str(row.get("productName") or row.get("granuleName") or row.get("fileName") or "")
        start_time = str(row.get("startTime") or "")
        if not name or not start_time:
            continue
        key = (name, start_time)
        previous = unique.get(key)
        if previous is None or str(row.get("processingDate", "")) > str(previous.get("processingDate", "")):
            unique[key] = row
    return sorted(unique.values(), key=lambda row: (str(row.get("startTime", "")), str(row.get("processingDate", ""))))


def query_cmr_product(producer_granule_id: str) -> dict[str, Any] | None:
    params = {
        "short_name": DATASET_SHORT_NAME,
        "page_size": "5",
        "producer_granule_id": producer_granule_id,
    }
    payload = _get_json(f"{CMR_ENDPOINT}?{urlencode(params)}")
    entries = payload.get("feed", {}).get("entry", [])
    if not entries:
        return None
    return max(entries, key=lambda item: str(item.get("updated", "")))


def _file_links(
    entry: Mapping[str, Any],
    asf_row: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Extract only official OPERA COG URLs from CMR/ASF metadata."""
    result: dict[str, str] = {}
    candidates: list[str] = []
    for link in entry.get("links", []):
        if isinstance(link, Mapping):
            candidates.append(str(link.get("href", "")))
    candidates.extend(str(url) for url in entry.get("additionalUrls", []))
    if asf_row is not None:
        opera = asf_row.get("opera") or {}
        if isinstance(opera, Mapping):
            candidates.extend(str(url) for url in opera.get("additionalUrls", []))

    allowed_hosts = {"datapool.asf.alaska.edu", "cumulus.asf.earthdatacloud.nasa.gov"}
    for href in candidates:
        parsed = urlsplit(href)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in allowed_hosts:
            continue
        filename = Path(parsed.path).name
        for layer in ("VV", "VH", "mask"):
            if filename.endswith(f"_{layer}.tif"):
                # Later ASF product links take precedence over legacy CMR aliases.
                result[layer] = href
                break
    return result


def build_candidate_manifest(
    asf_rows: Iterable[Mapping[str, Any]],
    *,
    selected_count: int = 12,
    start: str = "2023-01-01T00:00:00Z",
    end: str = "2024-01-01T00:00:00Z",
) -> dict[str, Any]:
    rows = list(asf_rows)
    # Multiple processing products can represent one acquisition. Preserve the latest product per start time.
    by_acquisition: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        start_time = str(row.get("startTime", ""))
        previous = by_acquisition.get(start_time)
        if previous is None or str(row.get("processingDate", "")) > str(previous.get("processingDate", "")):
            by_acquisition[start_time] = row
    acquisitions = sorted(by_acquisition.values(), key=lambda row: str(row.get("startTime", "")))
    if selected_count > len(acquisitions):
        selected_count = len(acquisitions)
    if selected_count < 1:
        raise ValueError("ASF query returned no candidates")
    # Spread visits across the year while keeping the target count fixed before any image inspection.
    indexes = [round(i * (len(acquisitions) - 1) / max(1, selected_count - 1)) for i in range(selected_count)]
    chosen = [acquisitions[index] for index in sorted(set(indexes))]
    products: list[dict[str, Any]] = []
    for row in chosen:
        name = str(row.get("productName") or row.get("granuleName"))
        cmr = query_cmr_product(name)
        opera = row.get("opera") or {}
        links = _file_links(cmr or {}, row)
        products.append({
            "asf_product_name": name,
            "cmr_id": (cmr or {}).get("id"),
            "acquisition_start_utc": row.get("startTime"),
            "acquisition_stop_utc": row.get("stopTime"),
            "processing_date_utc": row.get("processingDate"),
            "platform": row.get("platform") or row.get("sensor"),
            "mode": row.get("beamMode"),
            "subswath": row.get("subswath"),
            "burst_id": opera.get("operaBurstID"),
            "relative_orbit": row.get("relativeOrbit"),
            "absolute_orbit": row.get("absoluteOrbit"),
            "flight_direction": row.get("flightDirection"),
            "polarizations": row.get("polarization", []),
            "asf_group_id": row.get("groupID"),
            "asf_footprint_wkt": row.get("stringFootprint"),
            "cmr_footprint": (cmr or {}).get("polygons"),
            "cmr_granule_size_mb": (cmr or {}).get("granule_size"),
            "cmr_online_access_flag": (cmr or {}).get("online_access_flag"),
            "download_urls": links,
            "metadata_status": "CMR_MATCH" if cmr else "ASF_ONLY_NO_CMR_MATCH",
            "raster_download_status": "NOT_ATTEMPTED",
            "raster_grid_verified": False,
        })
    return {
        "schema_version": 1,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "query": {
            "asf_endpoint": ASF_ENDPOINT,
            "cmr_endpoint": CMR_ENDPOINT,
            "dataset": "OPERA-S1",
            "processing_level": "RTC",
            "point_lon_lat": list(POINT),
            "point_role": "Sames, Amieva representative point; not municipal boundary",
            "burst_id": BURST,
            "start_utc": start,
            "end_utc_exclusive": end,
            "selection_rule": "Unique acquisition starts sorted by UTC; select 12 evenly spaced records across the query window before image inspection.",
        },
        "product_semantics": {
            "source": "Sentinel-1 IW SLC-derived OPERA Level-2 RTC-S1",
            "radiometry": "gamma0 power; use linear values only after checking raster metadata",
            "native_pixel_spacing_m": 30,
            "spatial_resolution_claim": "30 m posting is not a claim of 30 m independent spatial resolution",
            "speckle_filter_applied": False,
            "source_group": "single burst + relative orbit + descending direction + temporal stack; not 12 independent geographic groups",
        },
        "candidate_count_asf": len(rows),
        "unique_acquisition_count": len(acquisitions),
        "selected_product_count": len(products),
        "products": products,
        "qualification": {
            "metadata_candidates_found": bool(products),
            "representative_point_spatial_filter_used": True,
            "raster_downloaded": False,
            "raster_headers_verified": False,
            "registration_verified": False,
            "temporal_stability_verified": False,
            "reference_members_independent_from_input": False,
            "pilot_qualified": False,
            "blocking_status": "EARTHDATA_AUTH_REQUIRED_FOR_PRODUCT_DOWNLOAD",
        },
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }


def write_candidate_manifest(manifest: Mapping[str, Any], json_path: str | Path, csv_path: str | Path) -> None:
    json_dest, csv_dest = Path(json_path), Path(csv_path)
    if json_dest.exists() or csv_dest.exists():
        raise FileExistsError(json_dest if json_dest.exists() else csv_dest)
    json_dest.parent.mkdir(parents=True, exist_ok=True)
    with json_dest.open("xb") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    fields = [
        "asf_product_name", "cmr_id", "acquisition_start_utc", "acquisition_stop_utc",
        "platform", "mode", "subswath", "burst_id", "relative_orbit", "absolute_orbit",
        "flight_direction", "polarizations", "asf_group_id", "cmr_granule_size_mb",
        "cmr_online_access_flag", "asf_footprint_wkt", "download_urls", "metadata_status",
        "raster_download_status", "raster_grid_verified",
    ]
    with csv_dest.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for product in manifest["products"]:
            row = {key: product.get(key) for key in fields}
            for key in ("polarizations", "download_urls"):
                row[key] = json.dumps(row[key], ensure_ascii=False, sort_keys=True)
            writer.writerow(row)


def download_selected_rasters(
    manifest: Mapping[str, Any],
    destination: str | Path,
    *,
    maximum_bytes: int = 15 * 1024**3,
    layers: tuple[str, ...] = ("VV", "mask"),
) -> list[dict[str, Any]]:
    try:
        import requests
    except ImportError as error:
        raise RuntimeError("downloading requires the existing requests package") from error
    total_estimate = sum(float(product.get("cmr_granule_size_mb") or 0.0) * 1024**2 for product in manifest["products"])
    if total_estimate <= 0 or total_estimate > maximum_bytes:
        raise ValueError(f"candidate stack estimated size is missing or exceeds cap: {total_estimate:.0f} bytes")
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"download directory is not empty: {root}")
    session = requests.Session()  # requests consults the existing netrc on redirects; no credentials are read by this code.
    results: list[dict[str, Any]] = []
    for product in manifest["products"]:
        urls = product.get("download_urls", {})
        for layer in layers:
            url = urls.get(layer)
            if not url:
                results.append({"product": product["asf_product_name"], "layer": layer, "status": "MISSING_URL"})
                continue
            name = url.rsplit("/", 1)[-1]
            final_path = root / name
            partial_path = root / (name + ".part")
            if final_path.exists() or partial_path.exists():
                raise FileExistsError(final_path if final_path.exists() else partial_path)
            record: dict[str, Any] = {"product": product["asf_product_name"], "layer": layer, "url": url, "path": str(final_path)}
            try:
                with session.get(url, stream=True, timeout=(20, 120)) as response:
                    record["http_status"] = response.status_code
                    record["final_url_host"] = response.url.split("/", 3)[2]
                    if response.status_code != 200:
                        record["status"] = "AUTH_OR_HTTP_BLOCK"
                        record["response_text_prefix"] = response.text[:200]
                        raise PermissionError(f"download blocked for {name}: HTTP {response.status_code}")
                    with partial_path.open("xb") as stream:
                        digest = hashlib.sha256()
                        size = 0
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            size += len(chunk)
                            if size > maximum_bytes:
                                raise ValueError("download exceeded configured cap")
                            digest.update(chunk)
                            stream.write(chunk)
                    partial_path.replace(final_path)
                    record.update({"status": "DOWNLOADED", "bytes": size, "sha256": digest.hexdigest()})
                    results.append(record)
            except Exception as error:
                record.setdefault("status", "FAILED")
                record["error"] = f"{type(error).__name__}: {error}"
                results.append(record)
                raise DownloadAttemptError(str(error), results) from error
    return results


def inspect_opera_geotiffs(
    vv_path: str | Path,
    mask_path: str | Path,
    *,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect OPERA VV/mask GeoTIFF metadata and values without assigning semantics."""
    import numpy as np
    from osgeo import gdal, osr

    gdal.UseExceptions()
    vv_file, mask_file = Path(vv_path), Path(mask_path)
    if not vv_file.is_file() or not mask_file.is_file():
        raise FileNotFoundError(vv_file if not vv_file.is_file() else mask_file)

    def open_band(path: Path, role: str) -> tuple[Any, Any, dict[str, Any]]:
        dataset = gdal.Open(path.as_posix(), gdal.GA_ReadOnly)
        if dataset is None:
            raise ValueError(f"{role} is not a readable GDAL raster: {path}")
        if dataset.RasterXSize < 1 or dataset.RasterYSize < 1 or dataset.RasterCount != 1:
            raise ValueError(f"{role} must contain exactly one non-empty raster band")
        geotransform = dataset.GetGeoTransform()
        projection_wkt = dataset.GetProjection()
        if not projection_wkt or geotransform is None or len(geotransform) != 6:
            raise ValueError(f"{role} must contain a CRS and affine transform")
        spatial_reference = osr.SpatialReference()
        if spatial_reference.ImportFromWkt(projection_wkt) != 0:
            raise ValueError(f"{role} CRS WKT could not be parsed")
        band = dataset.GetRasterBand(1)
        values = band.ReadAsArray()
        if values is None or values.shape != (dataset.RasterYSize, dataset.RasterXSize):
            raise ValueError(f"{role} could not be read as one complete 2D band")
        return dataset, band, {
            "path": path.as_posix(),
            "sha256": _sha256_path(path),
            "file_bytes": path.stat().st_size,
            "width": int(dataset.RasterXSize),
            "height": int(dataset.RasterYSize),
            "band_count": int(dataset.RasterCount),
            "data_type": gdal.GetDataTypeName(band.DataType),
            "nodata_value": band.GetNoDataValue(),
            "geotransform": [float(value) for value in geotransform],
            "projection_wkt": projection_wkt,
            "dataset_metadata": dataset.GetMetadata() or {},
            "band_metadata": band.GetMetadata() or {},
            "spatial_reference": spatial_reference,
            "values": values,
        }

    def value_summary(record: dict[str, Any], *, value_counts: bool = False) -> dict[str, Any]:
        values = np.asarray(record["values"])
        finite = np.isfinite(values)
        nodata = record["nodata_value"]
        if nodata is not None:
            if isinstance(nodata, float) and math.isnan(nodata):
                finite &= ~np.isnan(values)
            else:
                finite &= values != nodata
        selected = values[finite]
        if selected.size == 0:
            raise ValueError(f"raster has no finite, non-NoData samples: {record['path']}")
        output = {
            key: value for key, value in record.items()
            if key not in {"spatial_reference", "values"}
        }
        output.update({
            "finite_non_nodata_count": int(selected.size),
            "nonfinite_count": int(np.count_nonzero(~np.isfinite(values))),
            "nodata_count": int(np.count_nonzero(np.isfinite(values) & (values == nodata))) if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)) else 0,
            "finite_min": float(np.min(selected)),
            "finite_max": float(np.max(selected)),
            "finite_mean": float(np.mean(selected, dtype=np.float64)),
            "finite_percentiles_1_50_99": [float(value) for value in np.percentile(selected, [1, 50, 99])],
        })
        if value_counts:
            unique, counts = np.unique(values, return_counts=True)
            output["value_counts"] = {str(value.item() if hasattr(value, "item") else value): int(count) for value, count in zip(unique, counts)}
        return output

    vv_dataset, vv_band, vv_record = open_band(vv_file, "VV")
    mask_dataset, mask_band, mask_record = open_band(mask_file, "mask")
    try:
        vv_srs = vv_record["spatial_reference"]
        mask_srs = mask_record["spatial_reference"]
        same_projection = bool(vv_srs.IsSame(mask_srs))
        same_dimensions = vv_record["width"] == mask_record["width"] and vv_record["height"] == mask_record["height"]
        same_transform = bool(np.allclose(vv_record["geotransform"], mask_record["geotransform"], rtol=0.0, atol=1e-9))
        same_grid = same_projection and same_dimensions and same_transform
        if not same_grid:
            raise ValueError("VV and mask must use the same CRS and affine grid")

        geotransform = vv_record["geotransform"]
        linear_unit_to_m = float(vv_srs.GetLinearUnits()) if vv_srs.IsProjected() else None
        pixel_spacing_m = None if linear_unit_to_m is None else [
            math.hypot(geotransform[1], geotransform[4]) * linear_unit_to_m,
            math.hypot(geotransform[2], geotransform[5]) * linear_unit_to_m,
        ]
        vv = value_summary(vv_record)
        mask = value_summary(mask_record, value_counts=True)
        report = {
            "schema_version": 1,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "status": "METADATA_GRID_AND_VALUE_CHECK_ONLY",
            "qualification_code": {
                "path": Path(__file__).as_posix(),
                "sha256": _sha256_path(Path(__file__)),
            },
            "grid": {
                "same_grid": same_grid,
                "same_projection": same_projection,
                "same_dimensions": same_dimensions,
                "same_affine_transform": same_transform,
                "width": vv_record["width"],
                "height": vv_record["height"],
                "projected_crs": bool(vv_srs.IsProjected()),
                "linear_unit_name": vv_srs.GetLinearUnitsName() if vv_srs.IsProjected() else None,
                "linear_unit_to_m": linear_unit_to_m,
                "pixel_spacing_m": None if pixel_spacing_m is None else [round(value, 9) for value in pixel_spacing_m],
                "pixel_spacing_matches_30m": None if pixel_spacing_m is None else all(math.isclose(value, 30.0, abs_tol=1e-6) for value in pixel_spacing_m),
                "rotation_terms_zero": math.isclose(geotransform[2], 0.0, abs_tol=1e-12) and math.isclose(geotransform[4], 0.0, abs_tol=1e-12),
            },
            "vv": vv,
            "mask": mask,
            "units_status": "UNVERIFIED",
            "mask_semantics_status": "UNVERIFIED",
            "registration_status": "NOT_ASSESSED_FROM_GEOREFERENCE_ONLY",
            "temporal_stability_status": "NOT_ASSESSED",
            "reference_status": "NOT_BUILT",
            "qualification_boundary": "This function checks one-band raster readability, header grid equality, and raw value summaries only. It does not establish radiometric units, interpret mask codes, verify pixel registration, assess temporal stability, or qualify a pilot.",
            "test_set_accessed": False,
            "test_set_used": False,
        }
        if report_path is not None:
            destination = Path(report_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("x", encoding="utf-8") as stream:
                json.dump(report, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
        return report
    finally:
        vv_dataset = None
        vv_band = None
        mask_dataset = None
        mask_band = None


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_download_attempt_report(manifest_path: str | Path, results: list[Mapping[str, Any]]) -> Path:
    source = Path(manifest_path)
    destination = source.with_name(f"{source.stem}_download_attempt.json")
    if destination.exists():
        raise FileExistsError(destination)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump({"results": results}, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--start", default="2023-01-01T00:00:00Z")
    parser.add_argument("--end", default="2024-01-01T00:00:00Z")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--download-dir")
    parser.add_argument("--asf-access-probe-only", action="store_true")
    arguments = parser.parse_args()
    started = time.perf_counter()
    rows = search_asf_candidates(start=arguments.start, end=arguments.end)
    manifest = build_candidate_manifest(rows, selected_count=arguments.count, start=arguments.start, end=arguments.end)
    write_candidate_manifest(manifest, arguments.output_json, arguments.output_csv)
    print(f"ASF metadata rows={len(rows)}; selected acquisitions={manifest['selected_product_count']}; saved={arguments.output_json}")
    if arguments.download_dir:
        try:
            results = download_selected_rasters(manifest, arguments.download_dir)
        except DownloadAttemptError as error:
            report_path = write_download_attempt_report(arguments.output_json, error.results)
            print(f"栅格下载受阻；失败记录已保存到 {report_path}", file=sys.stderr)
            raise SystemExit(2) from error
        report_path = write_download_attempt_report(arguments.output_json, results)
        print(f"下载结果记录已保存到 {report_path}")
        print(f"downloaded files={sum(record.get('status') == 'DOWNLOADED' for record in results)}")
    if arguments.asf_access_probe_only:
        print("ASF API metadata was read only; raster file access must be checked separately.")
    print(f"elapsed_s={time.perf_counter() - started:.1f}")


if __name__ == "__main__":
    main()
