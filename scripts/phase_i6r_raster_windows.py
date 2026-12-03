"""Read frozen public DE Africa COG windows without downloading full scenes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window

from scripts.phase_i6r_public_data import append_access_record, sanitize_url_for_log

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_HOST = "deafrica-sentinel-1.s3.af-south-1.amazonaws.com"
ALLOWED_ASSETS = {"vv", "mask", "angle", "area"}


def validate_public_source_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() != ALLOWED_HOST:
        raise ValueError("source must be a public DE Africa HTTPS object")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("credentials, signed query strings, and fragments are forbidden")
    if not parts.path.endswith(".tif"):
        raise ValueError("only frozen GeoTIFF assets may be read")
    return url


def validate_asset_name(asset: str) -> str:
    normalized = asset.lower()
    if normalized not in ALLOWED_ASSETS:
        raise ValueError("asset is outside the frozen asset allowlist")
    return normalized


def write_window_exclusive(path: str | Path, values: np.ndarray, profile: Mapping[str, Any]) -> None:
    """Create one local window GeoTIFF and refuse to replace any prior artifact."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    os.close(descriptor)
    try:
        with rasterio.open(destination, "w", **dict(profile)) as dataset:
            dataset.write(values, 1)
    except Exception:
        # Keep a failed partial file as evidence; the caller must choose a new name to retry.
        raise


def _strict_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def acquire_windows(
    *,
    series_path: Path,
    candidates_path: Path,
    window_path: Path,
    output_dir: Path,
    access_log: Path,
    item_ids: list[str],
    assets: list[str],
) -> list[dict[str, Any]]:
    series = _strict_json(series_path)
    candidates = _strict_json(candidates_path)
    frozen_window = _strict_json(window_path)
    if frozen_window.get("status") != "FROZEN_BEFORE_ANY_RASTER_PIXEL_READ":
        raise ValueError("pixel window is not frozen before raster access")
    if frozen_window.get("protocol_sha256") != series.get("protocol_sha256"):
        raise ValueError("frozen window and series protocol hashes differ")

    member_by_id = {member["item_id"]: member for member in series["chronological_members"]}
    candidate_by_id = {item["item_id"]: item for item in candidates["items"]}
    if len(set(item_ids)) != len(item_ids) or any(item_id not in member_by_id for item_id in item_ids):
        raise ValueError("requested item IDs must be unique members of the frozen series")
    if not assets:
        raise ValueError("at least one frozen asset is required")
    assets = [validate_asset_name(asset) for asset in assets]

    expected_grid = frozen_window["grid"]
    win = frozen_window["window"]
    window = Window(win["col_off"], win["row_off"], win["width"], win["height"])
    records: list[dict[str, Any]] = []
    for item_id in item_ids:
        member = member_by_id[item_id]
        candidate = candidate_by_id[item_id]
        for asset in assets:
            metadata = candidate["assets"][asset]
            url = validate_public_source_url(metadata["href"])
            etag = metadata.get("etag")
            if not etag or "\r" in etag or "\n" in etag:
                raise ValueError("asset ETag is missing or malformed")
            destination = output_dir / f"{item_id}_{asset.upper()}.tif"
            if destination.exists():
                raise FileExistsError(destination)

            # Keep GDAL's default HEAD probe enabled; disabling it caused an unbounded 200 GET.
            with rasterio.Env(
                CPL_VSIL_CURL_USE_HEAD="YES",
                CPL_VSIL_CURL_CACHE_SIZE="16777216",
                GDAL_HTTP_HEADERS=f"If-Match: {etag}",
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            ):
                with rasterio.open(url) as source:
                    if source.width != expected_grid["width"] or source.height != expected_grid["height"]:
                        raise ValueError(f"source dimensions differ from frozen grid: {item_id}/{asset}")
                    if source.crs.to_string() != expected_grid["crs"]:
                        raise ValueError(f"source CRS differs from frozen grid: {item_id}/{asset}")
                    if not np.allclose(tuple(source.transform)[:6], expected_grid["transform"][:6], rtol=0, atol=1e-12):
                        raise ValueError(f"source affine differs from frozen grid: {item_id}/{asset}")
                    values = source.read(1, window=window, masked=False)
                    profile = source.profile.copy()
                    profile.update(
                        driver="GTiff",
                        width=int(win["width"]),
                        height=int(win["height"]),
                        count=1,
                        dtype=str(values.dtype),
                        transform=source.window_transform(window),
                        tiled=True,
                        blockxsize=256,
                        blockysize=256,
                        compress="deflate",
                    )
                    source_transform = list(source.transform)[:6]
                    source_nodata = source.nodata

            write_window_exclusive(destination, values, profile)
            finite = np.isfinite(values)
            record: dict[str, Any] = {
                "schema_version": 1,
                "status": "WINDOW_ACQUIRED",
                "item_id": item_id,
                "acquisition_utc": member["date"],
                "role": member["role"],
                "asset": asset.upper(),
                "source_asset_href_redacted": sanitize_url_for_log(url),
                "source_etag": etag,
                "source_object_size_bytes": None,
                "received_body_bytes": None,
                "http_byte_accounting": "pending_gdal_curl_log_parse",
                "window": win,
                "crs": expected_grid["crs"],
                "source_affine_transform": source_transform,
                "local_affine_transform": list(profile["transform"])[:6],
                "local_path": str(destination),
                "local_size_bytes": destination.stat().st_size,
                "local_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                "dtype": str(values.dtype),
                "nodata": "NaN" if isinstance(source_nodata, float) and math.isnan(source_nodata) else source_nodata,
                "shape": list(values.shape),
                "finite_pixel_count": int(finite.sum()),
                "finite_fraction": float(finite.mean()),
            }
            if asset == "mask":
                unique, counts = np.unique(values, return_counts=True)
                record["value_counts"] = {str(int(value)): int(count) for value, count in zip(unique, counts)}
            else:
                selected = values[finite]
                record["finite_min"] = float(selected.min()) if selected.size else None
                record["finite_max"] = float(selected.max()) if selected.size else None
                record["finite_mean"] = float(selected.mean()) if selected.size else None
                record["finite_percentiles_1_50_99"] = [float(x) for x in np.percentile(selected, [1, 50, 99])] if selected.size else None
            append_access_record(access_log, record)
            records.append(record)
    return records


def main() -> int:
    run_dir = ROOT / "experiments/phase_i6r_deafrica_20261203"
    parser = argparse.ArgumentParser(description="获取已冻结的 DE Africa Sentinel-1 COG 小窗口")
    parser.add_argument("--series", type=Path, default=run_dir / "selected_series_freeze.json")
    parser.add_argument("--candidates", type=Path, default=run_dir / "metadata_selection_v2/candidate_manifest.json")
    parser.add_argument("--window", type=Path, default=run_dir / "pixel_window_freeze.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/phase_i6r_deafrica_20261203")
    parser.add_argument("--access-log", type=Path, default=run_dir / "acquired_windows.jsonl")
    parser.add_argument("--item-id", action="append", dest="item_ids")
    parser.add_argument("--asset", action="append", choices=sorted(ALLOWED_ASSETS), dest="assets")
    args = parser.parse_args()
    series = _strict_json(args.series)
    item_ids = args.item_ids or [member["item_id"] for member in series["chronological_members"]]
    assets = args.assets or ["vv", "mask"]
    records = acquire_windows(
        series_path=args.series,
        candidates_path=args.candidates,
        window_path=args.window,
        output_dir=args.output_dir,
        access_log=args.access_log,
        item_ids=item_ids,
        assets=assets,
    )
    print(json.dumps({"已获取窗口数": len(records), "资产": assets, "条目": item_ids}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
