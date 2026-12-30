"""仅按冻结 v1q 查询 Planetary Computer Sentinel-1 RTC STAC 元数据。"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from osgeo import ogr

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_geography_candidate_screen_v1q.json")
API_BASE = "https://planetarycomputer.microsoft.com/api/stac/v1"
OUTPUT_ROOT = Path("experiments/phase_l_robust_noisy_supervision_20261216/l5_mpc_geography_candidates_20261218_v1q")
METADATA_PATH = OUTPUT_ROOT / "candidate_metadata.json"
MANIFEST_PATH = OUTPUT_ROOT / "metadata_query_manifest.json"
USER_AGENT = "JDSR-Phase-L5-metadata-only-screen/1.0"
NETWORK_COUNTS = {"request_count": 0, "response_bytes": 0}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    earth_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = phi2 - phi1, math.radians(lon2 - lon1)
    value = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return earth_km * 2 * math.atan2(math.sqrt(value), math.sqrt(max(0.0, 1.0 - value)))


def geometry_covers_buffer(geometry: dict[str, Any], lon: float, lat: float, half_width_km: float = 5.0) -> bool:
    footprint = ogr.CreateGeometryFromJson(json.dumps(geometry, separators=(",", ":")))
    if footprint is None:
        return False
    dlat = half_width_km / 110.574
    cosine = max(0.1, math.cos(math.radians(lat)))
    dlon = half_width_km / (111.320 * cosine)
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in (
        (lon - dlon, lat - dlat), (lon + dlon, lat - dlat),
        (lon + dlon, lat + dlat), (lon - dlon, lat + dlat),
        (lon - dlon, lat - dlat),
    ):
        ring.AddPoint(float(x), float(y))
    aoi = ogr.Geometry(ogr.wkbPolygon)
    aoi.AddGeometry(ring)
    return bool(footprint.Contains(aoi))


def absolute_orbit(feature: dict[str, Any]) -> str | None:
    properties = feature.get("properties", {})
    value = properties.get("sat:absolute_orbit")
    if value is not None:
        return str(value)
    item_id = str(feature.get("id", ""))
    pieces = item_id.split("_")
    if len(pieces) >= 9 and re.fullmatch(r"\d{6}", pieces[6]):
        return pieces[6]
    return None


def summarize_feature(feature: dict[str, Any], point: dict[str, Any]) -> dict[str, Any] | None:
    properties = feature.get("properties", {})
    assets = feature.get("assets", {})
    polarizations = sorted({str(p).upper() for p in properties.get("sar:polarizations", [])})
    vv = assets.get("vv")
    vh = assets.get("vh")
    datetime_value = properties.get("datetime")
    geometry = feature.get("geometry")
    if not (
        isinstance(datetime_value, str)
        and properties.get("platform")
        and properties.get("sat:relative_orbit") is not None
        and properties.get("sat:orbit_state") in {"ascending", "descending"}
        and properties.get("sar:instrument_mode") == "IW"
        and {"VV", "VH"}.issubset(polarizations)
        and isinstance(vv, dict)
        and isinstance(vh, dict)
        and isinstance(geometry, dict)
        and geometry_covers_buffer(geometry, point["longitude"], point["latitude"])
    ):
        return None
    vv_bands = vv.get("raster:bands", [])
    vh_bands = vh.get("raster:bands", [])
    if not vv_bands or not vh_bands:
        return None
    if any(str(band.get("data_type", "")).lower() != "float32" for band in (vv_bands[0], vh_bands[0])):
        return None
    if any(float(band.get("spatial_resolution", 0) or 0) != 10.0 for band in (vv_bands[0], vh_bands[0])):
        return None
    return {
        "item_id": feature.get("id"),
        "datetime": datetime_value,
        "date_utc": datetime_value[:10],
        "platform": properties.get("platform"),
        "relative_orbit": int(properties["sat:relative_orbit"]),
        "absolute_orbit": absolute_orbit(feature),
        "datatake_id": properties.get("s1:datatake_id"),
        "orbit_state": properties.get("sat:orbit_state"),
        "instrument_mode": properties.get("sar:instrument_mode"),
        "polarizations": polarizations,
        "processing_level": properties.get("processing:level"),
        "product_type": properties.get("product:type"),
        "bbox": feature.get("bbox"),
        "geometry": geometry,
        "vv_asset_metadata": {"type": vv.get("type"), "raster_bands": vv_bands},
        "vh_asset_metadata": {"type": vh.get("type"), "raster_bands": vh_bands},
    }


def qualifying_bundles(features: list[dict[str, Any]], point: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    matched: list[dict[str, Any]] = []
    for feature in features:
        summary = summarize_feature(feature, point)
        if summary:
            matched.append(summary)
    group_map: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for feature in matched:
        key = (
            feature["platform"], feature["relative_orbit"], feature["orbit_state"],
            feature["instrument_mode"], tuple(feature["polarizations"]),
        )
        group_map.setdefault(key, []).append(feature)
    bundles = []
    for key, group in group_map.items():
        by_date: dict[str, dict[str, Any]] = {}
        for feature in sorted(group, key=lambda f: (f["date_utc"], f["datetime"], f["item_id"])):
            by_date.setdefault(feature["date_utc"], feature)
        dates = sorted(by_date)
        for start in range(max(0, len(dates) - 3)):
            chosen_dates = dates[start:start + 4]
            if len(chosen_dates) != 4:
                continue
            parsed = [datetime.fromisoformat(value + "T00:00:00+00:00") for value in chosen_dates]
            gaps = [(b - a).days for a, b in zip(parsed, parsed[1:])]
            span = (parsed[-1] - parsed[0]).days
            chosen = [by_date[value] for value in chosen_dates]
            source_keys = [f'{feature["platform"]}|{feature["absolute_orbit"]}' for feature in chosen]
            if span < 24 or max(gaps) > 36 or any(feature["absolute_orbit"] is None for feature in chosen) or len(set(source_keys)) != 4:
                continue
            bundles.append({
                "platform": key[0],
                "relative_orbit": key[1],
                "orbit_state": key[2],
                "instrument_mode": key[3],
                "polarizations": list(key[4]),
                "dates_utc": chosen_dates,
                "span_days": span,
                "max_gap_days": max(gaps),
                "source_group_keys": source_keys,
                "items": chosen,
            })
    bundles.sort(key=lambda b: (b["dates_utc"], b["platform"], b["relative_orbit"], b["orbit_state"]))
    return bundles, len(matched)


def request_page(url: str, method: str, body: dict[str, Any] | None, timeout: int, max_bytes: int) -> tuple[int, bytes, dict[str, str]]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != "planetarycomputer.microsoft.com":
        raise ValueError("STAC pagination link left the frozen official host")
    headers = {"Accept": "application/geo+json, application/json", "User-Agent": USER_AGENT}
    data = None
    if method.upper() == "POST":
        headers["Content-Type"] = "application/json"
        data = json.dumps(body or {}, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    try:
        response_context = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError:
        NETWORK_COUNTS["request_count"] += 1
        raise
    with response_context as response:
        raw = response.read(max_bytes + 1)
        NETWORK_COUNTS["request_count"] += 1
        NETWORK_COUNTS["response_bytes"] += len(raw)
        if int(response.status) != 200:
            raise ValueError(f"STAC metadata endpoint returned HTTP {int(response.status)}")
        if len(raw) > max_bytes:
            raise ValueError("STAC page response exceeded frozen byte limit")
        return int(response.status), raw, {"content_type": response.headers.get("Content-Type", "")}


def query_candidate(point: dict[str, Any], protocol: dict[str, Any], remaining_bytes: int) -> tuple[dict[str, Any], int]:
    limits = protocol["metadata_query_limits"]
    payload: dict[str, Any] = {
        "collections": [protocol["source"]["collection_id"]],
        "intersects": {"type": "Point", "coordinates": [point["longitude"], point["latitude"]]},
        "datetime": f"{protocol['time_window_utc'][0]}/{protocol['time_window_utc'][1]}",
        "limit": int(limits["per_candidate_page_size"]),
    }
    url, method, body = f"{API_BASE}/search", "POST", payload
    features: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    total_bytes = 0
    has_more = False
    for page_number in range(int(limits["per_candidate_max_pages"])):
        if page_number:
            time.sleep(float(limits["minimum_request_interval_seconds"]))
        page_cap = min(int(limits["per_candidate_response_body_max_bytes"]), remaining_bytes - total_bytes)
        if page_cap <= 0:
            raise ValueError("total STAC response budget exhausted")
        status, raw, headers = request_page(url, method, body, int(limits["per_request_timeout_seconds"]), page_cap)
        total_bytes += len(raw)
        page = json.loads(raw)
        if not isinstance(page, dict) or not isinstance(page.get("features"), list):
            raise ValueError("STAC response does not contain a FeatureCollection")
        features.extend(feature for feature in page["features"] if isinstance(feature, dict))
        pages.append({"page_number": page_number + 1, "http_status": status, "response_bytes": len(raw), "response_sha256": hashlib.sha256(raw).hexdigest(), "content_type": headers["content_type"], "feature_count": len(page["features"])})
        next_link = next((link for link in page.get("links", []) if link.get("rel") == "next"), None)
        if not next_link:
            break
        if page_number + 1 == int(limits["per_candidate_max_pages"]):
            has_more = True
            break
        url = str(next_link.get("href", ""))
        method = str(next_link.get("method", "GET")).upper()
        next_body = next_link.get("body")
        if method == "POST":
            body = {**payload, **(next_body or {})} if next_link.get("merge", False) else (next_body or payload)
        else:
            body = None
    bundles, matched_count = qualifying_bundles(features, point)
    candidate = {
        "candidate_id": point["candidate_id"],
        "label_zh": point["label_zh"],
        "provisional_landcover_hypothesis": point["provisional_landcover_hypothesis"],
        "coordinates_lon_lat": [point["longitude"], point["latitude"]],
        "query_status": "TRUNCATED_PAGE_LIMIT" if has_more else "COMPLETE",
        "pages": pages,
        "returned_item_count": len(features),
        "metadata_qualified_item_count": matched_count,
        "qualifying_bundle_count": len(bundles) if not has_more else 0,
        "candidate_bundles": bundles[: int(limits["max_candidate_bundles_saved"])] if not has_more else [],
        "selection_status": "PENDING_GLOBAL_SPATIAL_AND_SOURCE_GROUP_CHECK",
    }
    return candidate, total_bytes


def select_groups(candidates: list[dict[str, Any]], points: list[dict[str, Any]], target_count: int, minimum_distance_km: float) -> list[dict[str, Any]]:
    by_id = {candidate["candidate_id"]: candidate for candidate in candidates}
    point_by_id = {point["candidate_id"]: point for point in points}
    categories = ["urban", "agriculture", "forest", "water_or_coastal"]
    rounds: list[dict[str, Any]] = []
    max_per_category = max(sum(point["provisional_landcover_hypothesis"] == category for point in points) for category in categories)
    for round_index in range(max_per_category):
        for category in categories:
            group = [p for p in points if p["provisional_landcover_hypothesis"] == category]
            if round_index < len(group):
                rounds.append(group[round_index])
    selected: list[dict[str, Any]] = []
    used_source_keys: set[str] = set()
    for point in rounds:
        candidate = by_id.get(point["candidate_id"])
        if not candidate or candidate["query_status"] != "COMPLETE" or not candidate["candidate_bundles"]:
            continue
        for bundle in candidate["candidate_bundles"]:
            if any(key in used_source_keys for key in bundle["source_group_keys"]):
                continue
            distance_checks = [
                {"candidate_id": current["candidate_id"], "distance_km": haversine_km(point["longitude"], point["latitude"], current["coordinates_lon_lat"][0], current["coordinates_lon_lat"][1])}
                for current in selected
            ]
            if any(check["distance_km"] < minimum_distance_km for check in distance_checks):
                continue
            selected.append({
                "candidate_id": point["candidate_id"],
                "coordinates_lon_lat": [point["longitude"], point["latitude"]],
                "provisional_landcover_hypothesis": point["provisional_landcover_hypothesis"],
                "metadata_qualification": "CANDIDATE_ONLY_PENDING_INDEPENDENT_LANDCOVER_AND_PIXELS",
                "minimum_distance_checks": distance_checks,
                "bundle": bundle,
            })
            used_source_keys.update(bundle["source_group_keys"])
            candidate["selection_status"] = "SELECTED_METADATA_CANDIDATE"
            if len(selected) >= target_count:
                return selected
            break
        else:
            candidate["selection_status"] = "NOT_SELECTED_SOURCE_OR_SPATIAL_CONFLICT"
    return selected


def main() -> int:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_METADATA_QUERY":
        raise ValueError("v1q protocol is not frozen for metadata query")
    if OUTPUT_ROOT.as_posix() != protocol["output_dir"]:
        raise ValueError("output path does not match v1q protocol")
    if OUTPUT_ROOT.exists():
        raise FileExistsError("v1q output directory already exists; no overwrite/retry")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    NETWORK_COUNTS["request_count"] = 0
    NETWORK_COUNTS["response_bytes"] = 0
    manifest: dict[str, Any] = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "source_code": Path(__file__).as_posix(),
        "source_code_sha256": sha256(Path(__file__)),
        "command": [sys.executable, "scripts/phase_l_l5_mpc_geography_candidate_query_v1q.py"],
        "status": "running",
        "started_utc": started,
        "network": {"request_count": 0, "response_bytes": 0, "retry_count": 0, "asset_requests": 0, "cog_reads": 0},
        "scope_flags": protocol["scope_flags"],
        "candidate_progress": [],
    }
    results: list[dict[str, Any]] = []
    write_json(MANIFEST_PATH, manifest)
    write_json(METADATA_PATH, {"protocol_id": protocol["protocol_id"], "status": "running", "candidates": []})
    failure: dict[str, Any] | None = None
    max_total = int(protocol["metadata_query_limits"]["total_response_body_max_bytes"])
    stop_statuses = set(protocol["metadata_query_limits"]["stop_on_http_status"])
    for point in protocol["candidate_points"]:
        try:
            if manifest["network"]["request_count"]:
                time.sleep(float(protocol["metadata_query_limits"]["minimum_request_interval_seconds"]))
            candidate, response_bytes = query_candidate(point, protocol, max_total - manifest["network"]["response_bytes"])
            results.append(candidate)
            manifest["network"].update(NETWORK_COUNTS)
            manifest["candidate_progress"].append({"candidate_id": point["candidate_id"], "status": candidate["query_status"], "returned_item_count": candidate["returned_item_count"]})
            write_json(METADATA_PATH, {"protocol_id": protocol["protocol_id"], "status": "running", "candidates": results})
            write_json(MANIFEST_PATH, manifest)
        except urllib.error.HTTPError as exc:
            manifest["network"].update(NETWORK_COUNTS)
            failure = {"candidate_id": point["candidate_id"], "failure_type": "HTTPError", "http_status": int(exc.code), "raw_response_saved": False}
            manifest["candidate_progress"].append({"candidate_id": point["candidate_id"], "status": "FAILED_HTTP", "http_status": int(exc.code)})
            if int(exc.code) in stop_statuses:
                break
            results.append({"candidate_id": point["candidate_id"], "query_status": "FAILED_HTTP", "http_status": int(exc.code), "candidate_bundles": [], "selection_status": "NOT_ELIGIBLE"})
            write_json(METADATA_PATH, {"protocol_id": protocol["protocol_id"], "status": "running", "candidates": results})
            write_json(MANIFEST_PATH, manifest)
        except Exception as exc:
            manifest["network"].update(NETWORK_COUNTS)
            failure = {"candidate_id": point["candidate_id"], "failure_type": type(exc).__name__, "failure_message": str(exc) if isinstance(exc, ValueError) else type(exc).__name__, "raw_response_saved": False}
            manifest["candidate_progress"].append({"candidate_id": point["candidate_id"], "status": "FAILED", "failure_type": type(exc).__name__})
            break

    complete_query = failure is None and len(results) == len(protocol["candidate_points"]) and all(item.get("query_status") == "COMPLETE" for item in results)
    selected = select_groups(results, protocol["candidate_points"], target_count=12, minimum_distance_km=500.0) if complete_query else []
    metadata_classes = sorted({item["provisional_landcover_hypothesis"] for item in selected})
    manifest.update({
        "status": "complete" if complete_query else "failed_or_partial",
        "failure": failure,
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection": {
            "target_count": 12,
            "selected_count": len(selected),
            "minimum_center_distance_km": 500.0,
            "provisional_class_count": len(metadata_classes),
            "selected_groups": selected,
            "decision": "METADATA_CANDIDATES_READY_FOR_INDEPENDENT_LANDCOVER_REVIEW" if complete_query and len(selected) >= 12 and len(metadata_classes) >= 3 else "CANDIDATE_SHORTFALL_OR_INCOMPLETE_QUERY",
        },
        "scope_flags": protocol["scope_flags"],
    })
    write_json(METADATA_PATH, {"protocol_id": protocol["protocol_id"], "status": manifest["status"], "candidates": results, "selected_metadata_candidates": selected})
    write_json(MANIFEST_PATH, manifest)
    print(json.dumps({
        "status": manifest["status"],
        "candidate_points_queried": len(results),
        "returned_items": sum(item.get("returned_item_count", 0) for item in results),
        "selected_metadata_candidates": len(selected),
        "provisional_classes": metadata_classes,
        "response_bytes": manifest["network"]["response_bytes"],
        "failure": failure,
    }, ensure_ascii=False, sort_keys=True))
    return 0 if complete_query else 1


if __name__ == "__main__":
    raise SystemExit(main())
