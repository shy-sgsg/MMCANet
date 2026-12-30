"""离线独立核验冻结 v1q STAC 候选组、几何覆盖和输出边界。"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from osgeo import ogr

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_geography_candidate_screen_v1q.json")
OUTPUT_ROOT = Path("experiments/phase_l_robust_noisy_supervision_20261216/l5_mpc_geography_candidates_20261218_v1q")
METADATA_PATH = OUTPUT_ROOT / "candidate_metadata.json"
MANIFEST_PATH = OUTPUT_ROOT / "metadata_query_manifest.json"
AUDIT_PATH = OUTPUT_ROOT / "candidate_independent_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def haversine_km(a: list[float], b: list[float]) -> float:
    lon1, lat1 = a
    lon2, lat2 = b
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = phi2 - phi1, math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 6371.0088 * 2 * math.atan2(math.sqrt(h), math.sqrt(max(0.0, 1 - h)))


def geometry_contains_aoi(geometry: dict[str, Any], center: list[float], half_width_km: float = 5.0) -> bool:
    lon, lat = center
    dlat = half_width_km / 110.574
    dlon = half_width_km / (111.320 * max(0.1, math.cos(math.radians(lat))))
    footprint = ogr.CreateGeometryFromJson(json.dumps(geometry, separators=(",", ":")))
    ring = ogr.Geometry(ogr.wkbLinearRing)
    for x, y in (
        (lon - dlon, lat - dlat), (lon + dlon, lat - dlat),
        (lon + dlon, lat + dlat), (lon - dlon, lat + dlat),
        (lon - dlon, lat - dlat),
    ):
        ring.AddPoint(float(x), float(y))
    aoi = ogr.Geometry(ogr.wkbPolygon)
    aoi.AddGeometry(ring)
    return bool(footprint and footprint.Contains(aoi))


def forbidden_metadata_present(value: Any) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = str(key).lower()
            if lowered in {"href", "token", "sas_token", "signed_url", "signature"}:
                return True
            if forbidden_metadata_present(child):
                return True
    elif isinstance(value, list):
        return any(forbidden_metadata_present(child) for child in value)
    return False


def main() -> int:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_METADATA_QUERY":
        raise ValueError("v1q protocol status is not frozen")
    if manifest.get("protocol_sha256") != sha256(PROTOCOL_PATH) or metadata.get("status") != "complete" or manifest.get("status") != "complete":
        raise ValueError("metadata query did not complete against the frozen protocol")
    if forbidden_metadata_present(metadata) or forbidden_metadata_present(manifest):
        raise ValueError("persisted metadata unexpectedly contains href or credential fields")
    if len(metadata.get("candidates", [])) != len(protocol["candidate_points"]):
        raise ValueError("candidate count does not match the frozen point list")
    if any(candidate.get("query_status") != "COMPLETE" for candidate in metadata["candidates"]):
        raise ValueError("not all candidate metadata searches completed")
    network = manifest.get("network", {})
    if network.get("asset_requests") != 0 or network.get("cog_reads") != 0 or network.get("retry_count") != 0:
        raise ValueError("asset access, COG read, or retry was recorded")
    limits = protocol["metadata_query_limits"]
    if int(network.get("response_bytes", 0)) > int(limits["total_response_body_max_bytes"]):
        raise ValueError("total STAC response body exceeded the frozen limit")

    selected = metadata.get("selected_metadata_candidates", [])
    if len(selected) < 12:
        raise ValueError("fewer than 12 metadata candidates were selected")
    minimum_distance = math.inf
    selected_source_keys: set[str] = set()
    scene_count = 0
    group_reports = []
    pair_reports = []
    for index, group in enumerate(selected):
        bundle = group["bundle"]
        items = bundle["items"]
        if len(items) != 4 or len({item["date_utc"] for item in items}) != 4:
            raise ValueError(f"candidate {group['candidate_id']} does not have four distinct dates")
        if len({item["platform"] for item in items}) != 1 or len({item["relative_orbit"] for item in items}) != 1:
            raise ValueError(f"candidate {group['candidate_id']} mixes platform or relative orbit")
        if len({item["orbit_state"] for item in items}) != 1 or len({item["instrument_mode"] for item in items}) != 1:
            raise ValueError(f"candidate {group['candidate_id']} mixes orbit direction or instrument mode")
        if len({tuple(item["polarizations"]) for item in items}) != 1 or not {"VV", "VH"}.issubset(items[0]["polarizations"]):
            raise ValueError(f"candidate {group['candidate_id']} lacks a consistent VV/VH pair")
        if len({item["item_id"] for item in items}) != 4:
            raise ValueError(f"candidate {group['candidate_id']} reuses an item")
        dates = [datetime.fromisoformat(item["date_utc"] + "T00:00:00+00:00") for item in items]
        gaps = [(b - a).days for a, b in zip(dates, dates[1:])]
        span = (dates[-1] - dates[0]).days
        if span < 24 or max(gaps) > 36:
            raise ValueError(f"candidate {group['candidate_id']} violates frozen temporal rules")
        keys = [f"{item['platform']}|{item['absolute_orbit']}" for item in items]
        if len(set(keys)) != 4 or set(keys) != set(bundle["source_group_keys"]):
            raise ValueError(f"candidate {group['candidate_id']} has an invalid source-orbit key set")
        if selected_source_keys.intersection(keys):
            raise ValueError(f"candidate {group['candidate_id']} reuses a selected platform/absolute orbit source")
        selected_source_keys.update(keys)
        for item in items:
            if not geometry_contains_aoi(item["geometry"], group["coordinates_lon_lat"]):
                raise ValueError(f"candidate AOI is not inside source footprint: {group['candidate_id']} {item['item_id']}")
            for pol in ("vv", "vh"):
                bands = item[f"{pol}_asset_metadata"]["raster_bands"]
                if not bands or str(bands[0].get("data_type", "")).lower() != "float32" or float(bands[0].get("spatial_resolution", 0)) != 10.0:
                    raise ValueError(f"candidate {group['candidate_id']} lacks float32/10m {pol} metadata")
        scene_count += len(items)
        group_reports.append({
            "candidate_id": group["candidate_id"],
            "coordinates_lon_lat": group["coordinates_lon_lat"],
            "provisional_landcover_hypothesis": group["provisional_landcover_hypothesis"],
            "landcover_status": "NOT_INDEPENDENTLY_VERIFIED",
            "platform": bundle["platform"],
            "relative_orbit": bundle["relative_orbit"],
            "orbit_state": bundle["orbit_state"],
            "dates_utc": [item["date_utc"] for item in items],
            "span_days": span,
            "max_gap_days": max(gaps),
            "source_group_keys": keys,
            "item_ids": [item["item_id"] for item in items],
            "all_four_footprints_cover_10km_square": True,
        })
        for other in selected[:index]:
            distance = haversine_km(group["coordinates_lon_lat"], other["coordinates_lon_lat"])
            minimum_distance = min(minimum_distance, distance)
            if distance < 500.0:
                raise ValueError(f"candidate centers violate 500 km separation: {group['candidate_id']} / {other['candidate_id']}")
            pair_reports.append({"candidate_a": other["candidate_id"], "candidate_b": group["candidate_id"], "distance_km": distance})
    categories = sorted({group["provisional_landcover_hypothesis"] for group in selected})
    if len(categories) < 3:
        raise ValueError("selected provisional categories cover fewer than 3 classes")
    if len({group["candidate_id"] for group in selected}) != len(selected):
        raise ValueError("selected candidate IDs are not unique")

    report = {
        "audit_id": "phase-l-l5-mpc-geography-candidate-independent-audit-v1q",
        "status": "PASS_METADATA_CANDIDATES_ONLY",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "candidate_metadata": METADATA_PATH.as_posix(),
        "candidate_metadata_sha256": sha256(METADATA_PATH),
        "query_manifest": MANIFEST_PATH.as_posix(),
        "query_manifest_sha256": sha256(MANIFEST_PATH),
        "selected_group_count": len(selected),
        "selected_scene_metadata_count": scene_count,
        "provisional_classes": categories,
        "minimum_pairwise_center_distance_km": minimum_distance if math.isfinite(minimum_distance) else None,
        "unique_platform_absolute_orbit_key_count": len(selected_source_keys),
        "all_asset_requests": False,
        "all_cog_reads": False,
        "all_sar_pixel_reads": False,
        "groups": group_reports,
        "pairwise_center_distances": pair_reports,
        "decision_zh": "12个候选组通过STAC元数据、4时相、同组轨道/极化一致、10 km窗口footprint覆盖、500 km中心间隔及source orbit不复用检查；这些仍是metadata候选，不是已验证土地覆盖或已读取像元的数据组。",
    }
    AUDIT_PATH.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "selected_group_count": report["selected_group_count"],
        "scene_metadata_count": scene_count,
        "minimum_pairwise_center_distance_km": report["minimum_pairwise_center_distance_km"],
        "unique_platform_absolute_orbit_key_count": len(selected_source_keys),
        "provisional_classes": categories,
        "audit_path": AUDIT_PATH.as_posix(),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
