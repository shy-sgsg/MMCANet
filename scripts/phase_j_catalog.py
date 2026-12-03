"""Metadata-only search and deterministic series screening for Phase J."""

from __future__ import annotations

import hashlib
import json
import math
import argparse
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlencode

from phase_j_public_data import PublicCOGDownloader, TransferBudget, validate_public_https_url


def region_code_for_bbox(bbox: list[float] | tuple[float, ...]) -> str:
    if len(bbox) != 4:
        raise ValueError("bbox must contain west, south, east, north")
    west, south, east, north = map(float, bbox)
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("bbox coordinates are invalid")
    lon_center, lat_center = (west + east) / 2, (south + north) / 2
    lat_degree = math.ceil(abs(lat_center)) if lat_center < 0 else math.floor(lat_center)
    lon_degree = math.ceil(abs(lon_center)) if lon_center < 0 else math.floor(lon_center)
    lat_tag = f"{'S' if lat_center < 0 else 'N'}{lat_degree:02d}"
    lon_tag = f"{'W' if lon_center < 0 else 'E'}{lon_degree:03d}"
    return lat_tag + lon_tag


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("STAC datetime must include a timezone")
    return parsed.astimezone(timezone.utc)


def _candidate_window(group: list[dict[str, Any]], requested: int) -> list[dict[str, Any]]:
    if len(group) <= requested:
        return group
    windows = (group[index : index + requested] for index in range(len(group) - requested + 1))
    return min(windows, key=lambda rows: (( _parse_datetime(rows[-1]["properties"]["datetime"]) - _parse_datetime(rows[0]["properties"]["datetime"])).total_seconds(), -_parse_datetime(rows[-1]["properties"]["datetime"]).timestamp()))


def select_series(
    items: list[dict[str, Any]],
    *,
    expected_region_code: str,
    preferred_count: int = 32,
    minimum_count: int = 24,
) -> dict[str, Any]:
    if minimum_count <= 0 or preferred_count < minimum_count:
        raise ValueError("date-count thresholds are invalid")
    groups: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = {}
    for item in items:
        props = item.get("properties", {})
        assets = item.get("assets", {})
        if props.get("odc:region_code", props.get("cubedash:region_code")) != expected_region_code:
            continue
        if not {"vv", "mask"}.issubset(assets):
            continue
        if str(props.get("sar:instrument_mode", "")).upper() != "IW":
            continue
        if "VV" not in {str(value).upper() for value in props.get("sar:polarizations", [])}:
            continue
        platform = str(props.get("platform", "")).lower()
        orbit_state = str(props.get("sat:orbit_state", "")).lower()
        relative_orbit = props.get("sat:relative_orbit")
        stamp = props.get("datetime") or props.get("start_datetime")
        if not platform or orbit_state not in {"ascending", "descending"} or relative_orbit is None or not stamp:
            continue
        try:
            instant = _parse_datetime(str(stamp))
        except (TypeError, ValueError):
            continue
        group_key = platform, orbit_state, int(relative_orbit)
        groups.setdefault(group_key, {})[instant.isoformat()] = item

    ranked: list[tuple[tuple[Any, ...], tuple[str, str, int], list[dict[str, Any]], int]] = []
    for key, by_date in groups.items():
        ordered = sorted(by_date.values(), key=lambda item: _parse_datetime(item["properties"].get("datetime") or item["properties"]["start_datetime"]))
        target = preferred_count if len(ordered) >= preferred_count else minimum_count
        if len(ordered) < minimum_count:
            continue
        selected = _candidate_window(ordered, target)
        span_days = (_parse_datetime(selected[-1]["properties"]["datetime"]) - _parse_datetime(selected[0]["properties"]["datetime"])).total_seconds() / 86400
        platform_rank = 0 if key[0] == "sentinel-1a" else 1 if key[0] == "sentinel-1c" else 2
        ranked.append(((-len(selected), span_days, platform_rank, key[1], key[2]), key, selected, len(ordered)))

    if not ranked:
        return {"status": "insufficient_dates", "expected_region_code": expected_region_code, "eligible_count": 0, "selected_count": 0, "items": []}
    _, (platform, orbit_state, relative_orbit), selected, eligible_count = min(ranked, key=lambda row: row[0])
    times = [_parse_datetime(item["properties"]["datetime"]) for item in selected]
    missing_days = [(right - left).total_seconds() / 86400 for left, right in zip(times, times[1:])]
    return {
        "status": "candidate",
        "expected_region_code": expected_region_code,
        "platform": platform,
        "orbit_state": orbit_state,
        "relative_orbit": relative_orbit,
        "eligible_count": eligible_count,
        "selected_count": len(selected),
        "selected_start": times[0].isoformat().replace("+00:00", "Z"),
        "selected_end": times[-1].isoformat().replace("+00:00", "Z"),
        "span_days": (times[-1] - times[0]).total_seconds() / 86400,
        "maximum_gap_days": max(missing_days, default=0.0),
        "dates": [time.isoformat().replace("+00:00", "Z") for time in times],
        "items": selected,
    }


def assign_temporal_roles(
    items: list[dict[str, Any]],
    *,
    seed: int,
    counts: Mapping[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Assign independent Q/A/B/I dates, balanced across early and late time halves."""
    import numpy as np

    ordered = sorted(items, key=lambda item: _parse_datetime(item["properties"]["datetime"]))
    if counts is None:
        counts = {"Q": 8, "A": 11, "B": 11, "I": 2} if len(ordered) == 32 else {"Q": 6, "A": 8, "B": 8, "I": 2}
    if sum(int(value) for value in counts.values()) != len(ordered) or set(counts) != {"Q", "A", "B", "I"}:
        raise ValueError("role counts must partition every selected date into Q/A/B/I")
    if len(ordered) not in {24, 32}:
        raise ValueError("Phase J role assignment requires 24 or 32 dates")
    half_size = len(ordered) // 2
    first_rng = np.random.default_rng(int(seed))
    assignment: dict[int, str] = {}
    if len(ordered) == 32:
        quotas = [({"Q": 4, "A": 6, "B": 5, "I": 1}), ({"Q": 4, "A": 5, "B": 6, "I": 1})]
    else:
        quotas = [({"Q": 3, "A": 4, "B": 4, "I": 1}), ({"Q": 3, "A": 4, "B": 4, "I": 1})]
    for half_index, start in enumerate((0, half_size)):
        indexes = np.arange(start, start + half_size)
        shuffled = first_rng.permutation(indexes).tolist()
        cursor = 0
        for role in ("Q", "I", "A", "B"):
            for index in shuffled[cursor : cursor + quotas[half_index][role]]:
                assignment[int(index)] = role
            cursor += quotas[half_index][role]
    if {role: list(assignment.values()).count(role) for role in "QABI"} != {key: int(value) for key, value in counts.items()}:
        raise AssertionError("frozen role quotas do not match the requested partition")
    return [
        {
            "role": assignment[index],
            "date": item["properties"]["datetime"],
            "item_id": item.get("id"),
            "vv_href": item["assets"]["vv"]["href"],
            "mask_href": item["assets"]["mask"]["href"],
        }
        for index, item in enumerate(ordered)
    ]


def _query_url(endpoint: str, collection: str, bbox: list[float], datetime_range: str, limit: int) -> str:
    query = urlencode({
        "collections": collection,
        "bbox": ",".join(map(str, bbox)),
        "datetime": datetime_range,
        "limit": str(limit),
    })
    return f"{endpoint.rstrip('/')}/search?{query}"


def run_catalog_search(
    downloader: PublicCOGDownloader,
    plan: Mapping[str, Any],
    *,
    maximum_pages_per_region: int = 8,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    endpoint = str(plan["endpoint"])
    datetime_range = str(plan["datetime"])
    limit = int(plan["query_limit"])
    regions: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "schema_version": "1.0",
        "collection": plan["collection"],
        "datetime": datetime_range,
        "query_limit": limit,
        "plan_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
        "regions": regions,
    }
    if checkpoint_path is not None:
        save_catalog(checkpoint_path, result)
    for candidate in plan["candidate_regions"]:
        expected = region_code_for_bbox(candidate["bbox"])
        next_url = _query_url(endpoint, str(plan["collection"]), candidate["bbox"], datetime_range, limit)
        seen: set[str] = set()
        pages: list[dict[str, Any]] = []
        features: list[dict[str, Any]] = []
        error = None
        pagination_complete = False
        for page_index in range(maximum_pages_per_region):
            try:
                url = validate_public_https_url(next_url)
                if url in seen:
                    raise RuntimeError("STAC pagination repeated a URL")
                seen.add(url)
                body = downloader.fetch_metadata(url, maximum_response_bytes=2 * 1024 * 1024)
                page = json.loads(body)
                if page.get("type") != "FeatureCollection" or not isinstance(page.get("features"), list):
                    raise RuntimeError("STAC search returned a non-FeatureCollection response")
                pages.append({"url": url, "response_bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "feature_count": len(page["features"])})
                features.extend(page["features"])
                next_links = [link.get("href") for link in page.get("links", []) if link.get("rel") == "next"]
                if not next_links:
                    pagination_complete = True
                    break
                next_url = str(next_links[0])
                if checkpoint_path is not None:
                    checkpoint = {**result, "searched_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "pending_region": {"label": candidate["label"], "pages": pages, "features": features, "next_url": next_url}}
                    save_catalog(checkpoint_path, checkpoint)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                break
        if error is None and not pagination_complete:
            error = "page limit reached before STAC pagination completed"
        selection = plan.get("selection", {})
        series = select_series(
            features,
            expected_region_code=expected,
            preferred_count=int(selection.get("preferred_count", 32)),
            minimum_count=int(selection.get("minimum_count", 24)),
        ) if features else {
            "status": "insufficient_dates", "expected_region_code": expected,
            "eligible_count": 0, "selected_count": 0, "items": [],
        }
        region_result = {
            "label": candidate["label"],
            "bbox": candidate["bbox"],
            "proposed_role": candidate["proposed_role"],
            "expected_region_code": expected,
            "pages": pages,
            "feature_count": len(features),
            "raw_features": features,
            "pagination_complete": pagination_complete,
            "search_error": error,
            "series": series,
        }
        regions.append(region_result)
        result = {**result, "searched_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "regions": regions}
        if checkpoint_path is not None:
            save_catalog(checkpoint_path, result)
    return result


def save_catalog(path: str | Path, result: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(target)


def freeze_candidate_catalog(
    plan: Mapping[str, Any], catalog: Mapping[str, Any], *, plan_sha256: str, catalog_sha256: str
) -> dict[str, Any]:
    """Freeze metadata-only 24/32-date series, role assignments, and Q windows."""
    candidate_by_label = {str(row["label"]): row for row in plan["candidate_regions"]}
    groups: list[dict[str, Any]] = []
    centers: list[tuple[str, float, float]] = [
        (str(row["label"]), float(row["center_lat"]), float(row["center_lon"]))
        for row in plan.get("excluded_group_centers", [])
    ]
    minimum_distance_km = float(plan.get("minimum_center_separation_km", 50.0))
    for result in catalog.get("regions", []):
        label = str(result["label"])
        candidate = candidate_by_label.get(label)
        if candidate is None or result.get("search_error") or not result.get("pagination_complete"):
            continue
        series = result.get("series", {})
        if series.get("status") != "candidate" or int(series.get("selected_count", 0)) not in {24, 32}:
            continue
        items = list(series.get("items", []))
        if len(items) != int(series["selected_count"]):
            raise ValueError(f"{label} catalog series item count differs from selected_count")
        region_code = str(result["expected_region_code"])
        lat_tag, lon_tag = region_code[:3], region_code[3:]
        lat_degree = int(lat_tag[1:])
        lon_degree = int(lon_tag[1:])
        center_lat = -lat_degree + 0.5 if lat_tag[0] == "S" else lat_degree + 0.5
        center_lon = -lon_degree - 0.5 if lon_tag[0] == "W" else lon_degree + 0.5
        for other_label, other_lat, other_lon in centers:
            dx = (center_lon - other_lon) * 111.32 * math.cos(math.radians((center_lat + other_lat) / 2.0))
            dy = (center_lat - other_lat) * 111.32
            if math.hypot(dx, dy) < minimum_distance_km:
                raise ValueError(f"candidate group centers overlap: {label} and {other_label}")
        centers.append((label, center_lat, center_lon))

        seed = int.from_bytes(hashlib.sha256(f"{plan_sha256}|{label}".encode("utf-8")).digest()[:4], "big")
        role_rows = assign_temporal_roles(items, seed=seed)
        members = {role: [row for row in role_rows if row["role"] == role] for role in ("Q", "A", "B", "I")}
        q_bboxes = [row.get("bbox") for row in items if row.get("id") in {item["item_id"] for item in members["Q"]}]
        if len(q_bboxes) != len(members["Q"]) or any(not bbox or len(bbox) < 4 for bbox in q_bboxes):
            continue
        west, south = max(float(bbox[0]) for bbox in q_bboxes), max(float(bbox[1]) for bbox in q_bboxes)
        east, north = min(float(bbox[2]) for bbox in q_bboxes), min(float(bbox[3]) for bbox in q_bboxes)
        if not (west < east and south < north):
            continue
        q_center_lon, q_center_lat = (west + east) / 2.0, (south + north) / 2.0
        tile_west = -lon_degree - 1 if lon_tag[0] == "W" else lon_degree
        tile_north = -lat_degree + 1 if lat_tag[0] == "S" else lat_degree + 1
        resolution = 1.0 / 5000.0
        row_center = (tile_north - q_center_lat) / resolution
        col_center = (q_center_lon - tile_west) / resolution
        row_off, col_off = int(round(row_center - 128)), int(round(col_center - 128))
        if min(row_off, col_off) < 0 or row_off + 256 > 5000 or col_off + 256 > 5000:
            continue
        counts = {role: len(members[role]) for role in members}
        expected_counts = {"Q": 8, "A": 11, "B": 11, "I": 2} if len(items) == 32 else {"Q": 6, "A": 8, "B": 8, "I": 2}
        if counts != expected_counts:
            raise ValueError(f"{label} role counts differ from the frozen Phase J design")
        groups.append({
            "label": label,
            "role": candidate["proposed_role"],
            "region_code": region_code,
            "platform": series["platform"],
            "orbit_state": series["orbit_state"],
            "relative_orbit": int(series["relative_orbit"]),
            "instrument_mode": "IW",
            "polarization": "VV",
            "available_unique_dates": int(series["eligible_count"]),
            "date_span_days": float(series["span_days"]),
            "maximum_date_gap_days": float(series["maximum_gap_days"]),
            "pixel_window": {
                "row_off": row_off, "col_off": col_off, "height": 256, "width": 256,
                "selection_rule": "center of the intersection of all frozen Q item STAC bboxes; mapped to the common 5000x5000 EPSG:4326 grid",
            },
            "projection": {"epsg": 4326, "shape": [5000, 5000], "transform": [resolution, 0.0, tile_west, 0.0, -resolution, tile_north]},
            "q_common_center_lonlat": [q_center_lon, q_center_lat],
            "q_common_item_bbox_intersection": [west, south, east, north],
            "roi_rule": "Q-only selection after pixel access; at least three 32x32 homogeneous ROIs covering low/mid/high intensity; A/B/I remain unseen until Q stability and ROI decisions are frozen.",
            "qualification_status": "METADATA_CANDIDATE_NOT_YET_PIXEL_QUALIFIED",
            "role_assignment": {
                "algorithm": "Phase J balanced early/late-half permutation; deterministic seed is first 32 bits of SHA-256(plan SHA | group label)",
                "seed": seed,
                "counts": counts,
                "members": members,
            },
        })
    if not groups:
        raise ValueError("no metadata candidate had a complete series and common Q-window footprint")
    return {
        "schema_version": "1.0",
        "freeze_id": str(plan.get("freeze_id", "PHASE-J-GROUPS-AND-DATES-V3")),
        "frozen_at_utc": str(plan["frozen_at_utc"]),
        "candidate_plan_sha256": plan_sha256,
        "candidate_catalog_sha256": catalog_sha256,
        "candidate_targets": {
            "requested_development": sum(row["proposed_role"] == "development" for row in plan["candidate_regions"]),
            "requested_independent_evaluation": sum(row["proposed_role"] == "evaluation" for row in plan["candidate_regions"]),
            "metadata_candidates_frozen": len(groups),
            "development_candidates": sum(row["role"] == "development" for row in groups),
            "evaluation_candidates": sum(row["role"] == "evaluation" for row in groups),
        },
        "design": {
            "member_count": int(plan.get("selection", {}).get("preferred_count", 24)),
            "role_counts": dict(plan.get("selection", {}).get("role_counts", {"Q": 6, "A": 8, "B": 8, "I": 2})),
        },
        "constraints": [
            "candidate labels are not verified land-cover claims",
            "catalog search and role assignment used STAC metadata only",
            "all candidate centers satisfy the minimum geographic separation check",
            "A/B/I rasters remain unread until Q-based decisions are recorded",
            "J0/J3 qualification thresholds are unchanged; V2 failures remain unchanged",
        ],
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="仅查询公开 DE Africa STAC 元数据并筛选时序")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--protocol", default="protocols/mmcanet_phase_j/j1_public_acquisition_v1_20261203.json")
    parser.add_argument("--run-dir", default="experiments/phase_j_real_sar_reference_pilot_20261203")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan_path, protocol_path, run_dir = Path(args.plan), Path(args.protocol), Path(args.run_dir)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    transfer = protocol["transfer"]
    origin = datetime.fromisoformat(protocol["frozen_at_utc"].replace("Z", "+00:00"))
    seconds_left = origin.timestamp() + float(transfer["overall_deadline_seconds"]) - time.time()
    if seconds_left <= 0:
        raise TimeoutError("overall Phase J wall-clock deadline has elapsed")
    run_dir.mkdir(parents=True, exist_ok=True)
    budget = TransferBudget(
        int(protocol["budget"]["response_body_bytes"]),
        state_path=run_dir / "transfer_budget.json",
    )
    downloader = PublicCOGDownloader(
        budget=budget,
        access_log_path=run_dir / "access_log.jsonl",
        chunk_size=int(transfer["range_chunk_bytes"]),
        connect_timeout_seconds=float(transfer["connect_timeout_seconds"]),
        read_timeout_seconds=float(transfer["read_timeout_seconds"]),
        deadline_monotonic=time.monotonic() + seconds_left,
    )
    output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite catalog output: {output_path}")
    result = run_catalog_search(
        downloader,
        plan,
        maximum_pages_per_region=int(plan["maximum_pages_per_region"]),
        checkpoint_path=output_path,
    )
    result["plan_sha256"] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    save_catalog(output_path, result)
    print(json.dumps({
        "output": str(output_path),
        "regions": len(result["regions"]),
        "successful_searches": sum(row["pagination_complete"] and row["search_error"] is None for row in result["regions"]),
        "eligible_24_date_series": sum(row["series"]["status"] == "candidate" and row["series"]["selected_count"] == 24 for row in result["regions"]),
        "response_body_bytes": budget.received_bytes,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
