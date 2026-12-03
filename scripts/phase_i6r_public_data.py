"""Discover and record an anonymous Digital Earth Africa Sentinel-1 RTC series."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

BUCKET = "deafrica-sentinel-1"
REGION = "af-south-1"
BUCKET_URL = f"https://{BUCKET}.s3.{REGION}.amazonaws.com"
ALLOWED_HOSTS = {"explorer.digitalearth.africa", f"{BUCKET}.s3.{REGION}.amazonaws.com"}
DEFAULT_MAX_BYTES = 1024**3
MAX_METADATA_RESPONSE_BYTES = 2 * 1024**2
USER_AGENT = "JDSR-Phase-I6R/1.0 (public research; no credentials)"


class TransferBudget:
    """Count HTTP response bodies and stop before the frozen transfer limit."""

    def __init__(self, maximum_bytes: int, already_received_bytes: int = 0) -> None:
        if maximum_bytes <= 0 or already_received_bytes < 0 or already_received_bytes > maximum_bytes:
            raise ValueError("invalid transfer budget")
        self.maximum_bytes = maximum_bytes
        self.received_bytes = already_received_bytes

    @property
    def remaining_bytes(self) -> int:
        return self.maximum_bytes - self.received_bytes

    def reserve_request(self, maximum_response_bytes: int) -> None:
        if maximum_response_bytes < 0 or self.remaining_bytes < maximum_response_bytes:
            raise RuntimeError("transfer budget reserve is too small for the next bounded request")

    def consume(self, count: int) -> None:
        if count < 0 or count > self.remaining_bytes:
            raise RuntimeError("frozen network transfer limit would be exceeded")
        self.received_bytes += count


def sanitize_url_for_log(url: str) -> str:
    """Return a URL without user info, query parameters, or fragments."""
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        raise ValueError("URL must include a scheme and host")
    host = parts.hostname.lower()
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme.lower(), host, parts.path, "", ""))


def source_asset_url(href: str) -> str:
    """Convert a DE Africa public S3 href to an unsigned regional HTTPS URL."""
    parts = urlsplit(href)
    if parts.scheme != "s3" or parts.netloc != BUCKET or parts.query or parts.fragment:
        raise ValueError("only the public DE Africa bucket may be read by this acquisition helper")
    key = parts.path.lstrip("/")
    if not key or ".." in key.split("/"):
        raise ValueError("invalid DE Africa S3 object key")
    return f"{BUCKET_URL}/{quote(key, safe='/') }"


def parse_s3_listing(body: bytes) -> list[dict[str, Any]]:
    """Parse one ListObjectsV2 page using the documented S3 XML namespace."""
    root = ET.fromstring(body)
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    objects = []
    for node in root.findall("s:Contents", ns):
        key = node.findtext("s:Key", namespaces=ns)
        etag = node.findtext("s:ETag", namespaces=ns)
        size = node.findtext("s:Size", namespaces=ns)
        if not key or size is None:
            continue
        objects.append({"key": key, "etag": etag or "", "size": int(size)})
    return objects


def sort_objects_by_key(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Sort S3 object records by their key, never by comparing dictionaries."""
    copied = [dict(record) for record in records]
    if any(not isinstance(record.get("key"), str) for record in copied):
        raise ValueError("every S3 object record must have a string key")
    return sorted(copied, key=lambda record: record["key"])


def _listing_page_state(body: bytes) -> tuple[bool, str | None]:
    root = ET.fromstring(body)
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    truncated = root.findtext("s:IsTruncated", default="false", namespaces=ns).lower() == "true"
    token = root.findtext("s:NextContinuationToken", namespaces=ns)
    if truncated and not token:
        raise ValueError("truncated S3 listing omitted its continuation token")
    return truncated, token


def _fetch_bytes(
    url: str,
    *,
    budget: TransferBudget,
    params: Mapping[str, str] | None = None,
    accept: str = "application/json, application/xml;q=0.9, */*;q=0.1",
    maximum_response_bytes: int = MAX_METADATA_RESPONSE_BYTES,
    timeout_seconds: int = 30,
) -> tuple[bytes, dict[str, Any]]:
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() not in ALLOWED_HOSTS:
        raise ValueError("public fetch host is outside the predeclared allowlist")
    if parts.username or parts.password:
        raise ValueError("userinfo is forbidden in public acquisition URLs")
    # Reserve one extra byte so an over-cap response can be rejected and counted exactly.
    budget.reserve_request(maximum_response_bytes + 1)
    if params:
        url = f"{url}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    try:
        response = urlopen(request, timeout=timeout_seconds)
    except HTTPError as exc:
        raise RuntimeError(f"public request failed with HTTP {exc.code} at {sanitize_url_for_log(url)}") from exc
    except URLError as exc:
        raise RuntimeError(f"public request failed at {sanitize_url_for_log(url)}: {exc.reason}") from exc
    with response:
        status = int(response.status)
        headers = {"content_type": response.headers.get("Content-Type"), "etag": response.headers.get("ETag"), "content_length": response.headers.get("Content-Length")}
        if status != 200:
            raise RuntimeError(f"public request returned HTTP {status} at {sanitize_url_for_log(url)}")
        if headers["content_length"] is not None and int(headers["content_length"]) > maximum_response_bytes:
            raise RuntimeError("public metadata response exceeds the per-request byte cap")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = response.read(min(65536, maximum_response_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            budget.consume(len(chunk))
            if total > maximum_response_bytes:
                raise RuntimeError("public metadata response exceeds the per-request byte cap")
            chunks.append(chunk)
        return b"".join(chunks), {**headers, "status": status, "received_body_bytes": total, "url": sanitize_url_for_log(url)}


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def card4l_source_product_ids(xml_body: bytes) -> list[str]:
    """Extract unique source GRD ProductID values from CARD4L metadata."""
    root = ET.fromstring(xml_body)
    values: list[str] = []
    for element in root.iter():
        value = (element.text or "").strip()
        if _local_name(element.tag) == "ProductID" and value and value not in values:
            values.append(value)
    return values


def _eligible_group_key(item: Mapping[str, Any]) -> tuple[str, str, int, str, str, tuple[str, ...]] | None:
    properties = item.get("properties") or {}
    if properties.get("odc:product") != "s1_rtc":
        return None
    mode = str(properties.get("sar:instrument_mode", "")).upper()
    polarizations = tuple(sorted(str(x).upper() for x in properties.get("sar:polarizations", [])))
    if mode != "IW" or "VV" not in polarizations:
        return None
    platform = str(properties.get("platform", "")).lower()
    direction = str(properties.get("sat:orbit_state", "")).lower()
    region = str(properties.get("odc:region_code", ""))
    orbit = properties.get("sat:relative_orbit")
    if not platform or direction not in {"ascending", "descending"} or not region or orbit is None:
        return None
    try:
        orbit_number = int(orbit)
        acquisition_date = dt.date.fromisoformat(str(properties.get("datetime", ""))[:10])
    except (TypeError, ValueError):
        return None
    if orbit_number < 0 or acquisition_date is None:
        return None
    assets = item.get("assets") or {}
    if not {"vv", "mask"}.issubset(assets):
        return None
    return region, platform, orbit_number, direction, mode, polarizations


def select_time_series(
    items: Iterable[Mapping[str, Any]], *, minimum_dates: int = 12, selection_count: int = 12
) -> list[dict[str, Any]]:
    """Select evenly spaced dates from one coherent same-orbit IW/VV group."""
    if minimum_dates < 1 or selection_count < minimum_dates:
        raise ValueError("selection_count must be at least minimum_dates")
    groups: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = {}
    for item in items:
        key = _eligible_group_key(item)
        if key is None:
            continue
        properties = item["properties"]
        day = str(properties["datetime"])[:10]
        bucket = groups.setdefault(key, {})
        previous = bucket.get(day)
        if previous is None or str(item.get("id", "")) < str(previous.get("id", "")):
            bucket[day] = item
    eligible = []
    for key, by_day in groups.items():
        ordered = [by_day[day] for day in sorted(by_day)]
        if len(ordered) >= minimum_dates:
            eligible.append((key, ordered))
    if not eligible:
        raise ValueError(f"no same-platform, IW, VV, relative-orbit group has {minimum_dates} distinct dates")
    # Prefer the longest coherent series; lexical group order resolves equal-size ties.
    _, candidates = min(eligible, key=lambda pair: (-len(pair[1]), pair[0]))
    count = min(selection_count, len(candidates))
    indices = [math.floor(i * (len(candidates) - 1) / (count - 1) + 0.5) for i in range(count)] if count > 1 else [0]
    return [dict(candidates[index]) for index in indices]


def assign_split_roles(items: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Apply the frozen chronological 2-input/5-reference-A/5-reference-B split."""
    ordered = sorted(items, key=lambda item: (str((item.get("properties") or {}).get("datetime", "")), str(item.get("id", ""))))
    if len(ordered) != 12:
        raise ValueError("the frozen independent role split requires exactly 12 items")
    ids = [str(item.get("id", "")) for item in ordered]
    dates = [str((item.get("properties") or {}).get("datetime", ""))[:10] for item in ordered]
    if any(not value for value in ids) or len(set(ids)) != 12 or len(set(dates)) != 12:
        raise ValueError("all 12 split members must have unique IDs and acquisition dates")
    return {
        "input": [ids[0], ids[11]],
        "reference_A": [ids[i] for i in (1, 3, 5, 7, 9)],
        "reference_B": [ids[i] for i in (2, 4, 6, 8, 10)],
    }


def _sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _write_exclusive(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(body)


def append_access_record(path: str | Path, record: Mapping[str, Any]) -> None:
    """Append one complete, flushed JSONL access record without replacing prior evidence."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(record), ensure_ascii=False, sort_keys=True, allow_nan=False)
    with destination.open("a", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
        stream.flush()


CANDIDATE_CSV_FIELDS = [
    "item_id", "role", "acquisition_utc", "platform", "relative_orbit", "orbit_direction",
    "instrument_mode", "polarizations", "region_code", "epsg", "source_grd_product_ids", "raster_acquired",
]


def write_candidate_csv(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Write the stable tabular projection, excluding nested manifest-only fields."""
    destination = Path(path)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CANDIDATE_CSV_FIELDS)
        writer.writeheader()
        for row in records:
            projected = {field: row.get(field) for field in CANDIDATE_CSV_FIELDS}
            projected["polarizations"] = json.dumps(projected["polarizations"], ensure_ascii=False)
            projected["source_grd_product_ids"] = json.dumps(projected["source_grd_product_ids"], ensure_ascii=False)
            writer.writerow(projected)


def discover_tile_year(
    *, tile: str, year: int, output_dir: str | Path, budget: TransferBudget
) -> dict[str, Any]:
    """Fetch year listing and metadata sidecars; do not read raster assets."""
    if not re.fullmatch(r"[NS]\d{2}[EW]\d{3}", tile) or not (2018 <= int(year) <= 2100):
        raise ValueError("tile or year is invalid")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    access_log_path = destination / "access_log.jsonl"
    with access_log_path.open("x", encoding="utf-8"):
        pass
    prefix = f"s1_rtc/{tile}/{int(year)}/"
    objects: list[dict[str, Any]] = []
    continuation = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if continuation:
            params["continuation-token"] = continuation
        body, response_info = _fetch_bytes(f"{BUCKET_URL}/", budget=budget, params=params, accept="application/xml")
        objects.extend(parse_s3_listing(body))
        append_access_record(access_log_path, {"kind": "anonymous_s3_list_objects_v2", "query": params, **response_info, "sha256": _sha256(body)})
        truncated, continuation = _listing_page_state(body)
        if not truncated:
            break
    metadata_objects = sort_objects_by_key(obj for obj in objects if obj["key"].endswith("_metadata.json"))
    if not metadata_objects:
        raise ValueError(f"no STAC metadata sidecars found under {prefix}")
    items: list[dict[str, Any]] = []
    metadata_records: list[dict[str, Any]] = []
    for object_record in metadata_objects:
        url = f"{BUCKET_URL}/{quote(object_record['key'], safe='/')}"
        body, info = _fetch_bytes(url, budget=budget, maximum_response_bytes=MAX_METADATA_RESPONSE_BYTES)
        item = json.loads(body)
        if item.get("type") != "Feature":
            raise ValueError(f"metadata sidecar is not a STAC Item: {object_record['key']}")
        properties = item.get("properties") or {}
        if properties.get("odc:product") != "s1_rtc" or properties.get("odc:region_code") != tile:
            raise ValueError(f"STAC sidecar does not match the requested DE Africa tile/product: {object_record['key']}")
        item_id = str(item.get("id", ""))
        if not item_id or not re.fullmatch(r"[A-Za-z0-9_.-]+", item_id):
            raise ValueError("STAC item ID contains unsupported characters")
        relative = f"metadata/stac_{item_id}.json"
        _write_exclusive(destination / relative, body)
        append_access_record(access_log_path, {"kind": "stac_item_metadata_sidecar", "object_key": object_record["key"], **info, "sha256": _sha256(body), "saved_path": relative})
        items.append(item)
        metadata_records.append({"item": item, "metadata_sha256": _sha256(body), "metadata_path": relative, "metadata_object": object_record})
    selected = select_time_series(items)
    roles = assign_split_roles(selected)
    selected_by_id = {item["id"]: item for item in selected}
    source_ids: dict[str, list[str]] = {}
    selected_records: list[dict[str, Any]] = []
    for item_id, role in [(item_id, role) for role, ids in roles.items() for item_id in ids]:
        item = selected_by_id[item_id]
        metadata_asset = item["assets"].get("metadata") or {}
        href = metadata_asset.get("href")
        if not href:
            raise ValueError(f"CARD4L metadata asset is absent for {item_id}")
        url = source_asset_url(str(href))
        body, info = _fetch_bytes(url, budget=budget, accept="application/xml")
        source_ids[item_id] = card4l_source_product_ids(body)
        relative = f"metadata/card4l_{item_id}.xml"
        _write_exclusive(destination / relative, body)
        append_access_record(access_log_path, {"kind": "card4l_metadata", "item_id": item_id, "url": sanitize_url_for_log(url), **info, "sha256": _sha256(body), "saved_path": relative})
        record = next(x for x in metadata_records if x["item"]["id"] == item_id)
        props = item["properties"]
        assets = item["assets"]
        selected_records.append({
            "item_id": item_id,
            "role": role,
            "acquisition_utc": props.get("datetime"),
            "platform": props.get("platform"),
            "relative_orbit": props.get("sat:relative_orbit"),
            "orbit_direction": props.get("sat:orbit_state"),
            "instrument_mode": props.get("sar:instrument_mode"),
            "polarizations": props.get("sar:polarizations"),
            "region_code": props.get("odc:region_code"),
            "epsg": props.get("proj:epsg"),
            "source_grd_product_ids": source_ids[item_id],
            "assets": {key: {"href": sanitize_url_for_log(source_asset_url(str(assets[key]["href"]))), "type": assets[key].get("type"), "etag": next((obj["etag"] for obj in objects if obj["key"] == str(assets[key]["href"]).removeprefix(f"s3://{BUCKET}/")), None)} for key in ("vv", "mask", "angle", "area") if key in assets and assets[key].get("href")},
            "metadata_sidecar": {"path": record["metadata_path"], "sha256": record["metadata_sha256"]},
            "card4l_sidecar": {"path": relative, "sha256": _sha256(body)},
            "raster_acquired": False,
        })
    manifest = {
        "schema_version": 1,
        "status": "METADATA_CANDIDATES_SELECTED_RASTER_NOT_READ",
        "source": {"catalog": "https://explorer.digitalearth.africa/stac/", "collection_id": "s1_rtc", "bucket": BUCKET, "region": REGION, "prefix": prefix, "anonymous_access": True},
        "candidate_item_count": len(items),
        "selected_item_count": len(selected),
        "selection_group": {key: selected[0]["properties"].get(key) for key in ("platform", "sar:instrument_mode", "sat:relative_orbit", "sat:orbit_state", "odc:region_code")},
        "split_roles": roles,
        "items": selected_records,
        "protected_access": {"test_pixels_or_metrics_accessed": False, "historical_confirmation_accessed": False, "raster_pixels_read": False},
        "received_body_bytes_total_including_prior": budget.received_bytes,
        "network_transfer_limit_bytes": budget.maximum_bytes,
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    _write_exclusive(destination / "candidate_manifest.json", encoded)
    write_candidate_csv(destination / "candidate_manifest.csv", selected_records)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="查询 Digital Earth Africa 公开 Sentinel-1 RTC 元数据，不读取栅格像元。")
    parser.add_argument("--tile", required=True)
    parser.add_argument("--year", required=True, type=int)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-transfer-bytes", type=int, default=DEFAULT_MAX_BYTES)
    parser.add_argument("--already-received-bytes", type=int, default=0)
    args = parser.parse_args(argv)
    budget = TransferBudget(args.max_transfer_bytes, args.already_received_bytes)
    started = time.monotonic()
    try:
        manifest = discover_tile_year(tile=args.tile, year=args.year, output_dir=args.output_dir, budget=budget)
    except (OSError, ValueError, RuntimeError, ET.ParseError, json.JSONDecodeError) as exc:
        print(f"元数据发现失败：{exc}", file=sys.stderr)
        return 2
    elapsed = time.monotonic() - started
    print(json.dumps({"candidate_item_count": manifest["candidate_item_count"], "selected_item_count": manifest["selected_item_count"], "selection_group": manifest["selection_group"], "received_body_bytes_total_including_prior": budget.received_bytes, "elapsed_seconds": round(elapsed, 3), "status": manifest["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
