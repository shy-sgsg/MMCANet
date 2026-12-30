"""按冻结 v1s 协议读取跨 3 度瓦片的 WorldCover 站点小窗口。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJ_DATA_CANDIDATE = Path(sys.prefix) / "share" / "proj"
if not os.environ.get("PROJ_DATA") and not os.environ.get("PROJ_LIB") and (_PROJ_DATA_CANDIDATE / "proj.db").is_file():
    os.environ["PROJ_DATA"] = str(_PROJ_DATA_CANDIDATE)
PROJ_DATA_DIRECTORY = os.environ.get("PROJ_DATA") or os.environ.get("PROJ_LIB")

import numpy as np
from osgeo import gdal, osr

from scripts.phase_l_l5_worldcover_site_sampler_v1r import (
    POLL_INTERVAL_SECONDS,
    SS_COMMAND,
    _sha256,
    _socket_receive_snapshot,
    _write_json,
)

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_worldcover_site_classification_v1s.json")
V1R_PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_worldcover_site_classification_v1r.json")
V1R_MANIFEST_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1r/worldcover_site_manifest.json"
)
METADATA_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_geography_candidates_20261218_v1q/candidate_metadata.json"
)
QUERY_MANIFEST_PATH = METADATA_PATH.with_name("metadata_query_manifest.json")
AUDIT_PATH = METADATA_PATH.with_name("candidate_independent_audit.json")
OUTPUT_ROOT = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1s"
)
SITE_MANIFEST_PATH = OUTPUT_ROOT / "worldcover_site_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "worldcover_classification_summary.json"
USER_AGENT = "JDSR-Phase-L5-WorldCover-boundary-aware-sampler/1.0"
PROTOCOL_ID = "phase-l-l5-worldcover-site-classification-v1s"
GRID_RESOLUTION = 1.0 / 12000.0
VALID_CLASSES = {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def _protocol_and_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    v1r = json.loads(V1R_PROTOCOL_PATH.read_text(encoding="utf-8"))
    old_manifest = json.loads(V1R_MANIFEST_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    query_manifest = json.loads(QUERY_MANIFEST_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != PROTOCOL_ID or protocol.get("status") != "FROZEN_BEFORE_V1S_NEW_PIXEL_READS":
        raise ValueError("v1s 协议未冻结或协议标识不匹配")
    if protocol.get("output_dir") != OUTPUT_ROOT.as_posix():
        raise ValueError("v1s 输出目录与冻结协议不匹配")
    if protocol.get("scope_flags_at_v1s_start", {}).get("new_worldcover_pixels_read") is not False:
        raise ValueError("v1s 开始前的新 WorldCover 像元读取标记必须为 false")
    if v1r.get("protocol_id") != "phase-l-l5-worldcover-site-classification-v1r":
        raise ValueError("v1r 历史协议标识异常")
    if _sha256(V1R_MANIFEST_PATH) != protocol["failure_evidence"]["manifest_sha256"]:
        raise ValueError("v1r 失败清单 hash 不匹配；拒绝建立 v1s 派生读取")
    if old_manifest.get("status") != "failed" or old_manifest.get("failure", {}).get("candidate_id") != "AGR-01":
        raise ValueError("v1r 失败状态或 Iowa 候选证据不匹配")
    old_sites = {item.get("candidate_id"): item for item in old_manifest.get("sites", [])}
    if old_sites.get("AGR-01", {}).get("worldcover_pixels_read") is not False:
        raise ValueError("v1r Iowa 候选已有像元读取；禁止对其启动 v1s 读取")
    prior_urban = old_sites.get("URB-01", {})
    if prior_urban.get("status") != "complete" or prior_urban.get("worldcover_pixels_read") is not True:
        raise ValueError("v1r Lisbon 样本不可作为 v1s 的只读继承证据")
    if Path(protocol["carried_forward_site"]["source_protocol"]).as_posix() != V1R_PROTOCOL_PATH.as_posix():
        raise ValueError("继承样本协议路径不是冻结的 v1r 协议")
    if metadata.get("status") != "complete" or query_manifest.get("status") != "complete":
        raise ValueError("v1q 元数据筛选未完整结束")
    expected_hashes = protocol["candidate_evidence_hashes"]
    if (
        _sha256(Path(protocol["candidate_protocol"])) != expected_hashes["candidate_protocol_sha256"]
        or _sha256(METADATA_PATH) != expected_hashes["candidate_metadata_sha256"]
        or _sha256(QUERY_MANIFEST_PATH) != expected_hashes["query_manifest_sha256"]
        or _sha256(AUDIT_PATH) != expected_hashes["candidate_audit_sha256"]
    ):
        raise ValueError("v1q 候选输入 hash 与冻结 v1s 协议不匹配")
    if audit.get("status") != "PASS_METADATA_CANDIDATES_ONLY":
        raise ValueError("v1q 候选元数据审计未通过")
    if any(audit.get(key) is not False for key in ("all_asset_requests", "all_cog_reads", "all_sar_pixel_reads")):
        raise ValueError("v1q 元数据阶段记录了冻结规则禁止的访问")
    network = query_manifest.get("network", {})
    if any(network.get(key) != 0 for key in ("asset_requests", "cog_reads", "retry_count")):
        raise ValueError("v1q 元数据阶段包含资产读取或重试")
    if len(protocol.get("sites", [])) != 12:
        raise ValueError("v1s 站点数必须为冻结的 12")
    selected = metadata.get("selected_metadata_candidates", [])
    audited = audit.get("groups", [])
    v1r_sites = {site["candidate_id"]: site for site in v1r["sites"]}
    if [item.get("candidate_id") for item in selected] != [site["candidate_id"] for site in protocol["sites"]]:
        raise ValueError("v1s 与 v1q 选中候选 ID/顺序不一致")
    if [item.get("candidate_id") for item in audited] != [site["candidate_id"] for site in protocol["sites"]]:
        raise ValueError("v1s 与 v1q 独立审计候选 ID/顺序不一致")
    for site, group, audited_group in zip(protocol["sites"], selected, audited, strict=True):
        lon_lat = [float(site["longitude"]), float(site["latitude"])]
        if group.get("coordinates_lon_lat") != lon_lat or audited_group.get("coordinates_lon_lat") != lon_lat:
            raise ValueError(f"{site['candidate_id']} 坐标与冻结 v1q 元数据不一致")
        old_site = v1r_sites.get(site["candidate_id"])
        if old_site is None or [float(old_site["longitude"]), float(old_site["latitude"])] != lon_lat:
            raise ValueError(f"{site['candidate_id']} 坐标与历史冻结 v1r 不一致")
        for key, expected_value in _derive_site_plan(*lon_lat).items():
            if site.get(key) != expected_value:
                raise ValueError(f"{site['candidate_id']} 冻结的窗口/跨瓦片分段 {key} 与公式不一致")
        if site.get("reuse_v1r_sample") is not (site["candidate_id"] == "URB-01"):
            raise ValueError("v1s 继承标志必须且只能用于 URB-01")
        if audited_group.get("all_four_footprints_cover_10km_square") is not True:
            raise ValueError(f"{site['candidate_id']} 未通过 v1q 四景足迹覆盖核验")
        if len(group.get("bundle", {}).get("items", [])) != 4:
            raise ValueError(f"{site['candidate_id']} 不具备冻结的四时相候选")
    if protocol.get("carried_forward_site", {}).get("candidate_id") != "URB-01":
        raise ValueError("v1s 唯一继承样本不是冻结的 URB-01")
    previous_sample = Path(protocol["carried_forward_site"]["source_sample"])
    if not previous_sample.is_file() or _sha256(previous_sample) != protocol["carried_forward_site"]["source_sample_sha256"]:
        raise ValueError("v1r Lisbon 样本 hash 不匹配")
    if _sha256(V1R_MANIFEST_PATH) != protocol["carried_forward_site"]["source_manifest_sha256"]:
        raise ValueError("v1r Lisbon 来源清单 hash 不匹配")
    prior_raster = prior_urban.get("raster", {})
    planned_urban = protocol["sites"][0]["global_pixel_window_xywh"]
    expected_urban_window = [
        planned_urban[0] - (-12 + 180) * 12000,
        planned_urban[1] - (90 - 39) * 12000,
        planned_urban[2],
        planned_urban[3],
    ]
    if (
        prior_raster.get("raster_size_pixels") != [36000, 36000]
        or prior_raster.get("geo_transform") != [-12.0, GRID_RESOLUTION, 0.0, 39.0, 0.0, -GRID_RESOLUTION]
        or prior_urban.get("window", {}).get("pixel_window_xywh") != expected_urban_window
    ):
        raise ValueError("v1r 已读 Lisbon 网格元数据与 v1s 冻结网格不一致")
    with np.load(previous_sample, allow_pickle=False) as sample:
        if sample["class_values"].shape != tuple(protocol["sites"][0]["shape_pixels"]):
            raise ValueError("v1r Lisbon 样本 shape 与 v1s 冻结窗口不一致")
    _validate_grid_plan(protocol)
    return protocol, old_manifest, metadata, query_manifest, audit


def _derive_site_plan(longitude: float, latitude: float) -> dict[str, Any]:
    half_lat = 1.28 / 110.574
    half_lon = 1.28 / (111.320 * math.cos(math.radians(latitude)))
    west, east = longitude - half_lon, longitude + half_lon
    south, north = latitude - half_lat, latitude + half_lat
    gx0 = math.floor((west + 180) * 12000 + 1e-9)
    gx1 = math.ceil((east + 180) * 12000 - 1e-9)
    gy0 = math.floor((90 - north) * 12000 + 1e-9)
    gy1 = math.ceil((90 - south) * 12000 - 1e-9)
    xcuts = [west] + [3 * k for k in range(-60, 61) if west < 3 * k < east] + [east]
    ycuts = [south] + [3 * k for k in range(-30, 31) if south < 3 * k < north] + [north]
    segments = []
    for ya, yb in zip(ycuts, ycuts[1:]):
        for xa, xb in zip(xcuts, xcuts[1:]):
            midlon, midlat = (xa + xb) / 2, (ya + yb) / 2
            tile_west, tile_south = math.floor(midlon / 3) * 3, math.floor(midlat / 3) * 3
            x0 = math.floor((xa + 180) * 12000 + 1e-9)
            x1 = math.ceil((xb + 180) * 12000 - 1e-9)
            y0 = math.floor((90 - yb) * 12000 + 1e-9)
            y1 = math.ceil((90 - ya) * 12000 - 1e-9)
            tile_id = (
                f"{'N' if tile_south >= 0 else 'S'}{abs(int(tile_south)):02d}"
                f"{'E' if tile_west >= 0 else 'W'}{abs(int(tile_west)):03d}"
            )
            segments.append({
                "tile_id": tile_id,
                "extent_lon_lat": [xa, ya, xb, yb],
                "site_pixel_window_xywh": [x0 - gx0, y0 - gy0, x1 - x0, y1 - y0],
                "tile_pixel_window_xywh": [
                    x0 - (tile_west + 180) * 12000,
                    y0 - (90 - (tile_south + 3)) * 12000,
                    x1 - x0,
                    y1 - y0,
                ],
            })
    return {
        "window_bbox_lon_lat": [west, south, east, north],
        "global_pixel_window_xywh": [gx0, gy0, gx1 - gx0, gy1 - gy0],
        "shape_pixels": [gy1 - gy0, gx1 - gx0],
        "segments": segments,
    }


def _validate_grid_plan(protocol: dict[str, Any]) -> None:
    if protocol.get("grid_contract", {}).get("raster_size_pixels") != [36000, 36000]:
        raise ValueError("v1s 网格尺寸合同不匹配")
    if protocol.get("grid_contract", {}).get("pixel_spacing_degrees") != [GRID_RESOLUTION, GRID_RESOLUTION]:
        raise ValueError("v1s 网格像元分辨率合同不匹配")
    expected_classes = {int(key) for key in protocol["source"]["landcover_classes"]}
    if expected_classes != VALID_CLASSES or set(protocol["window_and_summary_rules"]["valid_values"]) != VALID_CLASSES:
        raise ValueError("v1s WorldCover 类别 allowlist 不匹配")
    all_tiles: list[str] = []
    for site in protocol["sites"]:
        x0, y0, width, height = site["global_pixel_window_xywh"]
        if [height, width] != site["shape_pixels"] or width <= 0 or height <= 0:
            raise ValueError(f"{site['candidate_id']} 窗口 shape 不匹配")
        coverage = np.zeros((height, width), dtype=np.uint8)
        for segment in site["segments"]:
            tile = segment.get("tile_id", "")
            if not re.fullmatch(r"[NS]\d{2}[EW]\d{3}", tile):
                raise ValueError(f"{site['candidate_id']} tile ID 格式错误")
            all_tiles.append(tile)
            x, y, w, h = segment["site_pixel_window_xywh"]
            tx, ty, tw, th = segment["tile_pixel_window_xywh"]
            if min(x, y, tx, ty) < 0 or min(w, h, tw, th) <= 0 or w != tw or h != th:
                raise ValueError(f"{site['candidate_id']} 跨瓦片窗口维度非法")
            if x + w > width or y + h > height or tx + tw > 36000 or ty + th > 36000:
                raise ValueError(f"{site['candidate_id']} 子窗口超出冻结数组范围")
            south, west = _tile_corner(tile)
            global_x0, global_y0, _, _ = site["global_pixel_window_xywh"]
            if (
                (west + 180) * 12000 + tx != global_x0 + x
                or (90 - (south + 3)) * 12000 + ty != global_y0 + y
            ):
                raise ValueError(f"{site['candidate_id']} tile 与站点像元网格偏移不匹配")
            region = coverage[y:y + h, x:x + w]
            if np.any(region):
                raise ValueError(f"{site['candidate_id']} 跨瓦片像元窗口重叠")
            region[...] = 1
        if coverage.size == 0 or not np.all(coverage == 1):
            raise ValueError(f"{site['candidate_id']} 跨瓦片子窗口未无缝覆盖冻结区域")
        lon, lat = float(site["longitude"]), float(site["latitude"])
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError(f"{site['candidate_id']} 经纬度非法")
    if not protocol.get("read_limits", {}).get("automatic_retry") is False:
        raise ValueError("v1s 必须禁用重试")
    if not protocol["sites"][0].get("reuse_v1r_sample"):
        raise ValueError("v1s 仅应继承冻结的 Lisbon 已读样本")


def _validate_output_absent() -> None:
    if OUTPUT_ROOT.exists():
        raise FileExistsError("v1s 输出目录已存在；拒绝覆盖或自动恢复")


def _site_by_id(protocol: dict[str, Any], site_id: str) -> dict[str, Any]:
    matched = [site for site in protocol["sites"] if site.get("candidate_id") == site_id]
    if len(matched) != 1:
        raise ValueError("站点不在冻结的 v1s allowlist")
    return matched[0]


def _tile_corner(tile_id: str) -> tuple[int, int]:
    match = re.fullmatch(r"([NS])(\d{2})([EW])(\d{3})", tile_id)
    if not match:
        raise ValueError("冻结 tile ID 格式错误")
    south = int(match.group(2)) * (1 if match.group(1) == "N" else -1)
    west = int(match.group(4)) * (1 if match.group(3) == "E" else -1)
    return south, west


def _tile_url(protocol: dict[str, Any], tile_id: str) -> str:
    base = protocol["source"]["bucket_base_url"]
    if base != "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/":
        raise ValueError("WorldCover 数据源不在冻结的官方 bucket")
    return base + protocol["source"]["asset_name_template"].format(tile_id=tile_id)


def _preflight_range(url: str, protocol: dict[str, Any]) -> dict[str, Any]:
    size = int(protocol["read_limits"]["per_tile_http_range_preflight_bytes"])
    request = urllib.request.Request(
        url,
        headers={"Accept-Encoding": "identity", "Range": f"bytes=0-{size - 1}", "User-Agent": USER_AGENT},
    )
    try:
        response = urllib.request.urlopen(request, timeout=int(protocol["read_limits"]["http_timeout_seconds"]))
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        status = int(response.status)
        content_range = response.headers.get("Content-Range")
        data = response.read(size + 1) if status == 206 else b""
        if status != 206 or not isinstance(content_range, str) or not re.fullmatch(rf"bytes 0-{size - 1}/\d+", content_range) or len(data) != size:
            raise PermissionError("WorldCover HTTP Range 未通过 64 KiB 检查；未调用 GDAL")
    return {
        "range_http_status": status,
        "range_content_range": content_range,
        "range_body_bytes_read": len(data),
        "range_body_sha256": hashlib.sha256(data).hexdigest(),
    }


def _open_tile(protocol: dict[str, Any], segment: dict[str, Any]) -> tuple[gdal.Dataset, dict[str, Any]]:
    tile_id = segment["tile_id"]
    url = _tile_url(protocol, tile_id)
    range_record = _preflight_range(url, protocol)
    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", str(int(protocol["read_limits"]["http_timeout_seconds"])))
    gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
    gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "65536")
    gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    gdal.SetConfigOption("VSI_CACHE", "FALSE")
    gdal.SetCacheMax(16 * 1024 * 1024)
    dataset = gdal.OpenEx("/vsicurl/" + url, gdal.OF_RASTER | gdal.OF_READONLY)
    if dataset is None:
        raise OSError("WorldCover COG 打开失败")
    band = dataset.GetRasterBand(1)
    if band is None or dataset.RasterCount != 1 or band.DataType != gdal.GDT_Byte:
        dataset = None
        raise ValueError("WorldCover Map COG 不是单波段 uint8")
    if [int(dataset.RasterXSize), int(dataset.RasterYSize)] != [36000, 36000]:
        dataset = None
        raise ValueError("WorldCover Map COG 尺寸不符合冻结的 3 度网格")
    srs = osr.SpatialReference()
    if srs.ImportFromWkt(dataset.GetProjectionRef()) != 0:
        dataset = None
        raise ValueError("WorldCover Map COG CRS 无法解析")
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    expected_srs = osr.SpatialReference()
    expected_srs.ImportFromEPSG(4326)
    expected_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not srs.IsSame(expected_srs):
        dataset = None
        raise ValueError("WorldCover Map COG CRS 不是 EPSG:4326")
    south, west = _tile_corner(tile_id)
    north = south + 3
    gt = dataset.GetGeoTransform()
    expected_gt = (float(west), GRID_RESOLUTION, 0.0, float(north), 0.0, -GRID_RESOLUTION)
    if any(abs(float(actual) - float(expected)) > 1e-10 for actual, expected in zip(gt, expected_gt, strict=True)):
        dataset = None
        raise ValueError("WorldCover Map COG 地理变换与冻结全球像元网格不一致")
    grid_record = {
        "tile_id": tile_id,
        "source_url_without_query": url,
        "range": range_record,
        "raster_size_pixels": [int(dataset.RasterXSize), int(dataset.RasterYSize)],
        "geo_transform": [float(value) for value in gt],
        "crs": "EPSG:4326",
        "dtype": "uint8",
        "nodata": band.GetNoDataValue(),
    }
    return dataset, grid_record


def _class_summary(values: np.ndarray, valid: np.ndarray, nodata_mask: np.ndarray, protocol: dict[str, Any]) -> dict[str, Any]:
    rule = protocol["window_and_summary_rules"]
    denominator = int(valid.sum())
    counts = {str(value): int(np.count_nonzero(values[valid] == value)) for value in sorted(VALID_CLASSES)}
    fractions = {key: value / denominator for key, value in counts.items()} if denominator else {}
    broad_counts = {
        name: int(sum(counts[str(value)] for value in members))
        for name, members in rule["broad_class_mapping"].items()
    }
    broad_fractions = {name: value / denominator for name, value in broad_counts.items()} if denominator else {}
    threshold = float(rule["per_site_broad_class_threshold_fraction"])
    qualifies = [name for name in ("urban", "agriculture", "forest", "water") if broad_fractions.get(name, 0.0) >= threshold]
    return {
        "valid_pixel_count": denominator,
        "valid_class_counts": counts,
        "valid_class_fractions": fractions,
        "broad_class_counts": broad_counts,
        "broad_class_fractions": broad_fractions,
        "qualifying_broad_classes_ge_threshold": qualifies,
        "nodata_pixel_count": int(nodata_mask.sum()),
        "unknown_value_pixel_count": int(values.size - denominator - int(nodata_mask.sum())),
    }


def _worker(site_id: str) -> dict[str, Any]:
    protocol, _old_manifest, _metadata, _query_manifest, _audit = _protocol_and_inputs()
    site = _site_by_id(protocol, site_id)
    if site.get("reuse_v1r_sample"):
        raise ValueError("继承样本不能作为 v1s 新读取任务启动")
    if not OUTPUT_ROOT.is_dir() or not SITE_MANIFEST_PATH.is_file():
        raise FileNotFoundError("父进程尚未创建 v1s 清单")
    run_manifest = json.loads(SITE_MANIFEST_PATH.read_text(encoding="utf-8"))
    active = run_manifest.get("current_site")
    if run_manifest.get("status") != "running" or active != {"candidate_id": site_id, "status": "running"}:
        raise ValueError("工作进程站点与父清单当前项不匹配")
    record: dict[str, Any] = {
        "candidate_id": site_id,
        "status": "running",
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "new_worldcover_pixels_read": False,
        "sar_cog_opened": False,
        "sar_pixels_read": False,
        "test_set_accessed": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "segments": [],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    started = time.monotonic()
    stage = "prepare_window"
    site_segments = site["segments"]
    width, height = int(site["shape_pixels"][1]), int(site["shape_pixels"][0])
    values = np.zeros((height, width), dtype=np.uint8)
    nodata_mask = np.zeros((height, width), dtype=bool)
    filled = np.zeros((height, width), dtype=np.uint8)
    try:
        for segment in site_segments:
            stage = "gdal_open"
            dataset, tile_record = _open_tile(protocol, segment)
            try:
                stage = "window_read"
                tx, ty, tw, th = [int(value) for value in segment["tile_pixel_window_xywh"]]
                sx, sy, sw, sh = [int(value) for value in segment["site_pixel_window_xywh"]]
                band = dataset.GetRasterBand(1)
                part = band.ReadAsArray(tx, ty, tw, th)
                if part is None or part.shape != (sh, sw) or part.dtype != np.uint8:
                    raise ValueError("WorldCover 瓦片窗口 shape/dtype 不符")
                if np.any(filled[sy:sy + sh, sx:sx + sw]):
                    raise ValueError("WorldCover 站点窗口存在跨瓦片像元重叠")
                values[sy:sy + sh, sx:sx + sw] = part
                filled[sy:sy + sh, sx:sx + sw] = 1
                nodata = band.GetNoDataValue()
                if nodata is not None:
                    nodata_mask[sy:sy + sh, sx:sx + sw] = part == nodata
                record["new_worldcover_pixels_read"] = True
                tile_record["pixel_window_xywh"] = [tx, ty, tw, th]
                tile_record["site_window_xywh"] = [sx, sy, sw, sh]
            finally:
                dataset = None
            record["segments"].append(tile_record)
        if not np.all(filled == 1):
            raise ValueError("冻结的跨瓦片窗口存在未填充像元")
        class_mask = np.isin(values, np.fromiter(VALID_CLASSES, dtype=np.uint8))
        valid = class_mask & ~nodata_mask
        unknown = ~(class_mask | nodata_mask)
        valid_fraction = float(valid.mean())
        record["new_worldcover_pixels_read"] = True
        if valid_fraction < float(protocol["window_and_summary_rules"]["minimum_valid_fraction_per_window"]):
            raise ValueError("WorldCover 窗口有效类别像元比例低于冻结门槛")
        summary = _class_summary(values, valid, nodata_mask, protocol)
        sample_path = OUTPUT_ROOT / f"{site_id}.npz"
        if sample_path.exists():
            raise FileExistsError("当前站点样本已存在；拒绝覆盖或重试")
        np.savez_compressed(
            sample_path,
            class_values=values,
            valid_mask=valid.astype(np.uint8),
            unknown_mask=unknown.astype(np.uint8),
        )
        record.update({
            "status": "complete",
            "window": {
                "physical_size_meters": [2560, 2560],
                "bbox_lon_lat": site["window_bbox_lon_lat"],
                "global_pixel_window_xywh": site["global_pixel_window_xywh"],
                "shape_pixels": [height, width],
                "valid_fraction": valid_fraction,
                "class_summary": summary,
            },
            "sample": {"path": sample_path.name, "sha256": _sha256(sample_path), "size_bytes": sample_path.stat().st_size},
            "proj_data_directory": PROJ_DATA_DIRECTORY,
            "proj_db_exists": bool(PROJ_DATA_DIRECTORY and (Path(PROJ_DATA_DIRECTORY) / "proj.db").is_file()),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_stage": stage,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc)[:240] if isinstance(exc, (ValueError, PermissionError, FileExistsError)) else type(exc).__name__,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    return record


def _carried_forward_entry(protocol: dict[str, Any], old_manifest: dict[str, Any]) -> dict[str, Any]:
    previous = next(item for item in old_manifest["sites"] if item["candidate_id"] == "URB-01")
    source_sample = Path(protocol["carried_forward_site"]["source_sample"])
    destination = OUTPUT_ROOT / source_sample.name
    shutil.copyfile(source_sample, destination)
    if _sha256(destination) != previous["sample"]["sha256"]:
        raise ValueError("继承的 Lisbon NPZ 复制后 hash 不匹配")
    return {
        **previous,
        "status": "complete",
        "new_worldcover_pixels_read": False,
        "worldcover_pixels_read_reused": True,
        "sample": {"path": destination.name, "sha256": _sha256(destination), "size_bytes": destination.stat().st_size},
        "carried_forward_from": {
            "protocol": protocol["carried_forward_site"]["source_protocol"],
            "manifest": protocol["carried_forward_site"]["source_manifest"],
            "manifest_sha256": protocol["carried_forward_site"]["source_manifest_sha256"],
            "sample": protocol["carried_forward_site"]["source_sample"],
            "sample_sha256": protocol["carried_forward_site"]["source_sample_sha256"],
            "pixel_read_repeated": False,
        },
    }


def _new_manifest(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "v1r_failure_manifest_sha256": _sha256(V1R_MANIFEST_PATH),
        "candidate_protocol_sha256": protocol["candidate_evidence_hashes"]["candidate_protocol_sha256"],
        "candidate_metadata_sha256": protocol["candidate_evidence_hashes"]["candidate_metadata_sha256"],
        "query_manifest_sha256": protocol["candidate_evidence_hashes"]["query_manifest_sha256"],
        "candidate_audit_sha256": protocol["candidate_evidence_hashes"]["candidate_audit_sha256"],
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": protocol["source"],
        "new_sites_read": [],
        "sites": [],
        "current_site": None,
        "network": {
            "method": "v1r-imported ss helper, worker PID-scoped TCP bytes_received high-water sum",
            "total_new_site_tcp_bytes_received_high_water_sum": 0,
            "total_new_site_limit_bytes": int(protocol["read_limits"]["all_new_site_reads_tcp_bytes_received_max"]),
            "retry_count": 0,
        },
        "scope_flags": {
            "new_worldcover_pixels_read": False,
            "carried_forward_worldcover_sample": True,
            "sar_cog_opened": False,
            "sar_pixels_read": False,
            "training_started": False,
            "test_set_accessed": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
    }


def _run_site(protocol: dict[str, Any], manifest: dict[str, Any], site: dict[str, Any]) -> dict[str, Any]:
    site_id = site["candidate_id"]
    limits = protocol["read_limits"]
    max_bytes = int(limits["per_site_tcp_bytes_received_max"])
    max_idle = int(limits["worker_idle_timeout_seconds"])
    max_wall = int(limits["worker_wall_timeout_seconds"])
    command = [sys.executable, "-u", "-m", "scripts.phase_l_l5_worldcover_site_sampler_v1s", "--worker", "--candidate-id", site_id]
    manifest["current_site"] = {"candidate_id": site_id, "status": "running"}
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(SITE_MANIFEST_PATH, manifest)
    if subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False).returncode != 0:
        return {"candidate_id": site_id, "status": "failed", "failure_type": "SocketMonitorUnavailable", "failure_message": "读取前 ss TCP 计数器不可用", "network_monitor": {"monitor_error": True, "stop_reason": "socket_monitor_unavailable"}}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    start = time.monotonic()
    last_growth = start
    high_water: dict[str, int] = {}
    samples = 0
    stop_reason: str | None = None
    monitor_error = False
    while process.poll() is None:
        now = time.monotonic()
        try:
            current = _socket_receive_snapshot(process.pid)
        except Exception:
            monitor_error = True
            stop_reason = "socket_monitor_failed"
            process.terminate()
            break
        if current:
            samples += 1
        old_total = sum(high_water.values())
        for key, value in current.items():
            high_water[key] = max(high_water.get(key, 0), value)
        total = sum(high_water.values())
        if total > old_total:
            last_growth = now
        if total >= max_bytes:
            stop_reason = "per_site_tcp_limit_reached"
            process.terminate()
            break
        if now - start >= max_wall:
            stop_reason = "worker_wall_timeout_reached"
            process.terminate()
            break
        if now - last_growth >= max_idle:
            stop_reason = "worker_idle_timeout_reached"
            process.terminate()
            break
        time.sleep(POLL_INTERVAL_SECONDS)
    try:
        stdout, _stderr = process.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, _stderr = process.communicate()
        stop_reason = stop_reason or "worker_did_not_terminate"
    try:
        current = _socket_receive_snapshot(process.pid)
    except Exception:
        monitor_error = True
        stop_reason = stop_reason or "socket_monitor_failed_after_worker"
        current = {}
    for key, value in current.items():
        high_water[key] = max(high_water.get(key, 0), value)
    bytes_received = sum(high_water.values())
    try:
        result = json.loads(stdout.strip().splitlines()[-1]) if stdout.strip() else {}
    except (json.JSONDecodeError, IndexError):
        result = {}
    if not result:
        result = {"candidate_id": site_id, "status": "failed", "failure_type": "MissingWorkerResult"}
    result["network_monitor"] = {
        "method": "ss -H -O -t -i -p -n, worker PID scoped",
        "tcp_bytes_received_high_water_sum": bytes_received,
        "max_bytes": max_bytes,
        "socket_count_observed": len(high_water),
        "poll_samples_with_worker_sockets": samples,
        "poll_interval_seconds": POLL_INTERVAL_SECONDS,
        "monitor_error": monitor_error,
        "stop_reason": stop_reason,
        "worker_exit_code": process.returncode,
    }
    if stop_reason or monitor_error or samples == 0 or bytes_received == 0:
        result["status"] = "failed"
        result["failure_type"] = "BoundedReadNotSatisfied"
        result["failure_message"] = stop_reason or "未观测到 worker TCP 计数；无法确认读取范围"
    elif process.returncode != 0 and result.get("status") == "complete":
        result["status"] = "failed"
        result["failure_type"] = "WorkerExitFailure"
    return result


def _summary(protocol: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    rules = protocol["window_and_summary_rules"]
    qualifying = set()
    sites = []
    for item in manifest["sites"]:
        window = item.get("window", {})
        summary = window.get("class_summary", {})
        qualifying.update(summary.get("qualifying_broad_classes_ge_threshold", []))
        sites.append({
            "candidate_id": item["candidate_id"],
            "sample_origin": "v1r_carried_forward" if item.get("carried_forward_from") else "v1s_new_read",
            "valid_fraction": window.get("valid_fraction"),
            "broad_class_fractions": summary.get("broad_class_fractions"),
            "qualifying_broad_classes_ge_threshold": summary.get("qualifying_broad_classes_ge_threshold"),
        })
    required = ["urban", "agriculture", "forest", "water"]
    passed = len(qualifying.intersection(required)) >= 3
    return {
        "protocol_id": PROTOCOL_ID,
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "site_manifest_sha256": _sha256(SITE_MANIFEST_PATH),
        "status": "complete",
        "worldcover_2021_broad_class_diversity_gate": "PASS" if passed else "FAIL",
        "qualifying_classes_among_urban_agriculture_forest_water": [name for name in required if name in qualifying],
        "required_class_count": 3,
        "threshold_fraction_per_site": float(rules["per_site_broad_class_threshold_fraction"]),
        "site_count": len(manifest["sites"]),
        "new_pixel_read_site_count": len(manifest["new_sites_read"]),
        "sites": sites,
        "interpretation": rules["interpretation"],
        "provisional_candidate_names_are_not_ground_truth": True,
        "no_clean_sar_reference_or_recovery_metrics": True,
        "scope_flags": manifest["scope_flags"],
        "network": manifest["network"],
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _run_all() -> int:
    protocol, old_manifest, _metadata, _query_manifest, _audit = _protocol_and_inputs()
    _validate_output_absent()
    if subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False).returncode != 0:
        raise RuntimeError("ss TCP 计数器不可用；尚未读取 v1s 像元")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    manifest = _new_manifest(protocol)
    manifest["source_code_sha256"] = _sha256(Path(__file__))
    manifest["imported_v1r_sampler_sha256"] = _sha256(Path("scripts/phase_l_l5_worldcover_site_sampler_v1r.py"))
    carried = _carried_forward_entry(protocol, old_manifest)
    manifest["sites"].append(carried)
    _write_json(SITE_MANIFEST_PATH, manifest)
    total_limit = int(protocol["read_limits"]["all_new_site_reads_tcp_bytes_received_max"])
    for site in protocol["sites"]:
        if site.get("reuse_v1r_sample"):
            continue
        result = _run_site(protocol, manifest, site)
        manifest["sites"].append(result)
        manifest["current_site"] = None
        manifest["network"]["total_new_site_tcp_bytes_received_high_water_sum"] += int(
            result.get("network_monitor", {}).get("tcp_bytes_received_high_water_sum", 0)
        )
        manifest["scope_flags"]["new_worldcover_pixels_read"] = manifest["scope_flags"]["new_worldcover_pixels_read"] or bool(
            result.get("new_worldcover_pixels_read")
        )
        manifest["new_sites_read"].append(site["candidate_id"])
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if manifest["network"]["total_new_site_tcp_bytes_received_high_water_sum"] > total_limit:
            result["status"] = "failed"
            result["failure_type"] = "AggregateTcpLimitExceeded"
            result["failure_message"] = "v1s 新读取的累计 TCP 字节超出冻结上限"
        if result.get("status") != "complete":
            manifest["status"] = "failed"
            manifest["failure"] = {
                "candidate_id": site["candidate_id"],
                "failure_type": result.get("failure_type"),
                "failure_message": result.get("failure_message", "站点读取失败"),
            }
            manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(SITE_MANIFEST_PATH, manifest)
            print(f"{site['candidate_id']} 读取失败，已停止后续站点并保留证据。", file=sys.stderr)
            return 1
        if manifest["network"]["total_new_site_tcp_bytes_received_high_water_sum"] >= total_limit:
            manifest["status"] = "failed"
            manifest["failure"] = {"failure_type": "AggregateTcpLimitReached", "failure_message": "v1s 累计网络字节触及冻结上限"}
            _write_json(SITE_MANIFEST_PATH, manifest)
            return 1
        _write_json(SITE_MANIFEST_PATH, manifest)
        print(
            f"{site['candidate_id']} 完成：有效类别像元 {result['window']['valid_fraction']:.3%}，"
            f"涉及 {len(site['segments'])} 个瓦片，总接收 {result['network_monitor']['tcp_bytes_received_high_water_sum']} 字节。",
            flush=True,
        )
    manifest["status"] = "complete"
    manifest["current_site"] = None
    manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(SITE_MANIFEST_PATH, manifest)
    summary = _summary(protocol, manifest)
    _write_json(SUMMARY_PATH, summary)
    print(
        f"12 个候选窗口已汇总；WorldCover 2021 多类型门槛：{summary['worldcover_2021_broad_class_diversity_gate']}。",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="按冻结边界感知协议采样 WorldCover 站点窗口")
    parser.add_argument("--validate-only", action="store_true", help="只核对本地协议/输入 hash，不访问网络或创建输出目录")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--candidate-id")
    args = parser.parse_args()
    try:
        if args.worker:
            if not args.candidate_id:
                raise ValueError("工作进程缺少 candidate-id")
            result = _worker(args.candidate_id)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0 if result.get("status") == "complete" else 1
        protocol, _old_manifest, _metadata, _query_manifest, _audit = _protocol_and_inputs()
        _validate_output_absent()
        if args.validate_only:
            print(json.dumps({
                "status": "VALIDATED_NO_NETWORK",
                "protocol_id": PROTOCOL_ID,
                "protocol_sha256": _sha256(PROTOCOL_PATH),
                "candidate_count": len(protocol["sites"]),
                "tile_segment_count": sum(len(site["segments"]) for site in protocol["sites"]),
                "carried_forward_site": protocol["carried_forward_site"]["candidate_id"],
                "new_site_reads": sum(not site.get("reuse_v1r_sample") for site in protocol["sites"]),
                "output_dir_absent": True,
                "network_accessed": False,
            }, ensure_ascii=False, sort_keys=True))
            return 0
        return _run_all()
    except Exception as exc:
        print(f"WorldCover v1s 停止：{type(exc).__name__}: {str(exc)[:240]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
