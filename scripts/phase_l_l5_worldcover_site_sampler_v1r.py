"""按冻结 v1r 协议读取 12 个候选站点的 WorldCover 小窗口。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJ_DATA_CANDIDATE = Path(sys.prefix) / "share" / "proj"
if (
    not os.environ.get("PROJ_DATA")
    and not os.environ.get("PROJ_LIB")
    and (_PROJ_DATA_CANDIDATE / "proj.db").is_file()
):
    os.environ["PROJ_DATA"] = str(_PROJ_DATA_CANDIDATE)
PROJ_DATA_DIRECTORY = os.environ.get("PROJ_DATA") or os.environ.get("PROJ_LIB")

import numpy as np
from osgeo import gdal, osr

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_worldcover_site_classification_v1r.json")
METADATA_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_geography_candidates_20261218_v1q/candidate_metadata.json"
)
QUERY_MANIFEST_PATH = METADATA_PATH.with_name("metadata_query_manifest.json")
AUDIT_PATH = METADATA_PATH.with_name("candidate_independent_audit.json")
OUTPUT_ROOT = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1r"
)
SITE_MANIFEST_PATH = OUTPUT_ROOT / "worldcover_site_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "worldcover_classification_summary.json"
USER_AGENT = "JDSR-Phase-L5-WorldCover-window-sampler/1.0"
SS_COMMAND = ("ss", "-H", "-O", "-t", "-i", "-p", "-n")
POLL_INTERVAL_SECONDS = 0.025
PROTOCOL_ID = "phase-l-l5-worldcover-site-classification-v1r"
VALID_CLASSES = {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _protocol_and_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    query_manifest = json.loads(QUERY_MANIFEST_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != PROTOCOL_ID or protocol.get("status") != "FROZEN_BEFORE_WORLDCOVER_PIXEL_READS":
        raise ValueError("v1r 协议未冻结或协议标识不匹配")
    if protocol.get("output_dir") != OUTPUT_ROOT.as_posix():
        raise ValueError("输出目录与冻结 v1r 协议不匹配")
    if any(protocol.get("scope_flags", {}).values()):
        raise ValueError("冻结协议的 scope_flags 必须保持 false")
    if protocol.get("source", {}).get("bucket_base_url") != (
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    ):
        raise ValueError("WorldCover 数据源不在冻结的官方公开 bucket")
    if metadata.get("status") != "complete" or query_manifest.get("status") != "complete":
        raise ValueError("v1q STAC 元数据筛选未完整结束")
    if query_manifest.get("protocol_sha256") != _sha256(Path(protocol["candidate_protocol"])):
        raise ValueError("v1q 元数据清单的冻结协议 hash 不匹配")
    if audit.get("status") != "PASS_METADATA_CANDIDATES_ONLY":
        raise ValueError("v1q 独立候选审计未通过元数据阶段")
    if audit.get("candidate_metadata_sha256") != _sha256(METADATA_PATH):
        raise ValueError("v1q 候选元数据 hash 不匹配")
    if audit.get("query_manifest_sha256") != _sha256(QUERY_MANIFEST_PATH):
        raise ValueError("v1q 查询清单 hash 不匹配")
    if audit.get("protocol_sha256") != query_manifest.get("protocol_sha256"):
        raise ValueError("v1q 独立审计与查询清单协议 hash 不一致")
    if any(audit.get(key) is not False for key in ("all_asset_requests", "all_cog_reads", "all_sar_pixel_reads")):
        raise ValueError("v1q 元数据阶段已记录了协议禁止的数据访问")
    network = query_manifest.get("network", {})
    if any(network.get(key) != 0 for key in ("asset_requests", "cog_reads", "retry_count")):
        raise ValueError("v1q STAC 元数据阶段包含资产请求、COG 读取或重试")

    sites = protocol.get("sites", [])
    selected = metadata.get("selected_metadata_candidates", [])
    audited = audit.get("groups", [])
    expected_ids = [site.get("candidate_id") for site in sites]
    if len(sites) != 12 or len(set(expected_ids)) != 12:
        raise ValueError("v1r 必须冻结 12 个唯一站点")
    if [group.get("candidate_id") for group in selected] != expected_ids:
        raise ValueError("v1q 选中候选与 v1r 站点顺序或 ID 不一致")
    if [group.get("candidate_id") for group in audited] != expected_ids:
        raise ValueError("v1q 独立审计候选与 v1r 站点顺序或 ID 不一致")
    for site, group, audited_group in zip(sites, selected, audited, strict=True):
        coords = [float(site["longitude"]), float(site["latitude"])]
        if group.get("coordinates_lon_lat") != coords or audited_group.get("coordinates_lon_lat") != coords:
            raise ValueError(f"{site['candidate_id']} 坐标与冻结的 v1q 元数据不一致")
        if audited_group.get("all_four_footprints_cover_10km_square") is not True:
            raise ValueError(f"{site['candidate_id']} 未通过 v1q 四景足迹覆盖核验")
        if len(group.get("bundle", {}).get("items", [])) != 4:
            raise ValueError(f"{site['candidate_id']} 不具备冻结的四时相候选")
        tile = site.get("tile_id", "")
        if not re.fullmatch(r"[NS]\d{2}[EW]\d{3}", tile):
            raise ValueError(f"{site['candidate_id']} WorldCover tile ID 格式错误")
    if len({site["tile_id"] for site in sites}) != len(sites):
        raise ValueError("v1r 站点出现重复 WorldCover tile；逐 tile 流量预算不可直接套用")
    classes = {int(key) for key in protocol["source"]["landcover_classes"]}
    if classes != VALID_CLASSES or set(protocol["window_and_summary_rules"]["valid_values"]) != VALID_CLASSES:
        raise ValueError("v1r WorldCover 类别 allowlist 不匹配")
    if protocol["read_limits"].get("automatic_retry") is not False:
        raise ValueError("v1r 必须关闭自动重试")
    return protocol, metadata, query_manifest, audit


def _validate_output_absent() -> None:
    if OUTPUT_ROOT.exists():
        raise FileExistsError("v1r 输出目录已存在；拒绝覆盖或自动恢复")


def _tile_url(protocol: dict[str, Any], tile_id: str) -> str:
    base = protocol["source"]["bucket_base_url"]
    if not base.startswith("https://esa-worldcover.s3.eu-central-1.amazonaws.com/") or "?" in base:
        raise ValueError("WorldCover URL 不符合冻结官方 bucket")
    filename = protocol["source"]["asset_name_template"].format(tile_id=tile_id)
    return base + filename


def _validate_site(site_id: str, sites: list[dict[str, Any]]) -> dict[str, Any]:
    matched = [site for site in sites if site.get("candidate_id") == site_id]
    if len(matched) != 1:
        raise ValueError("站点不在冻结 v1r allowlist")
    return matched[0]


def _site_window(dataset: gdal.Dataset, site: dict[str, Any], half_lat: float, half_lon: float) -> tuple[int, int, int, int, list[float]]:
    projection = dataset.GetProjectionRef()
    source_srs = osr.SpatialReference()
    if source_srs.ImportFromWkt(projection) != 0:
        raise ValueError("WorldCover COG CRS 无法解析")
    target_srs = osr.SpatialReference()
    target_srs.ImportFromEPSG(4326)
    if hasattr(source_srs, "SetAxisMappingStrategy"):
        source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    if not source_srs.IsSame(target_srs):
        raise ValueError("WorldCover Map COG CRS 不是冻结的 EPSG:4326")

    gt = dataset.GetGeoTransform()
    if abs(gt[2]) > 1e-12 or abs(gt[4]) > 1e-12 or gt[1] == 0 or gt[5] == 0:
        raise ValueError("WorldCover Map COG 仿射网格不是有效的北向上栅格")
    inverse = gdal.InvGeoTransform(gt)
    if inverse is None:
        raise ValueError("WorldCover COG 仿射变换不可逆")
    lon, lat = float(site["longitude"]), float(site["latitude"])
    corners = [
        (lon - half_lon, lat - half_lat),
        (lon + half_lon, lat - half_lat),
        (lon + half_lon, lat + half_lat),
        (lon - half_lon, lat + half_lat),
    ]
    pixels = [gdal.ApplyGeoTransform(inverse, x, y) for x, y in corners]
    epsilon = 1e-9
    xoff = int(math.floor(min(point[0] for point in pixels) + epsilon))
    yoff = int(math.floor(min(point[1] for point in pixels) + epsilon))
    xend = int(math.ceil(max(point[0] for point in pixels) - epsilon))
    yend = int(math.ceil(max(point[1] for point in pixels) - epsilon))
    width, height = xend - xoff, yend - yoff
    if width <= 0 or height <= 0 or xoff < 0 or yoff < 0 or xend > dataset.RasterXSize or yend > dataset.RasterYSize:
        raise ValueError("冻结的 2.56 km WorldCover 窗口超出 COG 栅格范围")
    return xoff, yoff, width, height, [lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat]


def _class_summary(values: np.ndarray, valid: np.ndarray, unknown: np.ndarray, protocol: dict[str, Any]) -> dict[str, Any]:
    rules = protocol["window_and_summary_rules"]
    denominator = int(valid.sum())
    counts = {str(value): int(np.count_nonzero(values[valid] == value)) for value in sorted(VALID_CLASSES)}
    fractions = {key: count / denominator for key, count in counts.items()} if denominator else {}
    broad: dict[str, int] = {}
    for label, members in rules["broad_class_mapping"].items():
        broad[label] = int(sum(counts[str(value)] for value in members))
    broad_fractions = {key: value / denominator for key, value in broad.items()} if denominator else {}
    threshold = float(rules["per_site_broad_class_threshold_fraction"])
    qualifying = [name for name in ("urban", "agriculture", "forest", "water") if broad_fractions.get(name, 0.0) >= threshold]
    return {
        "valid_pixel_count": denominator,
        "valid_class_counts": counts,
        "valid_class_fractions": fractions,
        "broad_class_counts": broad,
        "broad_class_fractions": broad_fractions,
        "qualifying_broad_classes_ge_threshold": qualifying,
        "unknown_pixel_count": int(unknown.sum()),
    }


def _worker(site_id: str) -> dict[str, Any]:
    protocol, _metadata, _query_manifest, _audit = _protocol_and_inputs()
    site = _validate_site(site_id, protocol["sites"])
    if not OUTPUT_ROOT.is_dir() or not SITE_MANIFEST_PATH.is_file():
        raise FileNotFoundError("父进程尚未创建 v1r 清单")
    site_manifest = json.loads(SITE_MANIFEST_PATH.read_text(encoding="utf-8"))
    active = site_manifest.get("current_site")
    if not active or active.get("candidate_id") != site_id or site_manifest.get("status") != "running":
        raise ValueError("工作进程站点不匹配父清单的当前 allowlist 项")
    if any(site_manifest.get("scope_flags", {}).get(key) for key in (
        "sar_cog_opened", "sar_pixels_read", "training_started", "test_set_accessed",
        "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed",
    )):
        raise ValueError("v1r 父清单包含冻结范围之外的访问记录")

    limits = protocol["read_limits"]
    range_size = int(limits["per_tile_http_range_preflight_bytes"])
    url = _tile_url(protocol, site["tile_id"])
    record: dict[str, Any] = {
        "candidate_id": site_id,
        "tile_id": site["tile_id"],
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "source_url_without_query": url,
        "credential_saved": False,
        "signed_url_saved": False,
        "worldcover_pixels_read": False,
        "sar_cog_opened": False,
        "sar_pixels_read": False,
        "test_set_accessed": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    started = time.monotonic()
    stage = "range_preflight"
    try:
        request = urllib.request.Request(
            url,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes=0-{range_size - 1}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            response = urllib.request.urlopen(request, timeout=int(limits["http_timeout_seconds"]))
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            range_status = int(response.status)
            content_range = response.headers.get("Content-Range")
            header = response.read(range_size + 1) if range_status == 206 else b""
            if (
                range_status != 206
                or not isinstance(content_range, str)
                or not re.fullmatch(rf"bytes 0-{range_size - 1}/\d+", content_range)
                or len(header) != range_size
            ):
                raise PermissionError("WorldCover HTTP Range 未通过 64 KiB 检查；未调用 GDAL")
        stage = "gdal_open"
        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", str(int(limits["http_timeout_seconds"])))
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
        gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "65536")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("VSI_CACHE", "FALSE")
        gdal.SetCacheMax(16 * 1024 * 1024)
        dataset = gdal.OpenEx("/vsicurl/" + url, gdal.OF_RASTER | gdal.OF_READONLY)
        if dataset is None:
            raise OSError("WorldCover COG 打开失败")
        try:
            stage = "raster_metadata"
            band = dataset.GetRasterBand(1)
            if band is None or band.DataType != gdal.GDT_Byte or dataset.RasterCount != 1:
                raise ValueError("WorldCover Map COG 不是单波段 uint8")
            nodata = band.GetNoDataValue()
            half_lat = 1.28 / 110.574
            latitude = float(site["latitude"])
            cosine = math.cos(math.radians(latitude))
            if cosine <= 0:
                raise ValueError("冻结的物理窗口经度范围无法计算")
            half_lon = 1.28 / (111.320 * cosine)
            xoff, yoff, width, height, bbox = _site_window(dataset, site, half_lat, half_lon)
            gt = dataset.GetGeoTransform()
            projection = dataset.GetProjectionRef()
            block_size = band.GetBlockSize()
            raster_info = {
                "crs": "EPSG:4326",
                "geo_transform": [float(v) for v in gt],
                "raster_size_pixels": [int(dataset.RasterXSize), int(dataset.RasterYSize)],
                "block_size_pixels": [int(block_size[0]), int(block_size[1])],
                "dtype": "uint8",
                "nodata": nodata,
                "pixel_spacing_degrees": [abs(float(gt[1])), abs(float(gt[5]))],
                "source_crs_wkt_sha256": hashlib.sha256(projection.encode("utf-8")).hexdigest(),
            }
            stage = "window_read"
            values = band.ReadAsArray(xoff, yoff, width, height)
        finally:
            dataset = None
        if values is None or values.shape != (height, width) or values.dtype != np.uint8:
            raise ValueError("WorldCover 小窗口 shape/dtype 与栅格元数据不符")
        nodata_mask = np.zeros(values.shape, dtype=bool) if nodata is None else values == nodata
        class_mask = np.isin(values, np.fromiter(VALID_CLASSES, dtype=np.uint8))
        valid = class_mask & ~nodata_mask
        unknown = ~(class_mask | nodata_mask)
        valid_fraction = float(valid.mean())
        record["worldcover_pixels_read"] = True
        if valid_fraction < float(protocol["window_and_summary_rules"]["minimum_valid_fraction_per_window"]):
            raise ValueError("WorldCover 窗口有效类别像元比例低于冻结门槛")
        summary = _class_summary(values, valid, unknown, protocol)
        sample_path = OUTPUT_ROOT / f"{site_id}.npz"
        if sample_path.exists():
            raise FileExistsError("当前站点样本输出已存在；拒绝覆盖或重试")
        np.savez_compressed(
            sample_path,
            class_values=values.astype(np.uint8, copy=False),
            valid_mask=valid.astype(np.uint8),
            unknown_mask=unknown.astype(np.uint8),
        )
        record.update({
            "status": "complete",
            "range_http_status": range_status,
            "range_content_range": content_range,
            "range_body_bytes_read": len(header),
            "range_body_sha256": hashlib.sha256(header).hexdigest(),
            "window": {
                "physical_size_meters": [2560, 2560],
                "bbox_lon_lat": bbox,
                "pixel_window_xywh": [xoff, yoff, width, height],
                "shape_pixels": [height, width],
                "valid_fraction": valid_fraction,
                "nodata_pixel_count": int(nodata_mask.sum()),
                "unknown_value_pixel_count": int(unknown.sum()),
                "class_summary": summary,
            },
            "raster": raster_info,
            "sample": {
                "path": sample_path.name,
                "sha256": _sha256(sample_path),
                "size_bytes": sample_path.stat().st_size,
            },
            "proj_data_directory": PROJ_DATA_DIRECTORY,
            "proj_db_exists": bool(PROJ_DATA_DIRECTORY and (Path(PROJ_DATA_DIRECTORY) / "proj.db").is_file()),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        return record
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_stage": stage,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc)[:240] if isinstance(exc, (ValueError, PermissionError, FileExistsError)) else type(exc).__name__,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        if isinstance(exc, urllib.error.URLError):
            reason = str(exc.reason).lower()
            category = "timeout" if "timed out" in reason or "timeout" in reason else (
                "dns" if "resolve" in reason or "name or service" in reason else "connectivity"
            )
            record["url_error"] = {"reason_type": type(exc.reason).__name__, "reason_category": category, "raw_reason_saved": False}
        return record


def _socket_receive_snapshot(pid: int) -> dict[str, int]:
    result = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError("ss TCP 计数器不可用")
    counters: dict[str, int] = {}
    for line in result.stdout.splitlines():
        if f"pid={pid}," not in line:
            continue
        connection = re.match(r"^\s*(\S+)\s+\d+\s+\d+\s+(\S+)\s+(\S+)", line)
        received = re.search(r"\bbytes_received:(\d+)\b", line)
        if connection and received:
            counters["|".join(connection.groups())] = int(received.group(1))
    return counters


def _new_manifest(protocol: dict[str, Any], query_manifest: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "candidate_protocol_sha256": _sha256(Path(protocol["candidate_protocol"])),
        "candidate_metadata_sha256": _sha256(METADATA_PATH),
        "query_manifest_sha256": _sha256(QUERY_MANIFEST_PATH),
        "candidate_audit_sha256": _sha256(AUDIT_PATH),
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": protocol["source"],
        "sites": [],
        "current_site": None,
        "network": {
            "method": "worker PID-scoped ss TCP bytes_received high-water sum",
            "total_tcp_bytes_received_high_water_sum": 0,
            "total_limit_bytes": int(protocol["read_limits"]["all_12_tiles_tcp_bytes_received_max"]),
            "retry_count": 0,
        },
        "scope_flags": {
            "worldcover_pixels_read": False,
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
    site_id = str(site["candidate_id"])
    limits = protocol["read_limits"]
    max_bytes = int(limits["per_tile_tcp_bytes_received_max"])
    max_idle = int(limits["worker_idle_timeout_seconds"])
    max_wall = int(limits["worker_wall_timeout_seconds"])
    command = [sys.executable, "-u", "-m", "scripts.phase_l_l5_worldcover_site_sampler_v1r", "--worker", "--candidate-id", site_id]
    manifest["current_site"] = {"candidate_id": site_id, "tile_id": site["tile_id"], "status": "running"}
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(SITE_MANIFEST_PATH, manifest)

    check = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if check.returncode != 0:
        return {
            "candidate_id": site_id,
            "tile_id": site["tile_id"],
            "status": "failed",
            "failure_type": "SocketMonitorUnavailable",
            "failure_message": "未启动 WorldCover 读取：ss TCP 计数器不可用",
            "network_monitor": {"monitor_error": True, "stop_reason": "socket_monitor_unavailable", "worker_exit_code": None},
        }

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
            if value > high_water.get(key, 0):
                high_water[key] = value
        total = sum(high_water.values())
        if total > old_total:
            last_growth = now
        if total >= max_bytes:
            stop_reason = "per_tile_tcp_limit_reached"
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
    result: dict[str, Any]
    try:
        result = json.loads(stdout.strip().splitlines()[-1]) if stdout.strip() else {}
    except (json.JSONDecodeError, IndexError):
        result = {}
    if not result:
        result = {"candidate_id": site_id, "tile_id": site["tile_id"], "status": "failed", "failure_type": "MissingWorkerResult"}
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


def _finalize_summary(protocol: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    thresholds: dict[str, float] = {}
    for site in manifest["sites"]:
        for label in site.get("window", {}).get("class_summary", {}).get("qualifying_broad_classes_ge_threshold", []):
            thresholds[label] = max(thresholds.get(label, 0.0), 1.0)
    required = ("urban", "agriculture", "forest", "water")
    passed = sum(label in thresholds for label in required) >= 3
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "site_manifest_sha256": _sha256(SITE_MANIFEST_PATH),
        "status": "complete",
        "worldcover_2021_broad_class_diversity_gate": "PASS" if passed else "FAIL",
        "qualifying_classes_among_urban_agriculture_forest_water": [label for label in required if label in thresholds],
        "required_class_count": 3,
        "threshold_fraction_per_site": float(protocol["window_and_summary_rules"]["per_site_broad_class_threshold_fraction"]),
        "site_count": len(manifest["sites"]),
        "sites": [
            {
                "candidate_id": site["candidate_id"],
                "tile_id": site["tile_id"],
                "valid_fraction": site.get("window", {}).get("valid_fraction"),
                "broad_class_fractions": site.get("window", {}).get("class_summary", {}).get("broad_class_fractions"),
                "qualifying_broad_classes_ge_threshold": site.get("window", {}).get("class_summary", {}).get("qualifying_broad_classes_ge_threshold"),
            }
            for site in manifest["sites"]
        ],
        "interpretation": protocol["window_and_summary_rules"]["interpretation"],
        "provisional_candidate_names_are_not_ground_truth": True,
        "no_clean_sar_reference_or_recovery_metrics": True,
        "scope_flags": manifest["scope_flags"],
        "network": manifest["network"],
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _run_all() -> int:
    protocol, _metadata, query_manifest, audit = _protocol_and_inputs()
    _validate_output_absent()
    check = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if check.returncode != 0:
        raise RuntimeError("ss TCP 计数器不可用；在不读取像素时停止")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    manifest = _new_manifest(protocol, query_manifest, audit)
    manifest["source_code_sha256"] = _sha256(Path(__file__))
    _write_json(SITE_MANIFEST_PATH, manifest)
    aggregate_limit = int(protocol["read_limits"]["all_12_tiles_tcp_bytes_received_max"])
    for site in protocol["sites"]:
        result = _run_site(protocol, manifest, site)
        manifest["sites"].append(result)
        manifest["current_site"] = None
        manifest["network"]["total_tcp_bytes_received_high_water_sum"] += int(
            result.get("network_monitor", {}).get("tcp_bytes_received_high_water_sum", 0)
        )
        manifest["scope_flags"]["worldcover_pixels_read"] = manifest["scope_flags"]["worldcover_pixels_read"] or (
            bool(result.get("worldcover_pixels_read"))
        )
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if manifest["network"]["total_tcp_bytes_received_high_water_sum"] > aggregate_limit:
            result["status"] = "failed"
            result["failure_type"] = "AggregateTcpLimitExceeded"
            result["failure_message"] = "WorldCover 累计接收字节超出冻结上限"
        if result.get("status") != "complete":
            manifest["status"] = "failed"
            manifest["failure"] = {
                "candidate_id": site["candidate_id"],
                "failure_type": result.get("failure_type"),
                "failure_message": result.get("failure_message", "站点读取失败"),
            }
            manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(SITE_MANIFEST_PATH, manifest)
            print(f"{site['candidate_id']} 读取失败，已保留当前证据并停止后续站点。", file=sys.stderr)
            return 1
        if manifest["network"]["total_tcp_bytes_received_high_water_sum"] >= aggregate_limit:
            manifest["status"] = "failed"
            manifest["failure"] = {"failure_type": "AggregateTcpLimitReached", "failure_message": "WorldCover 累计 TCP 字节触及冻结上限"}
            _write_json(SITE_MANIFEST_PATH, manifest)
            return 1
        _write_json(SITE_MANIFEST_PATH, manifest)
        fraction = result.get("window", {}).get("valid_fraction")
        print(
            f"{site['candidate_id']} 完成：窗口有效类别像元 {fraction:.3%}，"
            f"TCP 接收 {result['network_monitor']['tcp_bytes_received_high_water_sum']} 字节。",
            flush=True,
        )
    manifest["status"] = "complete"
    manifest["current_site"] = None
    manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(SITE_MANIFEST_PATH, manifest)
    summary = _finalize_summary(protocol, manifest)
    _write_json(SUMMARY_PATH, summary)
    print(
        f"12 个站点取样完成；2021 WorldCover 多类型门槛："
        f"{summary['worldcover_2021_broad_class_diversity_gate']}。",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="受限读取 WorldCover 2021 站点窗口")
    parser.add_argument("--validate-only", action="store_true", help="只核对冻结协议与输入 hash，不创建输出目录或访问网络")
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
        protocol, _metadata, _query_manifest, _audit = _protocol_and_inputs()
        _validate_output_absent()
        if args.validate_only:
            print(json.dumps({
                "status": "VALIDATED_NO_NETWORK",
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": _sha256(PROTOCOL_PATH),
                "candidate_audit_sha256": _sha256(AUDIT_PATH),
                "site_count": len(protocol["sites"]),
                "output_dir_absent": True,
                "network_accessed": False,
            }, ensure_ascii=False, sort_keys=True))
            return 0
        return _run_all()
    except Exception as exc:
        print(f"WorldCover v1r 停止：{type(exc).__name__}: {str(exc)[:240]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
