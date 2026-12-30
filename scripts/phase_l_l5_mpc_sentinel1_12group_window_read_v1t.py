"""读取冻结 v1t 的 12 组 Sentinel-1 RTC 四时相 VV/VH 小窗口。"""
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
import urllib.parse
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

from scripts.phase_l_l5_mpc_window_probe_v1p import (
    POLL_INTERVAL_SECONDS,
    RANGE_SIZE,
    SS_COMMAND,
    _get_json,
    _sha256,
    _socket_receive_snapshot,
    _write_json,
)

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_sentinel1_12group_window_read_v1t.json")
METADATA_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_geography_candidates_20261218_v1q/candidate_metadata.json"
)
AUDIT_PATH = METADATA_PATH.with_name("candidate_independent_audit.json")
WORLDCOVER_SUMMARY_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1s/worldcover_classification_summary.json"
)
WORLDCOVER_AUDIT_PATH = WORLDCOVER_SUMMARY_PATH.with_name("worldcover_independent_audit.json")
OUTPUT_ROOT = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t"
)
MANIFEST_PATH = OUTPUT_ROOT / "sentinel1_window_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "sentinel1_qualification_summary.json"
USER_AGENT = "JDSR-Phase-L5-12group-RTC-window-reader/1.0"
COLLECTION_ID = "sentinel-1-rtc"
ASSET_HOST = "sentinel1euwestrtc.blob.core.windows.net"
WINDOW_SIZE = 256


def _protocol_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase-l-l5-mpc-sentinel1-12group-window-read-v1t" or protocol.get("status") != "FROZEN_BEFORE_V1T_COG_PIXEL_READS":
        raise ValueError("v1t 协议未冻结或协议标识不匹配")
    if protocol.get("output_dir") != OUTPUT_ROOT.as_posix():
        raise ValueError("v1t 输出目录不匹配")
    if protocol.get("scope_flags", {}).get("sentinel1_cog_pixels_read") is not False:
        raise ValueError("v1t 开始前的 Sentinel-1 像元读取标记必须为 false")
    frozen = protocol["evidence_inputs"]
    if (
        _sha256(Path(frozen["candidate_protocol"])) != frozen["candidate_protocol_sha256"]
        or _sha256(METADATA_PATH) != frozen["candidate_metadata_sha256"]
        or _sha256(AUDIT_PATH) != frozen["candidate_audit_sha256"]
    ):
        raise ValueError("v1q 候选协议、元数据或审计 hash 与 v1t 不匹配")
    if metadata.get("status") != "complete" or audit.get("status") != "PASS_METADATA_CANDIDATES_ONLY":
        raise ValueError("v1q STAC 候选元数据审计未通过")
    if any(audit.get(flag) is not False for flag in ("all_asset_requests", "all_cog_reads", "all_sar_pixel_reads")):
        raise ValueError("v1q 元数据阶段包含冻结边界外的数据访问")
    wc_evidence = protocol["evidence_inputs"]
    wc_summary = json.loads(WORLDCOVER_SUMMARY_PATH.read_text(encoding="utf-8"))
    wc_audit = json.loads(WORLDCOVER_AUDIT_PATH.read_text(encoding="utf-8"))
    if (
        _sha256(Path(wc_evidence["worldcover_protocol"])) != wc_evidence["worldcover_protocol_sha256"]
        or _sha256(WORLDCOVER_SUMMARY_PATH) != wc_evidence["worldcover_summary_sha256"]
        or _sha256(WORLDCOVER_AUDIT_PATH) != wc_evidence["worldcover_audit_sha256"]
        or wc_audit.get("status") != "PASS_WORLDCOVER_SAMPLES_AND_DIVERSITY_GATE"
        or wc_summary.get("worldcover_2021_broad_class_diversity_gate") != "PASS"
    ):
        raise ValueError("WorldCover 2021 辅助分类证据 hash/门槛与冻结 v1t 不匹配")
    groups = protocol.get("groups", [])
    selected = metadata.get("selected_metadata_candidates", [])
    if len(groups) != 12 or [g.get("candidate_id") for g in groups] != [g.get("candidate_id") for g in selected]:
        raise ValueError("v1t 候选组与冻结 v1q 候选不一致")
    source_keys: set[str] = set()
    asset_keys: set[tuple[str, str]] = set()
    for frozen_group, source_group in zip(groups, selected, strict=True):
        bundle = source_group["bundle"]
        if frozen_group["center_lon_lat"] != source_group["coordinates_lon_lat"]:
            raise ValueError(f"{frozen_group['candidate_id']} 中心坐标与 v1q 不一致")
        items = frozen_group["metadata_group"]["items"]
        if len(items) != 4 or len({item["date_utc"] for item in items}) != 4:
            raise ValueError(f"{frozen_group['candidate_id']} 时相数不等于四")
        if [item["item_id"] for item in items] != [item["item_id"] for item in bundle["items"]]:
            raise ValueError(f"{frozen_group['candidate_id']} STAC item allowlist 不一致")
        if any(item["platform"] != bundle["platform"] or item["relative_orbit"] != bundle["relative_orbit"] or item["orbit_state"] != bundle["orbit_state"] or item["instrument_mode"] != bundle["instrument_mode"] for item in items):
            raise ValueError(f"{frozen_group['candidate_id']} 同组轨道/模式约束不满足")
        for item in items:
            if set(item["polarizations"]) != {"vv", "vh"}:
                raise ValueError(f"{frozen_group['candidate_id']} 时相未冻结 VV/VH 双极化")
            source_key = item["source_key"]
            if source_key in source_keys:
                raise ValueError("不同地理组复用了平台与绝对轨道来源键")
            source_keys.add(source_key)
            for band in ("vv", "vh"):
                key = (item["item_id"], band)
                if key in asset_keys:
                    raise ValueError("v1t 资产 allowlist 存在重复 item/polarization")
                asset_keys.add(key)
    if len(source_keys) != 48 or len(asset_keys) != 96:
        raise ValueError("v1t 必须冻结 48 个独立 acquisition 与 96 个极化资产")
    if protocol["read_limits"].get("automatic_retry") is not False:
        raise ValueError("v1t 必须禁用自动重试")
    if int(protocol["read_limits"]["per_asset_range_preflight_bytes"]) != RANGE_SIZE:
        raise ValueError("v1t HTTP Range 预检大小与执行器不匹配")
    return protocol, metadata, audit


def _all_assets(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for group in protocol["groups"]:
        for item in group["metadata_group"]["items"]:
            for band in ("vv", "vh"):
                result.append({
                    "candidate_id": group["candidate_id"],
                    "center_lon_lat": group["center_lon_lat"],
                    "provisional_landcover_hypothesis": group["provisional_landcover_hypothesis"],
                    "worldcover_2021_qualifying_classes": group["worldcover_2021_qualifying_classes"],
                    **item,
                    "band": band,
                })
    return result


def _asset_id(asset: dict[str, Any]) -> str:
    if not re.fullmatch(r"[A-Z0-9-]+", asset["candidate_id"]) or not re.fullmatch(r"[A-Za-z0-9_-]+", asset["item_id"]):
        raise ValueError("冻结资产标识包含非法字符")
    return f"{asset['candidate_id']}__{asset['date_utc'].replace('-', '')}__{asset['band'].upper()}"


def _asset_paths(asset: dict[str, Any]) -> tuple[Path, Path]:
    stem = _asset_id(asset)
    return OUTPUT_ROOT / f"{stem}.npz", OUTPUT_ROOT / f"{stem}.manifest.json"


def _expected_asset(protocol: dict[str, Any], item_id: str, band: str) -> dict[str, Any]:
    matches = [asset for asset in _all_assets(protocol) if asset["item_id"] == item_id and asset["band"] == band]
    if len(matches) != 1:
        raise ValueError("资产不在冻结 v1t allowlist")
    return matches[0]


def _metadata_matches(item: dict[str, Any], expected: dict[str, Any], band: str) -> dict[str, Any]:
    props = item.get("properties", {})
    asset = item.get("assets", {}).get(band)
    pols = {str(value).lower() for value in props.get("sar:polarizations", [])}
    actual_datetime = props.get("datetime")
    band_meta = asset.get("raster:bands", []) if isinstance(asset, dict) else []
    if (
        item.get("id") != expected["item_id"]
        or str(props.get("platform", "")).lower() != expected["platform"].lower()
        or int(props.get("sat:relative_orbit", -1)) != int(expected["relative_orbit"])
        or str(props.get("sat:orbit_state", "")).lower() != expected["orbit_state"]
        or str(props.get("sar:instrument_mode", "")).upper() != expected["instrument_mode"]
        or not {"vv", "vh"}.issubset(pols)
        or not isinstance(actual_datetime, str)
        or actual_datetime[:10] != expected["date_utc"]
        or not isinstance(asset, dict)
        or not isinstance(asset.get("href"), str)
        or not band_meta
        or str(band_meta[0].get("data_type", "")).lower() != "float32"
        or float(band_meta[0].get("spatial_resolution", 0) or 0) != 10.0
        or float(band_meta[0].get("nodata", -1)) != -32768.0
    ):
        raise ValueError("实时 STAC item/asset 不符合冻结的平台、日期、轨道、极化或类型合同")
    href = str(asset["href"])
    parsed = urllib.parse.urlsplit(href)
    if parsed.scheme != "https" or parsed.hostname != ASSET_HOST:
        raise ValueError("STAC COG host 不在冻结 allowlist")
    unsigned_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", ""))
    return {"properties": props, "asset": asset, "unsigned_url": unsigned_url}


def _read_worker(protocol: dict[str, Any], item_id: str, band_name: str) -> dict[str, Any]:
    expected = _expected_asset(protocol, item_id, band_name)
    sample_path, asset_manifest_path = _asset_paths(expected)
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "candidate_id": expected["candidate_id"],
        "item_id": item_id,
        "date_utc": expected["date_utc"],
        "band": band_name,
        "asset_id": _asset_id(expected),
        "credential_saved": False,
        "signed_url_saved": False,
        "test_set_accessed": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    parent = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    current = parent.get("current_asset")
    if parent.get("status") != "running" or current != {"asset_id": record["asset_id"], "item_id": item_id, "band": band_name, "status": "running"}:
        raise ValueError("工作进程资产与父清单当前项不匹配")
    if sample_path.exists() or asset_manifest_path.exists():
        raise FileExistsError("该资产已有输出；拒绝覆盖或重试")
    started = time.monotonic()
    stage = "sas_token_request"
    try:
        token_url = protocol["dataset_source"]["token_url"]
        token_record, token_status = _get_json(token_url)
        token = token_record.get("token")
        if not isinstance(token, str) or not token:
            raise PermissionError("公开 SAS 接口未返回可用 token")
        time.sleep(float(protocol["read_limits"]["minimum_metadata_request_interval_seconds"]))
        stage = "item_metadata_request"
        item_url = protocol["dataset_source"]["item_stac_url_template"].format(item_id=urllib.parse.quote(item_id, safe=""))
        item, item_status = _get_json(item_url)
        matched = _metadata_matches(item, expected, band_name)
        source_url = matched["unsigned_url"]
        signed_url = source_url + "?" + token.lstrip("?")
        stage = "range_preflight"
        range_request = urllib.request.Request(
            signed_url,
            headers={"Accept-Encoding": "identity", "Range": f"bytes=0-{RANGE_SIZE - 1}", "User-Agent": USER_AGENT},
        )
        try:
            response = urllib.request.urlopen(range_request, timeout=int(protocol["read_limits"]["http_timeout_seconds"]))
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            range_status = int(response.status)
            content_range = response.headers.get("Content-Range")
            range_body = response.read(RANGE_SIZE + 1) if range_status == 206 else b""
            if range_status != 206 or not isinstance(content_range, str) or not re.fullmatch(rf"bytes 0-{RANGE_SIZE - 1}/\d+", content_range) or len(range_body) != RANGE_SIZE:
                raise PermissionError("RTC 资产 HTTP Range 未通过 64 KiB 边界检查；未调用 GDAL")

        stage = "gdal_open"
        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", str(int(protocol["read_limits"]["http_timeout_seconds"])))
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
        gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "8192")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.tiff")
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("VSI_CACHE", "FALSE")
        gdal.SetCacheMax(16 * 1024 * 1024)
        dataset = gdal.OpenEx("/vsicurl/" + signed_url, gdal.OF_RASTER | gdal.OF_READONLY)
        if dataset is None:
            raise OSError("RTC COG 打开失败")
        try:
            stage = "raster_metadata"
            band = dataset.GetRasterBand(1)
            if dataset.RasterCount != 1 or band is None or band.DataType != gdal.GDT_Float32:
                raise ValueError("RTC COG 不是单波段 float32")
            nodata = band.GetNoDataValue()
            if nodata is None or float(nodata) != -32768.0:
                raise ValueError("RTC COG nodata 不符合冻结的 -32768 合同")
            projection = dataset.GetProjectionRef()
            source_srs = osr.SpatialReference()
            if source_srs.ImportFromWkt(projection) != 0:
                raise ValueError("RTC COG CRS 无法解析")
            lonlat_srs = osr.SpatialReference()
            lonlat_srs.ImportFromEPSG(4326)
            if hasattr(source_srs, "SetAxisMappingStrategy"):
                source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                lonlat_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            transform = osr.CoordinateTransformation(lonlat_srs, source_srs)
            longitude, latitude = expected["center_lon_lat"]
            center_x, center_y, _ = transform.TransformPoint(float(longitude), float(latitude))
            inverse = gdal.InvGeoTransform(dataset.GetGeoTransform())
            if inverse is None:
                raise ValueError("RTC COG 仿射变换不可逆")
            pixel, line = gdal.ApplyGeoTransform(inverse, center_x, center_y)
            xoff = int(round(pixel - WINDOW_SIZE / 2))
            yoff = int(round(line - WINDOW_SIZE / 2))
            if xoff < 0 or yoff < 0 or xoff + WINDOW_SIZE > dataset.RasterXSize or yoff + WINDOW_SIZE > dataset.RasterYSize:
                raise ValueError("冻结 256×256 RTC 窗口超出资产范围")
            source_gt = dataset.GetGeoTransform()
            window_origin_x, window_origin_y = gdal.ApplyGeoTransform(source_gt, xoff, yoff)
            window_gt = [window_origin_x, source_gt[1], source_gt[2], window_origin_y, source_gt[4], source_gt[5]]
            pixel_spacing = [
                float(math.hypot(source_gt[1], source_gt[4])),
                float(math.hypot(source_gt[2], source_gt[5])),
            ]
            linear_units = float(source_srs.GetLinearUnits()) if source_srs.IsProjected() else None
            pixel_spacing_m = [value * linear_units for value in pixel_spacing] if linear_units else None
            crs_epsg = source_srs.GetAuthorityCode(None)
            crs_authority = source_srs.GetAuthorityName(None)
            raster_info = {
                "crs_wkt": projection,
                "crs_authority": f"{crs_authority}:{crs_epsg}" if crs_authority and crs_epsg else None,
                "linear_units_to_meters": linear_units,
                "geo_transform": [float(value) for value in source_gt],
                "window_geo_transform": window_gt,
                "raster_size_pixels": [int(dataset.RasterXSize), int(dataset.RasterYSize)],
                "block_size_pixels": [int(value) for value in band.GetBlockSize()],
                "pixel_spacing_native_units": pixel_spacing,
                "pixel_spacing_meters": pixel_spacing_m,
                "pixel_window_xy": [xoff, yoff],
                "window_shape_pixels": [WINDOW_SIZE, WINDOW_SIZE],
                "window_center_map_xy": [float(center_x), float(center_y)],
                "nodata": float(nodata),
                "dtype": "float32",
            }
            stage = "window_read"
            values = band.ReadAsArray(xoff, yoff, WINDOW_SIZE, WINDOW_SIZE)
        finally:
            dataset = None
        if values is None or values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32:
            raise ValueError("RTC 窗口 shape/dtype 不符合冻结合同")
        valid = (values != np.float32(nodata)) & np.isfinite(values) & (values >= 0)
        valid_fraction = float(valid.mean())
        if valid_fraction < float(protocol["window_rules"]["minimum_valid_fraction"]):
            raise ValueError("RTC 窗口有效像元比例低于冻结的 0.90")
        invalid_nodata = values == np.float32(nodata)
        other_invalid = ~valid & ~invalid_nodata
        if not valid.any():
            raise ValueError("RTC 窗口没有可用有效像元")
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(sample_path, values=values, valid_mask=valid.astype(np.uint8))
        quantiles = np.quantile(values[valid], [0.01, 0.5, 0.99]).astype(float).tolist()
        record.update({
            "status": "complete",
            "anonymous_sas_http_status": token_status,
            "sas_expiry_utc": token_record.get("msft:expiry"),
            "item_metadata_http_status": item_status,
            "range_http_status": range_status,
            "range_content_range": content_range,
            "range_body_bytes_read": len(range_body),
            "range_body_sha256": hashlib.sha256(range_body).hexdigest(),
            "gdal_vsi_handler": "/vsicurl/",
            "asset": {
                "href_without_query": source_url,
                "type": matched["asset"].get("type"),
                "raster_bands": matched["asset"].get("raster:bands"),
            },
            "cohort_attributes": {
                "datetime": matched["properties"].get("datetime"),
                "platform": matched["properties"].get("platform"),
                "relative_orbit": matched["properties"].get("sat:relative_orbit"),
                "absolute_orbit": matched["properties"].get("sat:absolute_orbit"),
                "orbit_state": matched["properties"].get("sat:orbit_state"),
                "instrument_mode": matched["properties"].get("sar:instrument_mode"),
                "polarizations": matched["properties"].get("sar:polarizations"),
            },
            "raster": {
                **raster_info,
                "valid_fraction": valid_fraction,
                "valid_pixel_count": int(valid.sum()),
                "nodata_pixel_count": int(invalid_nodata.sum()),
                "other_invalid_pixel_count": int(other_invalid.sum()),
                "valid_min": float(values[valid].min()),
                "valid_median": float(np.median(values[valid])),
                "valid_max": float(values[valid].max()),
                "valid_quantiles_01_50_99": quantiles,
                "positive_fraction_among_valid": float(np.mean(values[valid] > 0)),
            },
            "sample": {"path": sample_path.name, "sha256": _sha256(sample_path), "size_bytes": sample_path.stat().st_size},
            "proj_data_directory": PROJ_DATA_DIRECTORY,
            "proj_db_exists": bool(PROJ_DATA_DIRECTORY and (Path(PROJ_DATA_DIRECTORY) / "proj.db").is_file()),
            "source_code_sha256": _sha256(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(asset_manifest_path, record)
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_stage": stage,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc)[:200] if isinstance(exc, (ValueError, PermissionError, FileExistsError)) else type(exc).__name__,
            "source_code_sha256": _sha256(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(asset_manifest_path, record)
    return record


def _worker_supervised(protocol: dict[str, Any], asset: dict[str, Any]) -> dict[str, Any]:
    item_id, band_name = asset["item_id"], asset["band"]
    current_id = _asset_id(asset)
    command = [sys.executable, "-u", "-m", "scripts.phase_l_l5_mpc_sentinel1_12group_window_read_v1t", "--worker", "--item-id", item_id, "--band", band_name]
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["current_asset"] = {"asset_id": current_id, "item_id": item_id, "band": band_name, "status": "running"}
    manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(MANIFEST_PATH, manifest)
    if subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False).returncode != 0:
        return {"status": "failed", "asset_id": current_id, "failure_type": "SocketMonitorUnavailable", "failure_message": "ss TCP 计数器不可用", "network_monitor": {"monitor_error": True, "stop_reason": "socket_monitor_unavailable"}}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    start = time.monotonic()
    last_growth = start
    max_bytes = int(protocol["read_limits"]["per_asset_tcp_bytes_received_max"])
    max_idle = int(protocol["read_limits"]["asset_worker_idle_timeout_seconds"])
    max_wall = int(protocol["read_limits"]["asset_worker_wall_timeout_seconds"])
    high_water: dict[str, int] = {}
    samples = 0
    stop_reason = None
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
        previous = sum(high_water.values())
        for key, value in current.items():
            high_water[key] = max(high_water.get(key, 0), value)
        total = sum(high_water.values())
        if total > previous:
            last_growth = now
        if total >= max_bytes:
            stop_reason = "asset_tcp_limit_reached"
            process.terminate()
            break
        if now - start >= max_wall:
            stop_reason = "asset_worker_wall_timeout"
            process.terminate()
            break
        if now - last_growth >= max_idle:
            stop_reason = "asset_worker_idle_timeout"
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
        result = {"status": "failed", "asset_id": current_id, "failure_type": "MissingWorkerResult"}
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
        result["failure_message"] = stop_reason or "未观测到 worker TCP 计数，无法确认读取范围"
    elif process.returncode != 0 and result.get("status") == "complete":
        result["status"] = "failed"
        result["failure_type"] = "WorkerExitFailure"
    return result


def _new_manifest(protocol: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "candidate_protocol_sha256": protocol["evidence_inputs"]["candidate_protocol_sha256"],
        "candidate_metadata_sha256": protocol["evidence_inputs"]["candidate_metadata_sha256"],
        "candidate_audit_sha256": protocol["evidence_inputs"]["candidate_audit_sha256"],
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": protocol["dataset_source"],
        "assets": [],
        "current_asset": None,
        "network": {
            "method": "worker PID-scoped ss TCP bytes_received high-water sum",
            "total_tcp_bytes_received_high_water_sum": 0,
            "total_limit_bytes": int(protocol["read_limits"]["all_96_asset_tcp_bytes_received_max"]),
            "retry_count": 0,
        },
        "scope_flags": {
            "sentinel1_cog_pixels_read": False,
            "sar_test_set_accessed": False,
            "training_started": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
    }


def _summary(protocol: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    by_group: dict[str, list[dict[str, Any]]] = {group["candidate_id"]: [] for group in protocol["groups"]}
    for asset in manifest["assets"]:
        by_group[asset["candidate_id"]].append(asset)
    groups = []
    aligned_group_count = 0
    for group in protocol["groups"]:
        assets = by_group[group["candidate_id"]]
        dates = sorted({asset["date_utc"] for asset in assets})
        all_pixels = len(assets) == 8 and len(dates) == 4
        per_band: dict[str, list[dict[str, Any]]] = {"vv": [], "vh": []}
        for asset in assets:
            per_band[asset["band"]].append(asset)
        aligned = all_pixels
        alignment_reason = ""
        reference = assets[0]["raster"] if assets else {}
        for current in assets[1:]:
            raster = current["raster"]
            spacing_a = raster.get("pixel_spacing_meters") or []
            spacing_b = reference.get("pixel_spacing_meters") or []
            affine_a = raster.get("window_geo_transform") or []
            affine_b = reference.get("window_geo_transform") or []
            if (
                raster.get("crs_authority") != reference.get("crs_authority")
                or raster.get("window_shape_pixels") != reference.get("window_shape_pixels")
                or len(spacing_a) != len(spacing_b)
                or len(affine_a) != len(affine_b)
                or any(abs(a - b) > 0.01 for a, b in zip(spacing_a, spacing_b, strict=True))
                or any(abs(a - b) > 0.01 for a, b in zip(affine_a, affine_b, strict=True))
            ):
                aligned = False
                alignment_reason = "VV/VH 四时相 CRS/尺寸/像元大小/仿射变换不满足 0.01 m 栅格一致门槛"
                break
        if aligned:
            aligned_group_count += 1
        groups.append({
            "candidate_id": group["candidate_id"],
            "provisional_landcover_hypothesis": group["provisional_landcover_hypothesis"],
            "worldcover_2021_qualifying_classes": group["worldcover_2021_qualifying_classes"],
            "asset_count": len(assets),
            "unique_dates": dates,
            "valid_fraction_min": min((asset["raster"]["valid_fraction"] for asset in assets), default=None),
            "temporal_pixel_grid_aligned_vv_vh": aligned,
            "alignment_failure": alignment_reason or None,
            "does_not_claim_clean_reference_or_recovery_metrics": True,
        })
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "manifest_sha256": _sha256(MANIFEST_PATH),
        "status": "complete",
        "group_count": len(groups),
        "asset_count": len(manifest["assets"]),
        "expected_asset_count": 96,
        "temporally_pixel_aligned_group_count": aligned_group_count,
        "groups": groups,
        "interpretation": "仅报告 RTC 数据覆盖、值域/有效像元和配准可用性；WorldCover 2021 仅作辅助分类；不计算恢复质量，不把多时相相关解释为纯 speckle 噪声相关。",
        "scope_flags": manifest["scope_flags"],
        "network": manifest["network"],
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _run_all() -> int:
    protocol, _metadata, _audit = _protocol_inputs()
    if OUTPUT_ROOT.exists():
        raise FileExistsError("v1t 输出目录已存在；拒绝覆盖或自动重试")
    if subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False).returncode != 0:
        raise RuntimeError("ss TCP 计数器不可用；尚未请求资产")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    manifest = _new_manifest(protocol)
    manifest["source_code_sha256"] = _sha256(Path(__file__))
    manifest["imported_v1p_sampler_sha256"] = _sha256(Path("scripts/phase_l_l5_mpc_window_probe_v1p.py"))
    _write_json(MANIFEST_PATH, manifest)
    total_limit = int(protocol["read_limits"]["all_96_asset_tcp_bytes_received_max"])
    for position, asset in enumerate(_all_assets(protocol)):
        result = _worker_supervised(protocol, asset)
        _, asset_manifest_path = _asset_paths(asset)
        if result.get("status") in {"complete", "failed"}:
            _write_json(asset_manifest_path, result)
        manifest["assets"].append(result)
        manifest["current_asset"] = None
        manifest["network"]["total_tcp_bytes_received_high_water_sum"] += int(
            result.get("network_monitor", {}).get("tcp_bytes_received_high_water_sum", 0)
        )
        if result.get("status") == "complete":
            manifest["scope_flags"]["sentinel1_cog_pixels_read"] = True
        manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if manifest["network"]["total_tcp_bytes_received_high_water_sum"] >= total_limit:
            result["status"] = "failed"
            result["failure_type"] = "AggregateTcpLimitReached"
            result["failure_message"] = "v1t 累计 TCP 字节触及冻结上限"
        if result.get("status") != "complete":
            manifest["status"] = "failed"
            manifest["failure"] = {
                "asset_id": result.get("asset_id", _asset_id(asset)),
                "candidate_id": asset["candidate_id"],
                "failure_type": result.get("failure_type"),
                "failure_stage": result.get("failure_stage"),
                "failure_message": result.get("failure_message", "RTC 资产读取失败"),
            }
            manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(MANIFEST_PATH, manifest)
            print(f"{asset['candidate_id']} {asset['date_utc']} {asset['band']} 失败；停止后续资产且不重试。", file=sys.stderr)
            return 1
        if manifest["network"]["total_tcp_bytes_received_high_water_sum"] > total_limit:
            raise RuntimeError("v1t 累计网络边界超限")
        _write_json(MANIFEST_PATH, manifest)
        if position == 0 or (position + 1) % 8 == 0:
            print(
                f"已完成 {position + 1}/96 个窗口；当前 {asset['candidate_id']} {asset['date_utc']} {asset['band']}，"
                f"有效像元 {result['raster']['valid_fraction']:.3%}。",
                flush=True,
            )
        time.sleep(float(protocol["read_limits"]["minimum_metadata_request_interval_seconds"]))
    manifest["status"] = "complete"
    manifest["current_asset"] = None
    manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(MANIFEST_PATH, manifest)
    summary = _summary(protocol, manifest)
    _write_json(SUMMARY_PATH, summary)
    print(
        f"96 个 RTC 窗口已读取；12 组中有 {summary['temporally_pixel_aligned_group_count']} 组通过像素网格对齐门槛。",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="受限读取 12 组 Sentinel-1 RTC 时相窗口")
    parser.add_argument("--validate-only", action="store_true", help="只核对协议和输入 hash，不访问网络或建输出目录")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--item-id")
    parser.add_argument("--band", choices=("vv", "vh"))
    args = parser.parse_args()
    try:
        protocol, _metadata, _audit = _protocol_inputs()
        if args.worker:
            if not args.item_id or not args.band or not MANIFEST_PATH.is_file():
                raise ValueError("工作进程参数或父清单缺失")
            result = _read_worker(protocol, args.item_id, args.band)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0 if result.get("status") == "complete" else 1
        if OUTPUT_ROOT.exists():
            raise FileExistsError("v1t 输出目录已存在；拒绝覆盖")
        if args.validate_only:
            assets = _all_assets(protocol)
            print(json.dumps({
                "status": "VALIDATED_NO_NETWORK",
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": _sha256(PROTOCOL_PATH),
                "group_count": len(protocol["groups"]),
                "asset_count": len(assets),
                "output_dir_absent": True,
                "network_accessed": False,
            }, ensure_ascii=False, sort_keys=True))
            return 0
        return _run_all()
    except Exception as exc:
        print(f"Sentinel-1 v1t 停止：{type(exc).__name__}: {str(exc)[:240]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
