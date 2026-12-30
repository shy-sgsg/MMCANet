"""按 L5 v1p 冻结边界顺序读取柏林 RTC 四时相双极化窗口。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_berlin_multitemporal_pilot_v1p.json")
COLLECTION_ID = "sentinel-1-rtc"
RANGE_SIZE = 65_536
WINDOW_SIZE = 256
TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{COLLECTION_ID}"
ITEM_URL_BASE = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{COLLECTION_ID}/items/"
USER_AGENT = "JDSR-Phase-L5-multitemporal-window-probe/1.0"
POLL_INTERVAL_SECONDS = 0.025
SS_COMMAND = ("ss", "-H", "-O", "-t", "-i", "-p", "-n")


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


def _get_json(url: str) -> tuple[dict[str, Any], int]:
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.load(response)
        if not isinstance(body, dict):
            raise ValueError("官方接口未返回 JSON 对象")
        return body, int(response.status)


def _transform_window(dataset: gdal.Dataset, lon: float, lat: float) -> tuple[int, int]:
    source = osr.SpatialReference()
    source.ImportFromWkt(dataset.GetProjectionRef())
    target = osr.SpatialReference()
    target.ImportFromEPSG(4326)
    if hasattr(source, "SetAxisMappingStrategy"):
        source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(target, source)
    x, y, _ = transform.TransformPoint(lon, lat)
    inverse = gdal.InvGeoTransform(dataset.GetGeoTransform())
    if inverse is None:
        raise ValueError("COG 仿射变换不可逆")
    pixel, line = gdal.ApplyGeoTransform(inverse, x, y)
    xoff = int(round(pixel - WINDOW_SIZE / 2))
    yoff = int(round(line - WINDOW_SIZE / 2))
    if xoff < 0 or yoff < 0 or xoff + WINDOW_SIZE > dataset.RasterXSize or yoff + WINDOW_SIZE > dataset.RasterYSize:
        raise ValueError("固定窗口超出 COG 栅格范围")
    return xoff, yoff


def _sanitize_gdal_error(message: str) -> str:
    safe = re.sub(r"https?://[^\s\"'<>]+", "<URL>", message, flags=re.IGNORECASE)
    safe = re.sub(r"[?&][^=\s&]+=[^&\s]+", "?<query>", safe)
    safe = re.sub(r"\b[A-Za-z0-9%+/_=-]{40,}\b", "<LONG_VALUE>", safe)
    if re.search(r"(?i)\b(?:sig|token|signature|sas)\s*=", safe):
        return "原始 GDAL 错误含疑似凭证内容，已整体省略"
    return safe[:240]


def _load_protocol() -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_REMAINING_ASSET_READS":
        raise ValueError("L5 v1p 尚未处于读取前冻结状态")
    return protocol


def _asset_stem(item_id: str, band_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", item_id) or band_name not in {"vv", "vh"}:
        raise ValueError("资产标识不符合冻结协议")
    return f"{item_id}_{band_name}"


def _protocol_asset(protocol: dict[str, Any], item_id: str, band_name: str) -> dict[str, Any]:
    matching = [a for a in protocol["assets"] if a.get("item_id") == item_id and a.get("band") == band_name]
    if len(matching) != 1 or matching[0].get("status") != "READ_IN_THIS_PROTOCOL":
        raise ValueError("资产不在 v1p 七项新增读取 allowlist 中")
    return matching[0]


def _metadata_matches(item: dict[str, Any], item_id: str, band_name: str) -> dict[str, Any]:
    properties = item.get("properties", {})
    polarizations = {str(value).upper() for value in properties.get("sar:polarizations", [])}
    asset = item.get("assets", {}).get(band_name)
    expected_date = item_id.split("_")[4][:8]
    item_datetime = properties.get("datetime")
    if (
        item.get("id") != item_id
        or properties.get("platform") != "sentinel-1c"
        or properties.get("sat:relative_orbit") != 44
        or properties.get("sat:orbit_state") != "ascending"
        or properties.get("sar:instrument_mode") != "IW"
        or not {"VV", "VH"}.issubset(polarizations)
        or not isinstance(item_datetime, str)
        or not item_datetime.startswith(f"{expected_date[:4]}-{expected_date[4:6]}-{expected_date[6:8]}")
        or not isinstance(asset, dict)
        or not asset.get("href")
    ):
        raise ValueError("实时 STAC item 的时间/平台/轨道/模式/极化/资产不符合冻结协议")
    return {"properties": properties, "asset": asset}


def _worker(output_root: Path, item_id: str, band_name: str) -> dict[str, Any]:
    protocol = _load_protocol()
    _protocol_asset(protocol, item_id, band_name)
    output_dir = Path(protocol["output_dir"])
    if output_root.as_posix() != output_dir.as_posix():
        raise ValueError("输出目录与 L5 v1p 冻结协议不匹配")
    stem = _asset_stem(item_id, band_name)
    manifest_path = output_root / f"{stem}.manifest.json"
    sample_path = output_root / f"{stem}.npz"
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "item_id": item_id,
        "band": band_name,
        "window_shape_pixels": [WINDOW_SIZE, WINDOW_SIZE],
        "range_preflight_limit_bytes": RANGE_SIZE,
        "proj_data_directory": PROJ_DATA_DIRECTORY,
        "proj_db_exists": bool(PROJ_DATA_DIRECTORY and (Path(PROJ_DATA_DIRECTORY) / "proj.db").is_file()),
        "credential_saved": False,
        "signed_url_saved": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(manifest_path, record)
    started = time.monotonic()
    stage = "token_request"
    try:
        token_record, token_status = _get_json(TOKEN_URL)
        token = token_record.get("token")
        if not isinstance(token, str) or not token:
            raise PermissionError("匿名 SAS 接口未返回读取令牌")
        stage = "item_metadata_request"
        item, item_status = _get_json(ITEM_URL_BASE + urllib.parse.quote(item_id, safe=""))
        matched = _metadata_matches(item, item_id, band_name)
        properties = matched["properties"]
        asset = matched["asset"]
        href = str(asset["href"])
        parsed_href = urllib.parse.urlsplit(href)
        source_href = urllib.parse.urlunsplit((parsed_href.scheme, parsed_href.netloc, parsed_href.path, "", ""))
        if parsed_href.scheme != "https" or not parsed_href.netloc:
            raise ValueError("STAC 资产不是 HTTPS URL")
        signed_href = source_href + "?" + token.lstrip("?")
        stage = "range_preflight"
        range_request = urllib.request.Request(
            signed_href,
            headers={
                "Accept-Encoding": "identity",
                "Range": f"bytes=0-{RANGE_SIZE - 1}",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            range_response = urllib.request.urlopen(range_request, timeout=30)
        except urllib.error.HTTPError as exc:
            range_response = exc
        with range_response:
            range_status = int(range_response.status)
            content_range = range_response.headers.get("Content-Range")
            header_bytes = range_response.read(RANGE_SIZE + 1) if range_status == 206 else b""
            if (
                range_status != 206
                or not isinstance(content_range, str)
                or not content_range.startswith(f"bytes 0-{RANGE_SIZE - 1}/")
                or len(header_bytes) != RANGE_SIZE
            ):
                raise PermissionError("资产 HTTP Range 未通过 64 KiB 边界检查；未调用 GDAL")
        print("64 KiB HTTP Range 检查通过；开始读取冻结的单极化窗口。", flush=True)

        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", "30")
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
        gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "8192")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tiff")
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("VSI_CACHE", "FALSE")
        gdal.SetCacheMax(16 * 1024 * 1024)
        dataset = None
        gdal_path = "/vsicurl/" + signed_href
        stage = "gdal_open"
        try:
            gdal.ErrorReset()
            try:
                dataset = gdal.OpenEx(gdal_path, gdal.OF_RASTER | gdal.OF_READONLY)
            except RuntimeError:
                raw_message = gdal.GetLastErrorMsg() or ""
                status_match = re.search(r"(?:HTTP(?: response)?(?: code)?|status(?: code)?)\D{0,24}([1-5][0-9]{2})", raw_message, flags=re.IGNORECASE)
                record["gdal_error"] = {
                    "type": int(gdal.GetLastErrorType()),
                    "number": int(gdal.GetLastErrorNo()),
                    "http_status": int(status_match.group(1)) if status_match else None,
                    "message_sanitized": _sanitize_gdal_error(raw_message),
                    "raw_message_saved": False,
                }
                raise OSError("GDAL_vsicurl_open_failed") from None
            if dataset is None:
                raise OSError("GDAL_vsicurl_open_returned_none")
            stage = "gdal_band_metadata"
            raster_band = dataset.GetRasterBand(1)
            if raster_band.DataType != gdal.GDT_Float32:
                raise ValueError("RTC 资产数据类型不是 float32")
            block_size = raster_band.GetBlockSize()
            stage = "coordinate_transform"
            xoff, yoff = _transform_window(dataset, *protocol["site"]["center_lon_lat"])
            print("COG 元数据检查完成；读取 256×256 像素窗口。", flush=True)
            stage = "window_read"
            values = raster_band.ReadAsArray(xoff, yoff, WINDOW_SIZE, WINDOW_SIZE)
            if values is None or values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32:
                raise ValueError("RTC 窗口 shape/dtype 不符合冻结合同")
            nodata = raster_band.GetNoDataValue()
            stage = "raster_metadata"
            raster_metadata = {
                "crs_wkt": dataset.GetProjectionRef(),
                "geo_transform": list(dataset.GetGeoTransform()),
                "block_size_pixels": [int(block_size[0]), int(block_size[1])],
                "raster_size_pixels": [int(dataset.RasterXSize), int(dataset.RasterYSize)],
            }
        finally:
            dataset = None
        valid = np.ones(values.shape, dtype=bool) if nodata is None else values != np.float32(nodata)
        if not valid.any() or not np.isfinite(values[valid]).all() or np.any(values[valid] < 0):
            raise ValueError("窗口有效像元为空、含 NaN/Inf 或出现负值")
        stage = "write_sample"
        np.savez_compressed(sample_path, values=values, valid_mask=valid.astype(np.uint8))
        record.update({
            "status": "complete",
            "anonymous_sas_http_status": token_status,
            "item_metadata_http_status": item_status,
            "sas_expiry_utc": token_record.get("msft:expiry"),
            "range_http_status": range_status,
            "range_content_range": content_range,
            "range_body_bytes_read": len(header_bytes),
            "range_body_sha256": hashlib.sha256(header_bytes).hexdigest(),
            "gdal_vsi_handler": "/vsicurl/",
            "cohort_attributes": {
                "datetime": properties.get("datetime"),
                "platform": properties.get("platform"),
                "relative_orbit": properties.get("sat:relative_orbit"),
                "orbit_state": properties.get("sat:orbit_state"),
                "instrument_mode": properties.get("sar:instrument_mode"),
                "polarizations": properties.get("sar:polarizations"),
            },
            "asset": {
                "href_without_query": source_href,
                "type": asset.get("type"),
                "raster_bands": asset.get("raster:bands"),
            },
            "raster": {
                **raster_metadata,
                "pixel_window_xy": [xoff, yoff],
                "pixel_spacing_m": [
                    float(np.hypot(raster_metadata["geo_transform"][1], raster_metadata["geo_transform"][4])),
                    float(np.hypot(raster_metadata["geo_transform"][2], raster_metadata["geo_transform"][5])),
                ],
                "dtype": str(values.dtype),
                "shape": list(values.shape),
                "nodata": nodata,
                "valid_fraction": float(valid.mean()),
                "valid_min": float(values[valid].min()),
                "valid_median": float(np.median(values[valid])),
                "valid_max": float(values[valid].max()),
                "valid_quantiles_01_50_99": np.quantile(values[valid], [0.01, 0.5, 0.99]).tolist(),
            },
            "sample": {"path": sample_path.name, "sha256": _sha256(sample_path), "size_bytes": sample_path.stat().st_size},
            "source_code_sha256": _sha256(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        _write_json(manifest_path, record)
        print("单窗口读取完成。", flush=True)
    except Exception as exc:
        record.update({
            "status": "failed",
            "failure_stage": stage,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc) if isinstance(exc, ValueError) else type(exc).__name__,
            "source_code_sha256": _sha256(Path(__file__)),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        if isinstance(exc, urllib.error.URLError):
            reason_text = str(exc.reason).lower()
            if "timed out" in reason_text or "timeout" in reason_text:
                category = "timeout"
            elif "resolve" in reason_text or "name or service" in reason_text:
                category = "dns"
            elif any(value in reason_text for value in ("reset", "refused", "unreachable", "tunnel")):
                category = "connectivity"
            else:
                category = "other"
            status = getattr(exc, "code", None)
            record["url_error"] = {
                "reason_type": type(exc.reason).__name__,
                "reason_category": category,
                "http_status": status if isinstance(status, int) else None,
                "raw_reason_saved": False,
            }
        if isinstance(exc, RuntimeError) and stage.startswith(("gdal", "coordinate", "window", "raster")):
            raw_message = gdal.GetLastErrorMsg() or ""
            status_match = re.search(r"(?:HTTP(?: response)?(?: code)?|status(?: code)?)\D{0,24}([1-5][0-9]{2})", raw_message, flags=re.IGNORECASE)
            record["gdal_error"] = {
                "type": int(gdal.GetLastErrorType()),
                "number": int(gdal.GetLastErrorNo()),
                "http_status": int(status_match.group(1)) if status_match else None,
                "message_sanitized": _sanitize_gdal_error(raw_message),
                "raw_message_saved": False,
            }
        _write_json(manifest_path, record)
        raise
    return record


def _socket_receive_snapshot(pid: int) -> dict[str, int]:
    result = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError("ss socket counter unavailable")
    counters: dict[str, int] = {}
    for line in result.stdout.splitlines():
        if f"pid={pid}," not in line:
            continue
        connection = re.match(r"^\s*(\S+)\s+\d+\s+\d+\s+(\S+)\s+(\S+)", line)
        received = re.search(r"\bbytes_received:(\d+)\b", line)
        if connection and received:
            counters["|".join(connection.groups())] = int(received.group(1))
    return counters


def _new_index(protocol: dict[str, Any]) -> dict[str, Any]:
    ref_manifest = Path(protocol["qualification_evidence"])
    if not ref_manifest.is_file():
        raise FileNotFoundError("首个 v1o 资格样本清单缺失")
    ref = json.loads(ref_manifest.read_text(encoding="utf-8"))
    if ref.get("status") != "complete" or ref.get("item_id") != protocol["assets"][0]["item_id"] or ref.get("band") != "vv":
        raise ValueError("首个 v1o 样本未通过资格检查")
    ref_sample = ref_manifest.parent / ref["sample"]["path"]
    if not ref_sample.is_file() or _sha256(ref_sample) != ref["sample"]["sha256"]:
        raise ValueError("首个 v1o 样本 hash 不匹配")
    return {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "first_asset_reference": {
            "status": "already_read_in_v1o",
            "manifest": ref_manifest.as_posix(),
            "manifest_sha256": _sha256(ref_manifest),
            "sample": ref_sample.as_posix(),
            "sample_sha256": _sha256(ref_sample),
            "network_monitor": ref.get("network_monitor"),
        },
        "assets": [],
        "scope_flags": protocol["scope_flags"],
    }


def _index_entry(
    item_id: str,
    band_name: str,
    asset_spec: dict[str, Any],
    manifest_path: Path,
    worker_result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "band": band_name,
        "protocol_status": asset_spec["status"],
        "status": worker_result.get("status"),
        "manifest": manifest_path.as_posix() if manifest_path.exists() else None,
        "manifest_sha256": _sha256(manifest_path) if manifest_path.exists() else None,
        "sample": worker_result.get("sample"),
        "raster": worker_result.get("raster"),
        "cohort_attributes": worker_result.get("cohort_attributes"),
        "network_monitor": worker_result.get("network_monitor"),
        "failure_type": worker_result.get("failure_type"),
        "failure_stage": worker_result.get("failure_stage"),
        "failure_message": worker_result.get("failure_message"),
    }


def _run_supervised(output_root: Path, item_id: str, band_name: str) -> dict[str, Any]:
    protocol = _load_protocol()
    asset_spec = _protocol_asset(protocol, item_id, band_name)
    stem = _asset_stem(item_id, band_name)
    if output_root.as_posix() != protocol["output_dir"]:
        raise ValueError("输出目录与 L5 v1p 冻结协议不匹配")
    max_bytes = int(protocol["network_budget"]["max_tcp_bytes_per_asset_worker"])
    max_idle = int(protocol["network_budget"]["per_asset_idle_timeout_seconds"])
    max_wall = int(protocol["network_budget"]["per_asset_total_wall_seconds"])
    if protocol["network_budget"].get("automatic_retry") is not False:
        raise ValueError("协议必须禁用自动重试")
    if not output_root.exists():
        output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / f"{stem}.manifest.json"
    sample_path = output_root / f"{stem}.npz"
    command_path = output_root / f"{stem}.command.txt"
    index_path = output_root / "pilot_group_manifest.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index.get("protocol_sha256") != _sha256(PROTOCOL_PATH) or index.get("status") == "failed":
            raise ValueError("已有 pilot 索引 hash 不符或存在失败项；按冻结规则停止")
    else:
        allowed_existing = {"command.txt"}
        if {p.name for p in output_root.iterdir()} - allowed_existing:
            raise FileExistsError("输出目录已有产物但无 pilot 索引；拒绝覆盖")
        index = _new_index(protocol)
        _write_json(index_path, index)
    current_asset = index.get("current_asset")
    if current_asset:
        if (current_asset.get("item_id"), current_asset.get("band")) != (item_id, band_name):
            raise RuntimeError("pilot 索引存在未完成资产；先核验当前清单，不可启动后续资产")
        if not manifest_path.is_file():
            raise RuntimeError("未完成资产没有工作进程清单；按冻结规则停止，不自动重试")
        recovered = json.loads(manifest_path.read_text(encoding="utf-8"))
        network = recovered.get("network_monitor", {})
        recovered_sample = recovered.get("sample", {})
        sample_path = output_root / f"{stem}.npz"
        valid_recovery = (
            recovered.get("status") == "complete"
            and recovered.get("protocol_sha256") == _sha256(PROTOCOL_PATH)
            and recovered.get("item_id") == item_id
            and recovered.get("band") == band_name
            and recovered_sample.get("path") == sample_path.name
            and sample_path.is_file()
            and _sha256(sample_path) == recovered_sample.get("sha256")
            and network.get("monitor_error") is False
            and network.get("stop_reason") is None
            and network.get("worker_exit_code") == 0
            and 0 < int(network.get("tcp_bytes_received_high_water_sum", 0)) < max_bytes
            and int(network.get("poll_samples_with_worker_sockets", 0)) > 0
        )
        if not valid_recovery:
            failed = _index_entry(item_id, band_name, asset_spec, manifest_path, recovered)
            failed["index_recovery"] = "failed_or_incomplete_worker_record; no retry"
            index["assets"].append(failed)
            index["current_asset"] = None
            index["status"] = "failed"
            index["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(index_path, index)
            raise RuntimeError("未完成资产记录未通过恢复核验；已停止后续读取")
        entry = _index_entry(item_id, band_name, asset_spec, manifest_path, recovered)
        entry["index_recovery"] = "worker_succeeded_before_parent_index_path_error"
        index["assets"].append(entry)
        index["current_asset"] = None
        expected_total = sum(1 for a in protocol["assets"] if a["status"] == "READ_IN_THIS_PROTOCOL")
        index["status"] = "complete" if len(index["assets"]) == expected_total else "running"
        index["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _write_json(index_path, index)
        recovered["index_recovery"] = "worker_succeeded_before_parent_index_path_error"
        return recovered
    if any(a.get("item_id") == item_id and a.get("band") == band_name for a in index["assets"]):
        raise FileExistsError("该资产已记录过读取尝试；禁止重试或覆盖")
    expected_keys = {(a["item_id"], a["band"]) for a in protocol["assets"]}
    if any((a.get("item_id"), a.get("band")) not in expected_keys for a in index["assets"]):
        raise ValueError("pilot 索引包含协议外资产")
    ordered_new_assets = [a for a in protocol["assets"] if a["status"] == "READ_IN_THIS_PROTOCOL"]
    if len(index["assets"]) >= len(ordered_new_assets):
        raise ValueError("v1p 七项新增资产均已完成读取")
    expected_next = ordered_new_assets[len(index["assets"])]
    if (expected_next["item_id"], expected_next["band"]) != (item_id, band_name):
        raise ValueError("必须严格按冻结协议顺序读取下一项资产")
    if any(p.exists() for p in (manifest_path, sample_path, command_path)):
        raise FileExistsError("本资产已有输出；拒绝覆盖")
    command = [
        sys.executable, "-u", "-m", "scripts.phase_l_l5_mpc_window_probe_v1p",
        "--worker", "--output-root", output_root.as_posix(), "--item-id", item_id, "--band", band_name,
    ]
    command_path.write_text(" ".join(command) + "\n", encoding="utf-8")
    index["current_asset"] = {"item_id": item_id, "band": band_name, "status": "running"}
    _write_json(index_path, index)

    check = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if check.returncode != 0:
        worker_result = {
            "status": "failed", "item_id": item_id, "band": band_name,
            "failure_type": "SocketMonitorUnavailable",
            "failure_message": "未启动资产读取：ss TCP 计数器不可用",
            "credential_saved": False, "signed_url_saved": False,
        }
        process_returncode = None
        high_water: dict[str, int] = {}
        samples = 0
        stop_reason = "socket_monitor_unavailable"
        monitor_error = True
    else:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        start = time.monotonic()
        last_growth = start
        high_water = {}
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
            previous_total = sum(high_water.values())
            for key, value in current.items():
                if value > high_water.get(key, 0):
                    high_water[key] = value
            total = sum(high_water.values())
            if total > previous_total:
                last_growth = now
            if total >= max_bytes:
                stop_reason = "tcp_receive_limit_reached"
                process.terminate()
                break
            if now - start >= max_wall:
                stop_reason = "wall_time_limit_reached"
                process.terminate()
                break
            if now - last_growth >= max_idle:
                stop_reason = "tcp_receive_idle_limit_reached"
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
            if value > high_water.get(key, 0):
                high_water[key] = value
        process_returncode = process.returncode
        worker_result = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
            "status": "failed", "item_id": item_id, "band": band_name,
            "failure_type": "MissingWorkerManifest", "failure_message": "工作进程未写出资产清单",
        }
        worker_result["network_monitor"] = {
            "method": "ss -H -O -t -i -p -n, worker PID scoped",
            "tcp_bytes_received_high_water_sum": sum(high_water.values()),
            "max_bytes": max_bytes,
            "socket_count_observed": len(high_water),
            "poll_samples_with_worker_sockets": samples,
            "poll_interval_seconds": POLL_INTERVAL_SECONDS,
            "monitor_error": monitor_error,
            "stop_reason": stop_reason,
            "worker_exit_code": process_returncode,
        }
        if stdout:
            worker_result["worker_stdout_lines"] = sum(1 for line in stdout.splitlines() if line.strip())
        if stop_reason or monitor_error or (worker_result.get("status") == "complete" and (samples == 0 or not high_water)):
            worker_result["status"] = "failed"
            worker_result["failure_type"] = "BoundedReadNotSatisfied"
            worker_result["failure_message"] = stop_reason or "未观测到工作进程 TCP 计数；不确认读取范围"
        elif process_returncode != 0 and worker_result.get("status") == "complete":
            worker_result["status"] = "failed"
            worker_result["failure_type"] = "WorkerExitFailure"
            worker_result["failure_message"] = "工作进程退出码非零"
        worker_result["source_code_sha256"] = _sha256(Path(__file__))
        _write_json(manifest_path, worker_result)

    entry = _index_entry(item_id, band_name, asset_spec, manifest_path, worker_result)
    index["assets"].append(entry)
    index["current_asset"] = None
    if worker_result.get("status") != "complete":
        index["status"] = "failed"
    else:
        expected_total = sum(1 for a in protocol["assets"] if a["status"] == "READ_IN_THIS_PROTOCOL")
        index["status"] = "complete" if len(index["assets"]) == expected_total else "running"
    index["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(index_path, index)
    return worker_result


def main() -> int:
    parser = argparse.ArgumentParser(description="受限读取 Sentinel-1 RTC 冻结多时相窗口")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--item-id", required=True)
    parser.add_argument("--band", choices=("vv", "vh"), required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output_root = Path(args.output_root)
    if args.worker:
        try:
            result = _worker(output_root, args.item_id, args.band)
        except Exception as exc:
            print(f"单窗口读取失败：{type(exc).__name__}", file=sys.stderr, flush=True)
            return 1
    else:
        result = _run_supervised(output_root, args.item_id, args.band)
    print(json.dumps({
        "status": result.get("status"),
        "item_id": result.get("item_id"),
        "band": result.get("band"),
        "sample": result.get("sample"),
        "network_monitor": result.get("network_monitor"),
        "gdal_error": result.get("gdal_error"),
        "failure_type": result.get("failure_type"),
        "failure_stage": result.get("failure_stage"),
    }, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
