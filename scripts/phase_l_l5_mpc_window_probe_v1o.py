"""按 L5 v1a 边界读取一景单极化 Sentinel-1 RTC 窗口。"""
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

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_asset_pilot_v1o_proj_data.json")
COLLECTION_ID = "sentinel-1-rtc"
ITEM_ID = "S1C_IW_GRDH_1SDV_20261217T165948_20261217T170013_010817_015A74_rtc"
BAND_NAME = "vv"
RANGE_SIZE = 65_536
WINDOW_SIZE = 256
TOKEN_URL = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{COLLECTION_ID}"
ITEM_URL = f"https://planetarycomputer.microsoft.com/api/stac/v1/collections/{COLLECTION_ID}/items/{ITEM_ID}"
USER_AGENT = "JDSR-Phase-L5-window-probe/1.1"
MAX_RECEIVED_BYTES = 12 * 1024 * 1024
MAX_IDLE_SECONDS = 90
MAX_WALL_SECONDS = 180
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
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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


def _run_worker(output_dir: Path) -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_RETRY":
        raise ValueError("L5 v1o AISAR PROJ 数据目录设置补充尚未冻结")
    if output_dir.as_posix() != protocol["output_dir"]:
        raise ValueError("输出目录与L5 v1o冻结协议不匹配")
    output_dir.mkdir(parents=True, exist_ok=True)
    unexpected = [path.name for path in output_dir.iterdir() if path.name != "command.txt"]
    if unexpected:
        raise FileExistsError(f"输出目录已有实验产物：{unexpected}")
    manifest_path = output_dir / "vv_window_manifest.json"
    record: dict[str, Any] = {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "item_id": ITEM_ID,
        "band": BAND_NAME,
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
        item, item_status = _get_json(ITEM_URL)
        properties = item.get("properties", {})
        asset = item.get("assets", {}).get(BAND_NAME)
        if item.get("id") != ITEM_ID or not asset or not asset.get("href"):
            raise ValueError("固定 STAC item 或 VV 资产不可用")
        if properties.get("platform") != "sentinel-1c" or properties.get("sat:relative_orbit") != 44 or properties.get("sat:orbit_state") != "ascending":
            raise ValueError("实时 item 平台/轨道与冻结协议不匹配")
        if properties.get("sar:instrument_mode") != "IW" or not {"VV", "VH"}.issubset(set(properties.get("sar:polarizations", []))):
            raise ValueError("实时 item 模式/极化与冻结协议不匹配")

        href = str(asset["href"])
        parsed_href = urllib.parse.urlsplit(href)
        source_href = urllib.parse.urlunsplit((parsed_href.scheme, parsed_href.netloc, parsed_href.path, "", ""))
        separator = "&" if "?" in source_href else "?"
        signed_href = source_href + separator + token.lstrip("?")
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
        print("64 KiB HTTP Range 检查通过；开始读取单个 VV 窗口。", flush=True)

        gdal.UseExceptions()
        gdal.SetConfigOption("GDAL_HTTP_TIMEOUT", "30")
        gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "0")
        gdal.SetConfigOption("CPL_VSIL_CURL_CHUNK_SIZE", "8192")
        gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tiff")
        gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
        gdal.SetConfigOption("VSI_CACHE", "FALSE")
        gdal.SetCacheMax(16 * 1024 * 1024)
        gdal_path = "/vsicurl/" + signed_href
        dataset = None
        stage = "gdal_open"
        try:
            gdal.ErrorReset()
            try:
                dataset = gdal.OpenEx(gdal_path, gdal.OF_RASTER | gdal.OF_READONLY)
            except RuntimeError:
                raw_message = gdal.GetLastErrorMsg() or ""
                status_match = re.search(
                    r"(?:HTTP(?: response)?(?: code)?|status(?: code)?)\D{0,24}([1-5][0-9]{2})",
                    raw_message,
                    flags=re.IGNORECASE,
                )
                record["gdal_error"] = {
                    "type": int(gdal.GetLastErrorType()),
                    "number": int(gdal.GetLastErrorNo()),
                    "http_status": int(status_match.group(1)) if status_match else None,
                    "message_sanitized": _sanitize_gdal_error(raw_message),
                    "raw_message_saved": False,
                }
                raise OSError("GDAL_vsicurl_open_failed") from None
            if dataset is None:
                raw_message = gdal.GetLastErrorMsg() or ""
                status_match = re.search(
                    r"(?:HTTP(?: response)?(?: code)?|status(?: code)?)\D{0,24}([1-5][0-9]{2})",
                    raw_message,
                    flags=re.IGNORECASE,
                )
                record["gdal_error"] = {
                    "type": int(gdal.GetLastErrorType()),
                    "number": int(gdal.GetLastErrorNo()),
                    "http_status": int(status_match.group(1)) if status_match else None,
                    "message_sanitized": _sanitize_gdal_error(raw_message),
                    "raw_message_saved": False,
                }
                raise OSError("GDAL_vsicurl_open_returned_none")
            stage = "gdal_band_metadata"
            band = dataset.GetRasterBand(1)
            if band.DataType != gdal.GDT_Float32:
                raise ValueError("VV 资产数据类型不是 float32")
            block_size = band.GetBlockSize()
            stage = "coordinate_transform"
            xoff, yoff = _transform_window(dataset, 13.41, 52.525)
            print("COG 元数据检查完成；正在读取 256×256 像素窗口。", flush=True)
            stage = "window_read"
            values = band.ReadAsArray(xoff, yoff, WINDOW_SIZE, WINDOW_SIZE)
            if values is None or values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32:
                raise ValueError("VV 窗口 shape/dtype 不符合冻结合同")
            nodata = band.GetNoDataValue()
            stage = "raster_metadata"
            raster_metadata = {
                "crs_wkt": dataset.GetProjectionRef(),
                "geo_transform": list(dataset.GetGeoTransform()),
                "block_size_pixels": [int(block_size[0]), int(block_size[1])],
            }
        finally:
            dataset = None
        valid = np.ones(values.shape, dtype=bool) if nodata is None else values != np.float32(nodata)
        if not valid.any() or not np.isfinite(values[valid]).all():
            raise ValueError("窗口有效像素为空或含 NaN/Inf")
        stage = "write_sample"
        sample_path = output_dir / "vv_window_sample.npz"
        np.savez_compressed(sample_path, vv=values, valid_mask=valid.astype(np.uint8))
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
                "pixel_spacing_m": [float(np.hypot(raster_metadata["geo_transform"][1], raster_metadata["geo_transform"][4])), float(np.hypot(raster_metadata["geo_transform"][2], raster_metadata["geo_transform"][5]))],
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
        dataset = None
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
            reason = exc.reason
            reason_text = str(reason).lower()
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
                "reason_type": type(reason).__name__,
                "reason_category": category,
                "http_status": status if isinstance(status, int) else None,
                "raw_reason_saved": False,
            }
        if isinstance(exc, RuntimeError) and stage.startswith(("gdal", "coordinate", "window", "raster")):
            raw_message = gdal.GetLastErrorMsg() or ""
            status_match = re.search(
                r"(?:HTTP(?: response)?(?: code)?|status(?: code)?)\D{0,24}([1-5][0-9]{2})",
                raw_message,
                flags=re.IGNORECASE,
            )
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
        if not connection or not received:
            continue
        key = "|".join(connection.groups())
        counters[key] = int(received.group(1))
    return counters


def _run_supervised(output_dir: Path) -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_RETRY":
        raise ValueError("L5 v1o AISAR PROJ 数据目录设置补充尚未冻结")
    if output_dir.as_posix() != protocol["output_dir"]:
        raise ValueError("输出目录与L5 v1o冻结协议不匹配")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.phase_l_l5_mpc_window_probe_v1o",
        "--worker",
        "--output-dir",
        output_dir.as_posix(),
    ]
    (output_dir / "command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")
    check = subprocess.run(SS_COMMAND, capture_output=True, text=True, check=False)
    if check.returncode != 0:
        record = {
            "status": "failed",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": _sha256(PROTOCOL_PATH),
            "source_code_sha256": _sha256(Path(__file__)),
            "failure_type": "SocketMonitorUnavailable",
            "failure_message": "未启动资产读取：ss TCP 计数器不可用",
            "credential_saved": False,
            "signed_url_saved": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _write_json(output_dir / "vv_window_manifest.json", record)
        return record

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
        previous_total = sum(high_water.values())
        for key, value in current.items():
            if value > high_water.get(key, 0):
                high_water[key] = value
        total = sum(high_water.values())
        if total > previous_total:
            last_growth = now
        if total >= MAX_RECEIVED_BYTES:
            stop_reason = "tcp_receive_limit_reached"
            process.terminate()
            break
        if now - start >= MAX_WALL_SECONDS:
            stop_reason = "wall_time_limit_reached"
            process.terminate()
            break
        if now - last_growth >= MAX_IDLE_SECONDS:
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
    total = sum(high_water.values())

    manifest_path = output_dir / "vv_window_manifest.json"
    if manifest_path.exists():
        record = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        record = {
            "status": "failed",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": _sha256(PROTOCOL_PATH),
            "item_id": ITEM_ID,
            "band": BAND_NAME,
            "credential_saved": False,
            "signed_url_saved": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        }
    record["network_monitor"] = {
        "method": "ss -H -O -t -i -p -n, worker PID scoped",
        "tcp_bytes_received_high_water_sum": total,
        "max_bytes": MAX_RECEIVED_BYTES,
        "socket_count_observed": len(high_water),
        "poll_samples_with_worker_sockets": samples,
        "poll_interval_seconds": POLL_INTERVAL_SECONDS,
        "monitor_error": monitor_error,
        "stop_reason": stop_reason,
        "worker_exit_code": process.returncode,
    }
    if stop_reason or monitor_error or (record.get("status") == "complete" and (samples == 0 or not high_water)):
        record["status"] = "failed"
        record["failure_type"] = "BoundedReadNotSatisfied"
        record["failure_message"] = stop_reason or "未观测到工作进程 TCP 计数；不确认读取范围"
    elif process.returncode != 0 and record.get("status") == "complete":
        record["status"] = "failed"
        record["failure_type"] = "WorkerExitFailure"
        record["failure_message"] = "工作进程退出码非零"
    record["source_code_sha256"] = _sha256(Path(__file__))
    if stdout:
        record["worker_stdout_lines"] = sum(1 for line in stdout.splitlines() if line.strip())
    record["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(manifest_path, record)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="受限读取 Sentinel-1 RTC 的单个 VV 窗口")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if args.worker:
        try:
            result = _run_worker(output_dir)
        except Exception as exc:
            print(f"单窗口读取失败：{type(exc).__name__}", file=sys.stderr, flush=True)
            return 1
    else:
        result = _run_supervised(output_dir)
    print(json.dumps({
        "status": result.get("status"),
        "item_id": result.get("item_id"),
        "sample": result.get("sample"),
        "network_monitor": result.get("network_monitor"),
        "gdal_error": result.get("gdal_error"),
        "failure_type": result.get("failure_type"),
    }, ensure_ascii=False, sort_keys=True))
    return 0 if result.get("status") == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
