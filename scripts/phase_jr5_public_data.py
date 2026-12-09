"""有边界的 Phase JR5 公开 SAR 元数据与窗口读取。"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlencode, urlsplit, urlunsplit

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_i6r_public_data as phase_i6r
import phase_j_cog
from phase_j_public_data import PublicCOGDownloader, TransferBudget, _atomic_json


DEFAULT_PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr5_public_geographic_extension_v1_20261207.json"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments/phase_jr5_public_development_20261207_v1"
DEFAULT_BACKOFF_SECONDS = (1.0, 2.0)


def _is_transient_read_error(error: BaseException) -> bool:
    if isinstance(error, socket.gaierror) and error.errno == socket.EAI_AGAIN:
        return True
    if isinstance(error, (TimeoutError, ConnectionError, http.client.HTTPException)):
        return True
    if isinstance(error, RuntimeError):
        message = str(error)
        if re.search(r"\bHTTP (?:429|5\d{2})\b", message):
            return True
        if message in {
            "metadata response was shorter than Content-Length",
            "range response ended before the requested byte count",
        }:
            return True
    return False


def classify_window_failure(error: BaseException) -> str:
    """区分网络重试耗尽、源数据完整性问题与本地写入错误。"""
    if isinstance(error, socket.gaierror) or _is_transient_read_error(error):
        return "NETWORK_READ_EXHAUSTED"
    if isinstance(error, OSError):
        return "LOCAL_IO_FAILURE"
    if isinstance(error, (ValueError, TypeError)):
        return "SOURCE_INTEGRITY_FAILURE"
    return "OTHER_FAILURE"


def _record_failure_category(record: Mapping[str, Any]) -> str:
    category = record.get("failure_category")
    if category:
        return str(category)
    # 旧 manifest 没有 failure_category；仅按明确异常类型兼容重试耗尽的网络记录。
    error_type = str(record.get("error_type", ""))
    message = str(record.get("error", ""))
    if error_type in {"TimeoutError", "ConnectionError", "gaierror", "HTTPException"}:
        return "NETWORK_READ_EXHAUSTED"
    if error_type == "RuntimeError" and _is_transient_read_error(RuntimeError(message)):
        return "NETWORK_READ_EXHAUSTED"
    if error_type in {"ValueError", "TypeError"}:
        return "SOURCE_INTEGRITY_FAILURE"
    if error_type in {"OSError", "FileNotFoundError", "PermissionError"}:
        return "LOCAL_IO_FAILURE"
    return "OTHER_FAILURE"


def recover_pending_window(
    output_path: str | Path,
    record: dict[str, Any],
    *,
    expected_shape: tuple[int, int],
    local_path: str | None = None,
) -> bool:
    """核验 os.replace 后尚未记入 COMPLETE 的 PENDING 窗口并安全续接。"""
    output_path = Path(output_path)
    if record.get("status") != "PENDING" or not output_path.is_file():
        return False
    try:
        values = np.load(output_path, allow_pickle=False)
    except Exception as error:
        raise RuntimeError(f"pending window cannot be decoded after interruption: {output_path}") from error
    if tuple(values.shape) != tuple(expected_shape) or values.dtype.kind not in "fiu":
        raise ValueError(f"pending window shape or dtype differs from freeze: {output_path}")
    values = np.asarray(values)
    record.update({
        "status": "RECOVERED_AFTER_INTERRUPTION",
        "window_sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
        "dtype": str(values.dtype),
        "shape": list(values.shape),
        "local_path": local_path or output_path.name,
        "local_size_bytes": output_path.stat().st_size,
        "local_sha256": _sha256_file(output_path),
        "response_body_bytes": None,
        "network_response_bytes_unknown": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    })
    return True


def retry_public_read(
    operation: Callable[[], Any],
    *,
    deadline_monotonic: float,
    max_retries: int = 2,
    backoff_seconds: tuple[float, ...] = DEFAULT_BACKOFF_SECONDS,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """对短暂网络错误最多重试两次；绝不重试校验或协议错误。"""
    if not 0 <= max_retries <= 2:
        raise ValueError("max_retries must be between zero and the frozen limit of two")
    if len(backoff_seconds) < max_retries or any(value < 0 for value in backoff_seconds[:max_retries]):
        raise ValueError("backoff_seconds does not cover the configured retries")

    retries = 0
    while True:
        if monotonic() >= deadline_monotonic:
            raise TimeoutError("Phase JR5 total network deadline reached")
        try:
            return operation()
        except Exception as error:
            if not _is_transient_read_error(error) or retries >= max_retries:
                raise
            delay = float(backoff_seconds[retries])
            remaining = deadline_monotonic - monotonic()
            if delay >= remaining:
                raise TimeoutError("Phase JR5 total network deadline reached before retry") from error
            sleep(delay)
            retries += 1


def read_frozen_cog_window(
    downloader: PublicCOGDownloader,
    href: str,
    *,
    expected_etag: str,
    row_off: int,
    col_off: int,
    height: int,
    width: int,
    deadline_monotonic: float | None = None,
    max_retries: int = 2,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
):
    """在任何像元范围读取前核对冻结 ETag，再对瞬时读取失败作有限重试。"""
    if not expected_etag:
        raise ValueError("frozen source ETag is required")
    deadline = deadline_monotonic or downloader.deadline_monotonic
    if deadline is None:
        raise ValueError("a total network deadline is required")
    original_open = downloader.open_range_reader

    def open_pinned(source_href: str):
        reader = original_open(source_href)
        if reader.etag != expected_etag:
            reader.close()
            raise ValueError("source ETag differs from the frozen candidate manifest")
        return reader

    downloader.open_range_reader = open_pinned
    try:
        return retry_public_read(
            lambda: phase_j_cog.read_cog_window(
                downloader,
                href,
                row_off=row_off,
                col_off=col_off,
                height=height,
                width=width,
            ),
            deadline_monotonic=deadline,
            max_retries=max_retries,
            monotonic=monotonic,
            sleep=sleep,
        )
    finally:
        downloader.open_range_reader = original_open


def _with_query(url: str, params: Mapping[str, str] | None) -> str:
    if not params:
        return url
    parts = urlsplit(url)
    query = parts.query
    added = urlencode(params)
    query = f"{query}&{added}" if query else added
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, parts.fragment))


def discover_public_group(
    *,
    tile: str,
    year: int,
    output_dir: str | Path,
    downloader: PublicCOGDownloader,
) -> dict[str, Any]:
    """复用已审计的 DE Africa 元数据选择器，同时用持久预算和重试读取。"""
    legacy_budget = phase_i6r.TransferBudget(
        downloader.budget.maximum_bytes,
        already_received_bytes=downloader.budget.received_bytes,
    )

    def fetch_metadata(
        url: str,
        *,
        budget: Any,
        params: Mapping[str, str] | None = None,
        accept: str = "application/json, application/xml;q=0.9, */*;q=0.1",
        maximum_response_bytes: int = phase_i6r.MAX_METADATA_RESPONSE_BYTES,
        timeout_seconds: int = 30,
    ) -> tuple[bytes, dict[str, Any]]:
        del timeout_seconds
        request_url = _with_query(url, params)
        try:
            body = retry_public_read(
                lambda: downloader.fetch_metadata(
                    request_url,
                    maximum_response_bytes=maximum_response_bytes,
                ),
                deadline_monotonic=downloader.deadline_monotonic or float("inf"),
            )
        finally:
            budget.received_bytes = downloader.budget.received_bytes
        safe_url = phase_i6r.sanitize_url_for_log(request_url)
        return body, {
            "content_type": accept,
            "etag": None,
            "content_length": str(len(body)),
            "status": 200,
            "received_body_bytes": len(body),
            "url": safe_url,
        }

    previous_fetch = phase_i6r._fetch_bytes
    phase_i6r._fetch_bytes = fetch_metadata
    try:
        return phase_i6r.discover_tile_year(
            tile=tile,
            year=year,
            output_dir=output_dir,
            budget=legacy_budget,
        )
    finally:
        phase_i6r._fetch_bytes = previous_fetch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_q_screen(
    vv_by_index: Mapping[int, np.ndarray],
    mask_by_index: Mapping[int, np.ndarray],
    *,
    q_indices: list[int],
    reference_a_indices: list[int],
    reference_b_indices: list[int],
    minimum_valid_fraction: float,
    minimum_common_valid_fraction: float,
) -> dict[str, Any]:
    """按预注册的像元覆盖门筛查 Q 子集；只作开发数据可用性判断。"""
    expected = set(map(int, q_indices))
    if set(map(int, vv_by_index)) != expected or set(map(int, mask_by_index)) != expected:
        raise ValueError("Q screen arrays do not match the frozen date indices")
    reference_indices = set(map(int, reference_a_indices + reference_b_indices))
    if not reference_indices.issubset(expected) or set(reference_a_indices) & set(reference_b_indices):
        raise ValueError("Q reference indices must be frozen, disjoint members of the Q subset")

    shape: tuple[int, ...] | None = None
    valid_by_index: dict[int, np.ndarray] = {}
    valid_fractions: dict[str, float] = {}
    mask_counts: dict[str, dict[str, int]] = {}
    for index in q_indices:
        vv = np.asarray(vv_by_index[int(index)])
        mask = np.asarray(mask_by_index[int(index)])
        if vv.ndim != 2 or vv.shape != mask.shape:
            raise ValueError(f"Q VV/MASK shapes differ at date index {index}")
        if shape is None:
            shape = vv.shape
        elif vv.shape != shape:
            raise ValueError("Q arrays do not share one frozen window shape")
        valid = (mask == 1) & np.isfinite(vv)
        valid_by_index[int(index)] = valid
        valid_fractions[str(index)] = float(valid.mean())
        mask_counts[str(index)] = {
            "nodata_zero": int(np.count_nonzero(mask == 0)),
            "valid_one": int(np.count_nonzero(mask == 1)),
            "invalid_two": int(np.count_nonzero(mask == 2)),
            "other": int(np.count_nonzero(~np.isin(mask, (0, 1, 2)))),
        }

    common = np.logical_and.reduce([valid_by_index[int(index)] for index in q_indices])
    common_fraction = float(common.mean())
    enough_each = all(value >= minimum_valid_fraction for value in valid_fractions.values())
    enough_common = common_fraction >= minimum_common_valid_fraction
    stable_reference_diagnostic: dict[str, Any] = {
        "mean_relative_difference_a_b": None,
        "spatial_correlation_a_b": None,
        "common_valid_pixel_count": int(common.sum()),
    }
    if common.any() and reference_a_indices and reference_b_indices:
        ref_a = np.mean(np.stack([np.asarray(vv_by_index[int(i)], dtype=np.float64) for i in reference_a_indices]), axis=0)
        ref_b = np.mean(np.stack([np.asarray(vv_by_index[int(i)], dtype=np.float64) for i in reference_b_indices]), axis=0)
        mean_a = float(ref_a[common].mean())
        mean_b = float(ref_b[common].mean())
        denominator = max((abs(mean_a) + abs(mean_b)) / 2.0, 1e-12)
        stable_reference_diagnostic["mean_relative_difference_a_b"] = abs(mean_a - mean_b) / denominator
        if float(ref_a[common].std()) > 0 and float(ref_b[common].std()) > 0:
            stable_reference_diagnostic["spatial_correlation_a_b"] = float(np.corrcoef(ref_a[common], ref_b[common])[0, 1])

    passed = enough_each and enough_common
    return {
        "status": "Q_SCREEN_PASS_DATA_USABLE_DEVELOPMENT_ONLY" if passed else "Q_SCREEN_FAIL_COVERAGE",
        "q_indices_zero_based": list(map(int, q_indices)),
        "valid_fraction_by_index": valid_fractions,
        "mask_value_counts_by_index": mask_counts,
        "common_valid_fraction": common_fraction,
        "minimum_valid_fraction_per_date": float(minimum_valid_fraction),
        "minimum_common_valid_fraction": float(minimum_common_valid_fraction),
        "stable_reference_diagnostics": stable_reference_diagnostic,
        "eligible_for_remaining_dates_read": passed,
        "development_only": True,
        "formal_qualification": False,
        "clean_reference_claim": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }


def groups_with_final_q_read_failures(
    records: list[Mapping[str, Any]],
    *,
    q_indices: list[int],
    assets: list[str],
) -> set[str]:
    """返回已耗尽读取重试的 Q 组；不影响其他独立地理组。"""
    indices = set(map(int, q_indices))
    asset_keys = {str(asset).upper() for asset in assets}
    return {
        str(row["group_id"])
        for row in records
        if row.get("status") == "FAILED_FINAL"
        and int(row.get("date_index", -1)) in indices
        and str(row.get("asset", "")).upper() in asset_keys
    }


def _metadata_candidate_dirs(output_root: str | Path, tile: str) -> list[Path]:
    base = Path(output_root) / "metadata" / tile
    return [base, *sorted(base.glob("attempt_[0-9][0-9]"))]


def find_successful_metadata_dir(output_root: str | Path, tile: str) -> Path | None:
    successful = []
    for candidate_dir in _metadata_candidate_dirs(output_root, tile):
        path = candidate_dir / "candidate_manifest.json"
        if not path.is_file():
            continue
        if _read_json(path).get("status") == "METADATA_CANDIDATES_SELECTED_RASTER_NOT_READ":
            successful.append(candidate_dir)
    if len(successful) > 1:
        raise RuntimeError(f"multiple successful metadata selections exist for tile {tile}")
    return successful[0] if successful else None


def next_metadata_attempt_dir(output_root: str | Path, tile: str) -> Path:
    base = Path(output_root) / "metadata" / tile
    if not base.exists():
        return base
    largest_attempt = 1
    for candidate_dir in base.glob("attempt_[0-9][0-9]"):
        match = re.fullmatch(r"attempt_(\d{2})", candidate_dir.name)
        if match:
            largest_attempt = max(largest_attempt, int(match.group(1)))
    return base / f"attempt_{largest_attempt + 1:02d}"


def freeze_pixel_windows(protocol_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    """只从已落盘 STAC 元数据推导并冻结像素窗口，不读取 raster 像元。"""
    protocol_path = Path(protocol_path)
    output_root = Path(output_root)
    destination = output_root / "window_freeze.json"
    if destination.exists():
        raise FileExistsError(destination)
    protocol = _read_json(protocol_path)
    protocol_sha256 = _sha256_file(protocol_path)
    groups: dict[str, Any] = {}
    height = int(protocol["q_screen"]["window"]["height_pixels"])
    width = int(protocol["q_screen"]["window"]["width_pixels"])

    for group in protocol["groups"]:
        candidate_dir = find_successful_metadata_dir(output_root, str(group["region_code"]))
        if candidate_dir is None:
            raise FileNotFoundError(f"no successful metadata-only selection for {group['region_code']}")
        candidate_path = candidate_dir / "candidate_manifest.json"
        candidate = _read_json(candidate_path)
        if candidate.get("status") != "METADATA_CANDIDATES_SELECTED_RASTER_NOT_READ":
            raise ValueError("candidate manifest does not confirm metadata-only selection")
        if candidate.get("protected_access", {}).get("raster_pixels_read") is not False:
            raise ValueError("candidate manifest does not confirm zero raster pixel reads")
        members = candidate.get("items", [])
        if len(members) != 12:
            raise ValueError("each frozen geographic group must contain exactly twelve metadata-selected dates")

        ordered_members = sorted(members, key=lambda row: (str(row.get("acquisition_utc", "")), str(row["item_id"])))
        grid_signature: tuple[Any, ...] | None = None
        sidecar_hashes: dict[str, str] = {}
        for member in ordered_members:
            sidecar = candidate_dir / member["metadata_sidecar"]["path"]
            item = _read_json(sidecar)
            assets = item.get("assets", {})
            vv = assets.get("vv") or {}
            mask = assets.get("mask") or {}
            shape = vv.get("proj:shape")
            transform = vv.get("proj:transform")
            epsg = vv.get("proj:epsg") or item.get("properties", {}).get("proj:epsg")
            if not shape or not transform or epsg is None or len(transform) < 6:
                raise ValueError(f"STAC sidecar lacks frozen VV grid metadata: {member['item_id']}")
            signature = (tuple(map(int, shape)), tuple(map(float, transform[:6])), int(epsg))
            mask_signature = (
                tuple(map(int, mask.get("proj:shape", []))),
                tuple(map(float, (mask.get("proj:transform") or [])[:6])),
                int(mask.get("proj:epsg") or epsg),
            )
            if signature != mask_signature:
                raise ValueError(f"VV and MASK grids differ in STAC metadata: {member['item_id']}")
            if grid_signature is None:
                grid_signature = signature
            elif signature != grid_signature:
                raise ValueError(f"selected dates have inconsistent STAC grids: {member['item_id']}")
            sidecar_hashes[member["item_id"]] = _sha256_file(sidecar)

        assert grid_signature is not None
        shape, transform, epsg = grid_signature
        image_height, image_width = shape
        xres, xskew, xorigin, yskew, yres, yorigin = transform
        if xskew != 0.0 or yskew != 0.0 or xres == 0 or yres == 0:
            raise ValueError("rotated or degenerate STAC grids are unsupported for this frozen window")
        center_col = (float(group["longitude"]) - xorigin) / xres
        center_row = (float(group["latitude"]) - yorigin) / yres
        col_off = int(round(center_col - width / 2))
        row_off = int(round(center_row - height / 2))
        if min(row_off, col_off) < 0 or row_off + height > image_height or col_off + width > image_width:
            raise ValueError(f"protocol center does not fit the frozen STAC grid: {group['group_id']}")
        left = xorigin + col_off * xres
        top = yorigin + row_off * yres
        groups[str(group["group_id"])] = {
            "region_code": group["region_code"],
            "candidate_manifest_sha256": _sha256_file(candidate_path),
            "stac_sidecar_sha256": sidecar_hashes,
            "selected_item_ids_chronological": [row["item_id"] for row in ordered_members],
            "grid": {
                "crs": f"EPSG:{epsg}",
                "width": image_width,
                "height": image_height,
                "transform": list(transform),
            },
            "window": {
                "row_off": row_off,
                "col_off": col_off,
                "height": height,
                "width": width,
                "center_longitude": float(group["longitude"]),
                "center_latitude": float(group["latitude"]),
                "bounds_crs": [left, top + height * yres, left + width * xres, top],
                "transform": [xres, 0.0, left, 0.0, yres, top],
            },
        }

    result = {
        "schema_version": 1,
        "status": "FROZEN_BEFORE_ANY_RASTER_PIXEL_READ",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "groups": groups,
        "protected_access": {
            "historical_confirmation_accessed": False,
            "historical_test_accessed": False,
            "raster_pixels_read": False,
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(dict(value), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _load_run_contract(protocol_path: Path, output_root: Path):
    protocol = _load_protocol(protocol_path)
    protocol_sha = _sha256_file(protocol_path)
    discovery_path = output_root / "metadata_discovery_manifest.json"
    window_path = output_root / "window_freeze.json"
    discovery = _read_json(discovery_path)
    frozen = _read_json(window_path)
    if discovery.get("protocol_sha256") != protocol_sha or frozen.get("protocol_sha256") != protocol_sha:
        raise ValueError("metadata or frozen window does not match the JR5 protocol")
    if frozen.get("status") != "FROZEN_BEFORE_ANY_RASTER_PIXEL_READ":
        raise ValueError("raster pixel window is not frozen")
    if frozen.get("protected_access", {}).get("raster_pixels_read") is not False:
        raise ValueError("window freeze does not confirm zero prior raster pixel reads")
    candidates: dict[str, dict[str, Any]] = {}
    candidate_dirs: dict[str, Path] = {}
    for group in protocol["groups"]:
        group_id, tile = str(group["group_id"]), str(group["region_code"])
        candidate_dir = find_successful_metadata_dir(output_root, tile)
        if candidate_dir is None:
            raise FileNotFoundError(f"successful metadata selection is missing for {tile}")
        candidate_path = candidate_dir / "candidate_manifest.json"
        if _sha256_file(candidate_path) != frozen["groups"][group_id]["candidate_manifest_sha256"]:
            raise ValueError(f"candidate metadata changed after freeze: {tile}")
        candidates[group_id] = _read_json(candidate_path)
        candidate_dirs[group_id] = candidate_dir
    return protocol, protocol_sha, discovery, frozen, candidates, candidate_dirs


def _new_downloader(protocol: Mapping[str, Any], output_root: Path) -> PublicCOGDownloader:
    network = protocol["network_policy"]
    deadline = _read_json(output_root / "network_deadline.json")["deadline_utc"]
    remaining = (datetime.fromisoformat(deadline.replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise TimeoutError("Phase JR5 total network deadline reached")
    budget = TransferBudget(
        int(network["cumulative_response_body_limit_bytes"]),
        state_path=output_root / "network_budget.json",
    )
    return PublicCOGDownloader(
        budget=budget,
        access_log_path=output_root / "network_access.jsonl",
        chunk_size=int(network["range_chunk_size_bytes_max"]),
        connect_timeout_seconds=float(network["connect_timeout_seconds"]),
        read_timeout_seconds=float(network["read_timeout_seconds"]),
        deadline_monotonic=time.monotonic() + remaining,
    )


def _check_disk_budget(output_root: Path, protocol: Mapping[str, Any]) -> None:
    policy = protocol["network_policy"]
    current_bytes = sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())
    if current_bytes > int(policy["maximum_new_persistent_bytes"]):
        raise RuntimeError("Phase JR5 persistent output budget exceeded")
    if shutil.disk_usage(output_root).free < int(policy["minimum_free_disk_bytes"]):
        raise RuntimeError("minimum free disk space for Phase JR5 is unavailable")


def _window_data_path(output_root: Path, group_id: str, item_id: str, asset: str) -> Path:
    return output_root / "data" / "q_windows" / group_id / f"{item_id}_{asset.upper()}.npy"


def _load_window_manifest(path: Path, *, protocol_sha: str, freeze_sha: str, discovery_sha: str) -> dict[str, Any]:
    if path.exists():
        manifest = _read_json(path)
        expected = {
            "protocol_sha256": protocol_sha,
            "window_freeze_sha256": freeze_sha,
            "metadata_discovery_manifest_sha256": discovery_sha,
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError("existing window manifest differs from frozen inputs")
        return manifest
    return {
        "schema_version": 1,
        "status": "IN_PROGRESS",
        "protocol_sha256": protocol_sha,
        "window_freeze_sha256": freeze_sha,
        "metadata_discovery_manifest_sha256": discovery_sha,
        "records": [],
        "stage_calls": [],
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }


def acquire_frozen_windows(
    protocol_path: str | Path,
    output_root: str | Path,
    *,
    indices_by_group: Mapping[str, list[int]],
    stage: str,
) -> dict[str, Any]:
    """读取预先冻结的 VV/MASK 窗口，按每个输出和访问记录安全续跑。"""
    protocol_path, output_root = Path(protocol_path), Path(output_root)
    protocol, protocol_sha, discovery, frozen, candidates, _candidate_dirs = _load_run_contract(protocol_path, output_root)
    downloader = _new_downloader(protocol, output_root)
    _check_disk_budget(output_root, protocol)
    window_path = output_root / "window_freeze.json"
    discovery_path = output_root / "metadata_discovery_manifest.json"
    manifest_path = output_root / "window_data_manifest.json"
    manifest = _load_window_manifest(
        manifest_path,
        protocol_sha=protocol_sha,
        freeze_sha=_sha256_file(window_path),
        discovery_sha=_sha256_file(discovery_path),
    )
    records = manifest["records"]
    record_by_key = {(row["group_id"], int(row["date_index"]), row["asset"]): row for row in records}
    q_indices = list(map(int, protocol["q_screen"]["date_indices_zero_based"]))
    failed_q_groups = groups_with_final_q_read_failures(
        records,
        q_indices=q_indices,
        assets=list(protocol["q_screen"]["assets"]),
    )

    for group in protocol["groups"]:
        group_id = str(group["group_id"])
        if group_id not in indices_by_group:
            continue
        group_failed = stage == "q_screen_dates" and group_id in failed_q_groups
        if group_failed:
            continue
        group_freeze = frozen["groups"][group_id]
        candidate = candidates[group_id]
        member_by_id = {row["item_id"]: row for row in candidate["items"]}
        for raw_index in indices_by_group[group_id]:
            date_index = int(raw_index)
            if not 0 <= date_index < len(group_freeze["selected_item_ids_chronological"]):
                raise ValueError(f"frozen date index is out of range: {group_id}/{date_index}")
            item_id = group_freeze["selected_item_ids_chronological"][date_index]
            if item_id not in member_by_id:
                raise ValueError(f"frozen date is absent from candidate metadata: {group_id}/{item_id}")
            item = member_by_id[item_id]
            for asset in protocol["q_screen"]["assets"]:
                asset_key = str(asset).upper()
                key = (group_id, date_index, asset_key)
                existing = record_by_key.get(key)
                if existing and existing.get("status") in {"COMPLETE", "RECOVERED_AFTER_INTERRUPTION"}:
                    saved = output_root / existing["local_path"]
                    if not saved.is_file() or _sha256_file(saved) != existing["local_sha256"]:
                        raise RuntimeError(f"saved frozen window differs from its manifest: {saved}")
                    continue
                if existing and existing.get("status") == "FAILED_FINAL":
                    if stage == "q_screen_dates":
                        group_failed = True
                        break
                    raise RuntimeError(f"prior final read failure requires a frozen amendment: {key}")
                output_path = _window_data_path(output_root, group_id, item_id, asset_key)
                if existing and existing.get("status") == "PENDING" and output_path.exists():
                    recovered = recover_pending_window(
                        output_path,
                        existing,
                        expected_shape=(int(group_freeze["window"]["height"]), int(group_freeze["window"]["width"])),
                        local_path=str(output_path.relative_to(output_root)),
                    )
                    if recovered:
                        _write_json_atomic(manifest_path, manifest)
                        _check_disk_budget(output_root, protocol)
                        continue
                if output_path.exists():
                    raise FileExistsError(f"window array exists without a complete manifest row: {output_path}")
                source = item["assets"][str(asset).lower()]
                href, expected_etag = source.get("href"), source.get("etag")
                if not href or not expected_etag:
                    raise ValueError(f"frozen asset href/ETag is missing: {item_id}/{asset_key}")
                win = group_freeze["window"]
                record = existing or {
                    "group_id": group_id,
                    "region_code": group["region_code"],
                    "date_index": date_index,
                    "item_id": item_id,
                    "acquisition_utc": item.get("acquisition_utc"),
                    "role": item.get("role"),
                    "asset": asset_key,
                    "source_asset_href_redacted": href,
                    "source_etag": expected_etag,
                    "window": win,
                    "crs": group_freeze["grid"]["crs"],
                    "attempt_count": 0,
                }
                record.update({"status": "PENDING", "attempt_count": int(record["attempt_count"]) + 1})
                if existing is None:
                    records.append(record)
                    record_by_key[key] = record
                _write_json_atomic(manifest_path, manifest)
                _check_disk_budget(output_root, protocol)
                before_bytes = downloader.budget.received_bytes
                try:
                    values = read_frozen_cog_window(
                        downloader,
                        str(href),
                        expected_etag=str(expected_etag),
                        row_off=int(win["row_off"]),
                        col_off=int(win["col_off"]),
                        height=int(win["height"]),
                        width=int(win["width"]),
                    )
                    if tuple(values.shape) != (int(win["height"]), int(win["width"])):
                        raise ValueError(f"decoded window shape differs from freeze: {item_id}/{asset_key}")
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    temp = output_path.with_name(f"{output_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
                    with temp.open("xb") as stream:
                        np.save(stream, values, allow_pickle=False)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temp, output_path)
                    record.update({
                        "status": "COMPLETE",
                        "window_sha256": hashlib.sha256(np.asarray(values).tobytes(order="C")).hexdigest(),
                        "dtype": str(values.dtype),
                        "shape": list(values.shape),
                        "local_path": str(output_path.relative_to(output_root)),
                        "local_size_bytes": output_path.stat().st_size,
                        "local_sha256": _sha256_file(output_path),
                        "response_body_bytes": downloader.budget.received_bytes - before_bytes,
                        "completed_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    })
                    _write_json_atomic(manifest_path, manifest)
                    _check_disk_budget(output_root, protocol)
                except Exception as error:
                    record.update({
                        "status": "FAILED_FINAL",
                        "failure_category": classify_window_failure(error),
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "response_body_bytes": downloader.budget.received_bytes - before_bytes,
                    })
                    _write_json_atomic(manifest_path, manifest)
                    if stage == "q_screen_dates":
                        group_failed = True
                    else:
                        raise
                if group_failed:
                    break
            if group_failed:
                break

    manifest["stage_calls"].append({
        "stage": stage,
        "indices_by_group": {key: list(map(int, value)) for key, value in indices_by_group.items()},
        "record_count": len(records),
        "recorded_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    })
    manifest["status"] = (
        "PARTIAL_FINAL_Q_READ_FAILURE"
        if groups_with_final_q_read_failures(
            records,
            q_indices=q_indices,
            assets=list(protocol["q_screen"]["assets"]),
        )
        else "REQUESTED_WINDOWS_COMPLETE"
    )
    _write_json_atomic(manifest_path, manifest)
    return manifest


def screen_q_windows(protocol_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    """汇总 Q 子集覆盖率；该检查不产生参考资格或独立泛化结论。"""
    protocol_path, output_root = Path(protocol_path), Path(output_root)
    protocol, protocol_sha, _discovery, frozen, _candidates, _candidate_dirs = _load_run_contract(protocol_path, output_root)
    manifest_path = output_root / "window_data_manifest.json"
    manifest = _read_json(manifest_path)
    all_records = {
        (row["group_id"], int(row["date_index"]), row["asset"]): row
        for row in manifest["records"]
    }
    records = {
        (row["group_id"], int(row["date_index"]), row["asset"]): row
        for row in manifest["records"]
        if row.get("status") in {"COMPLETE", "RECOVERED_AFTER_INTERRUPTION"}
    }
    q = protocol["q_screen"]
    indices = list(map(int, q["date_indices_zero_based"]))
    roles = protocol["metadata_selection"]["split_if_q_screen_passes"]
    summaries: dict[str, Any] = {}
    for group in protocol["groups"]:
        group_id = str(group["group_id"])
        missing_keys = []
        for date_index in indices:
            item_id = frozen["groups"][group_id]["selected_item_ids_chronological"][date_index]
            for asset in ("VV", "MASK"):
                if (group_id, date_index, asset) not in records:
                    missing_keys.append((group_id, date_index, asset, item_id))
        if missing_keys:
            categories = {
                _record_failure_category(row)
                for group_id, date_index, asset, _item_id in missing_keys
                if (row := all_records.get((group_id, date_index, asset), {})).get("status") == "FAILED_FINAL"
            }
            summaries[group_id] = {
                "status": (
                    "Q_SCREEN_UNASSESSABLE_NETWORK_READ_FAILURE"
                    if "NETWORK_READ_EXHAUSTED" in categories
                    else "Q_SCREEN_UNASSESSABLE_INTEGRITY_OR_LOCAL_IO"
                    if categories
                    else "Q_SCREEN_INCOMPLETE_WINDOW_READS"
                ),
                "failure_categories": sorted(categories),
                "missing_windows": [
                    {"date_index": date_index, "asset": asset, "item_id": item_id}
                    for _group_id, date_index, asset, item_id in missing_keys
                ],
                "eligible_for_remaining_dates_read": False,
                "development_only": True,
                "formal_qualification": False,
                "clean_reference_claim": False,
                "test_set_accessed": False,
                "historical_confirmation_accessed": False,
            }
            continue
        vv_by_index: dict[int, np.ndarray] = {}
        mask_by_index: dict[int, np.ndarray] = {}
        for date_index in indices:
            item_id = frozen["groups"][group_id]["selected_item_ids_chronological"][date_index]
            for asset, target in (("VV", vv_by_index), ("MASK", mask_by_index)):
                row = records.get((group_id, date_index, asset))
                if row is None:
                    raise FileNotFoundError(f"Q window is incomplete: {group_id}/{item_id}/{asset}")
                saved = output_root / row["local_path"]
                if _sha256_file(saved) != row["local_sha256"]:
                    raise ValueError(f"Q window hash mismatch: {saved}")
                target[date_index] = np.load(saved, allow_pickle=False)
        summary = evaluate_q_screen(
            vv_by_index,
            mask_by_index,
            q_indices=indices,
            reference_a_indices=[i for i in roles["reference_a_indices_zero_based"] if i in indices],
            reference_b_indices=[i for i in roles["reference_b_indices_zero_based"] if i in indices],
            minimum_valid_fraction=float(q["engineering_screen"]["minimum_valid_fraction_per_date"]),
            minimum_common_valid_fraction=float(q["engineering_screen"]["minimum_common_valid_fraction"]),
        )
        summary["region_code"] = group["region_code"]
        summary["window"] = frozen["groups"][group_id]["window"]
        summaries[group_id] = summary
    incomplete = any(row["status"].startswith(("Q_SCREEN_UNASSESSABLE_", "Q_SCREEN_INCOMPLETE_")) for row in summaries.values())
    network_failure = any(row["status"] == "Q_SCREEN_UNASSESSABLE_NETWORK_READ_FAILURE" for row in summaries.values())
    other_read_failure = any(row["status"] == "Q_SCREEN_UNASSESSABLE_INTEGRITY_OR_LOCAL_IO" for row in summaries.values())
    all_pass = all(row["eligible_for_remaining_dates_read"] for row in summaries.values()) and not incomplete
    result = {
        "schema_version": 1,
        "status": (
            "Q_SCREEN_PASS_DATA_USABLE_DEVELOPMENT_ONLY"
            if all_pass
            else "Q_SCREEN_INCOMPLETE_NETWORK"
            if network_failure
            else "Q_SCREEN_INCOMPLETE_READ_ERROR"
            if other_read_failure
            else "Q_SCREEN_INCOMPLETE_WINDOW_READS"
            if incomplete
            else "Q_SCREEN_MIXED_OR_FAIL"
        ),
        "protocol_sha256": protocol_sha,
        "window_freeze_sha256": _sha256_file(output_root / "window_freeze.json"),
        "window_data_manifest_sha256": _sha256_file(manifest_path),
        "groups": summaries,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
        "independent_confirmation": False,
        "clean_reference_claim": False,
    }
    destination = output_root / "q_screen_summary.json"
    if destination.exists():
        raise FileExistsError(destination)
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return result


def acquire_remaining_windows(protocol_path: str | Path, output_root: str | Path) -> dict[str, Any]:
    protocol_path, output_root = Path(protocol_path), Path(output_root)
    protocol = _load_protocol(protocol_path)
    screen = _read_json(output_root / "q_screen_summary.json")
    if screen.get("protocol_sha256") != _sha256_file(protocol_path):
        raise ValueError("Q screen result does not match the frozen JR5 protocol")
    q_indices = set(map(int, protocol["q_screen"]["date_indices_zero_based"]))
    remaining = sorted(set(range(12)) - q_indices)
    indices_by_group = {
        group_id: remaining
        for group_id, summary in screen["groups"].items()
        if summary.get("eligible_for_remaining_dates_read") is True
    }
    if not indices_by_group:
        return _read_json(output_root / "window_data_manifest.json")
    return acquire_frozen_windows(
        protocol_path,
        output_root,
        indices_by_group=indices_by_group,
        stage="remaining_dates_after_q_screen",
    )


def _load_protocol(path: Path) -> dict[str, Any]:
    protocol = _read_json(path)
    if protocol.get("protocol_id") != "phase_jr5_public_geographic_extension_v1_20261207":
        raise ValueError("unexpected JR5 public-data protocol")
    return protocol


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="有上限地选择 Digital Earth Africa SAR 元数据并冻结读取窗口。")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {
        "discover": "按冻结的 tile/year 查询公开 STAC 元数据",
        "freeze-windows": "仅从 STAC 元数据冻结所有 SAR 像素窗口",
        "read-q": "读取冻结的少量 Q 日期 VV/MASK 窗口",
        "screen-q": "依据冻结覆盖条件筛查 Q 日期窗口",
        "read-remaining": "仅为 Q 筛查通过的组读取其余日期窗口",
    }
    for command, help_text in commands.items():
        command_parser = subparsers.add_parser(command, help=help_text)
        command_parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
        command_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    args = parser.parse_args(argv)

    protocol = _load_protocol(args.protocol)
    if args.command == "freeze-windows":
        result = freeze_pixel_windows(args.protocol, args.output_root)
        print(json.dumps({"status": result["status"], "groups": sorted(result["groups"])}, ensure_ascii=False))
        return 0
    if args.command == "read-q":
        q_indices = list(map(int, protocol["q_screen"]["date_indices_zero_based"]))
        indices_by_group = {str(group["group_id"]): q_indices for group in protocol["groups"]}
        result = acquire_frozen_windows(
            args.protocol,
            args.output_root,
            indices_by_group=indices_by_group,
            stage="q_screen_dates",
        )
        print(json.dumps({"status": result["status"], "record_count": len(result["records"])}, ensure_ascii=False))
        return 0
    if args.command == "screen-q":
        result = screen_q_windows(args.protocol, args.output_root)
        print(json.dumps({"status": result["status"], "groups": sorted(result["groups"])}, ensure_ascii=False))
        return 0
    if args.command == "read-remaining":
        result = acquire_remaining_windows(args.protocol, args.output_root)
        print(json.dumps({"status": result["status"], "record_count": len(result["records"])}, ensure_ascii=False))
        return 0

    args.output_root.mkdir(parents=True, exist_ok=True)
    deadline_path = args.output_root / "network_deadline.json"
    if deadline_path.exists():
        deadline_record = _read_json(deadline_path)
    else:
        now = datetime.now(timezone.utc)
        deadline_record = {
            "started_at_utc": now.isoformat().replace("+00:00", "Z"),
            "deadline_utc": (now + timedelta(seconds=int(protocol["network_policy"]["total_deadline_seconds"]))).isoformat().replace("+00:00", "Z"),
        }
        _atomic_json(deadline_path, deadline_record)
    remaining = (datetime.fromisoformat(deadline_record["deadline_utc"].replace("Z", "+00:00")) - datetime.now(timezone.utc)).total_seconds()
    if remaining <= 0:
        raise TimeoutError("Phase JR5 total network deadline reached")

    network = protocol["network_policy"]
    budget = TransferBudget(
        int(network["cumulative_response_body_limit_bytes"]),
        state_path=args.output_root / "network_budget.json",
    )
    deadline_monotonic = time.monotonic() + remaining
    downloader = PublicCOGDownloader(
        budget=budget,
        access_log_path=args.output_root / "network_access.jsonl",
        chunk_size=int(network["range_chunk_size_bytes_max"]),
        connect_timeout_seconds=float(network["connect_timeout_seconds"]),
        read_timeout_seconds=float(network["read_timeout_seconds"]),
        deadline_monotonic=deadline_monotonic,
    )
    summaries = []
    discovery_manifest_path = args.output_root / "metadata_discovery_manifest.json"
    if discovery_manifest_path.exists():
        raise FileExistsError(discovery_manifest_path)
    for group in protocol["groups"]:
        existing_dir = find_successful_metadata_dir(args.output_root, str(group["region_code"]))
        if existing_dir is not None:
            output_dir = existing_dir
            result = _read_json(output_dir / "candidate_manifest.json")
            status = "verified_existing_metadata"
        else:
            output_dir = next_metadata_attempt_dir(args.output_root, str(group["region_code"]))
            result = discover_public_group(
                tile=str(group["region_code"]),
                year=int(group["year"]),
                output_dir=output_dir,
                downloader=downloader,
            )
            status = "metadata_selected"
        summaries.append({
            "group_id": group["group_id"],
            "region_code": group["region_code"],
            "candidate_dir": str(output_dir.relative_to(args.output_root)),
            "candidate_item_count": result["candidate_item_count"],
            "selected_item_count": result["selected_item_count"],
            "selection_group": result["selection_group"],
            "candidate_manifest_sha256": _sha256_file(output_dir / "candidate_manifest.json"),
            "status": status,
            "raster_pixels_read": False,
        })
    discovery_manifest = {
        "protocol_sha256": _sha256_file(args.protocol),
        "started_at_utc": deadline_record["started_at_utc"],
        "deadline_utc": deadline_record["deadline_utc"],
        "groups": summaries,
        "received_body_bytes": budget.received_bytes,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
        "raster_pixels_read": False,
    }
    _atomic_json(discovery_manifest_path, discovery_manifest)
    print(json.dumps(discovery_manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
