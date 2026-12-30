"""离线独立复算 v1t Sentinel-1 RTC 资产清单、样本和网格对齐。"""
from __future__ import annotations

import hashlib
import json
import math
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_sentinel1_12group_window_read_v1t.json")
OUTPUT_ROOT = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t"
)
MANIFEST_PATH = OUTPUT_ROOT / "sentinel1_window_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "sentinel1_qualification_summary.json"
AUDIT_PATH = OUTPUT_ROOT / "sentinel1_independent_audit.json"
WINDOW_SIZE = 256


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


def _all_assets(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    assets = []
    for group in protocol["groups"]:
        for item in group["metadata_group"]["items"]:
            for band in ("vv", "vh"):
                assets.append({"candidate_id": group["candidate_id"], "item_id": item["item_id"], "date_utc": item["date_utc"], "band": band})
    return assets


def _asset_id(asset: dict[str, Any]) -> str:
    return f"{asset['candidate_id']}__{asset['date_utc'].replace('-', '')}__{asset['band'].upper()}"


def _aligned(assets: list[dict[str, Any]], tolerance_m: float) -> tuple[bool, str | None]:
    if not assets:
        return False, "no_assets"
    reference = assets[0]["raster"]
    for asset in assets[1:]:
        current = asset["raster"]
        ref_spacing = reference.get("pixel_spacing_meters") or []
        cur_spacing = current.get("pixel_spacing_meters") or []
        ref_gt = reference.get("window_geo_transform") or []
        cur_gt = current.get("window_geo_transform") or []
        if (
            current.get("crs_authority") != reference.get("crs_authority")
            or current.get("window_shape_pixels") != reference.get("window_shape_pixels")
            or len(cur_spacing) != len(ref_spacing)
            or len(cur_gt) != len(ref_gt)
            or any(abs(a - b) > tolerance_m for a, b in zip(cur_spacing, ref_spacing, strict=True))
            or any(abs(a - b) > tolerance_m for a, b in zip(cur_gt, ref_gt, strict=True))
        ):
            return False, "CRS/shape/pixel_spacing/window_affine_diff_exceeds_0.01m"
    return True, None


def main() -> int:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_V1T_COG_PIXEL_READS":
        raise ValueError("v1t 协议状态不是像元读取前冻结")
    protocol_hash = _sha256(PROTOCOL_PATH)
    if manifest.get("status") != "complete" or summary.get("status") != "complete":
        raise ValueError("v1t 资产清单或汇总未完整")
    if manifest.get("protocol_sha256") != protocol_hash or summary.get("protocol_sha256") != protocol_hash:
        raise ValueError("v1t 结果没有引用当前协议 hash")
    forbidden_flags = ("sar_test_set_accessed", "training_started", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed")
    if any(manifest.get("scope_flags", {}).get(flag) for flag in forbidden_flags):
        raise ValueError("v1t 结果触及冻结范围之外的数据或阶段")
    if manifest.get("scope_flags", {}).get("sentinel1_cog_pixels_read") is not True:
        raise ValueError("v1t COG 像元读取标志未置位")
    if manifest.get("network", {}).get("retry_count") != 0:
        raise ValueError("v1t 网络重试计数不是零")
    expected = _all_assets(protocol)
    actual = manifest.get("assets", [])
    if len(expected) != 96 or len(actual) != 96:
        raise ValueError("v1t 资产数不等于冻结的 96")
    if [_asset_id(item) for item in actual] != [_asset_id(item) for item in expected]:
        raise ValueError("v1t 实际读取顺序/资产集合与冻结 allowlist 不一致")

    total_bytes = 0
    by_group: dict[str, list[dict[str, Any]]] = {group["candidate_id"]: [] for group in protocol["groups"]}
    asset_reports = []
    minimum_valid_fraction = float(protocol["window_rules"]["minimum_valid_fraction"])
    per_asset_limit = int(protocol["read_limits"]["per_asset_tcp_bytes_received_max"])
    for spec, record in zip(expected, actual, strict=True):
        asset_id = _asset_id(spec)
        sample_path = OUTPUT_ROOT / f"{asset_id}.npz"
        per_asset_manifest_path = OUTPUT_ROOT / f"{asset_id}.manifest.json"
        if record.get("asset_id") != asset_id or record.get("status") != "complete":
            raise ValueError(f"{asset_id} 资产状态未完整")
        if not sample_path.is_file() or not per_asset_manifest_path.is_file():
            raise ValueError(f"{asset_id} 样本或逐资产清单缺失")
        with per_asset_manifest_path.open(encoding="utf-8") as stream:
            per_asset = json.load(stream)
        if per_asset.get("status") != "complete" or per_asset.get("protocol_sha256") != protocol_hash:
            raise ValueError(f"{asset_id} 逐资产清单状态/hash 不匹配")
        sample_record = record.get("sample", {})
        sample_sha = _sha256(sample_path)
        if sample_record.get("path") != sample_path.name or sample_record.get("sha256") != sample_sha or sample_record.get("size_bytes") != sample_path.stat().st_size:
            raise ValueError(f"{asset_id} NPZ hash/大小与根清单不一致")
        if per_asset.get("sample", {}).get("sha256") != sample_sha:
            raise ValueError(f"{asset_id} 逐资产清单 NPZ hash 不一致")
        with np.load(sample_path, allow_pickle=False) as archive:
            values = archive["values"]
            valid_mask = archive["valid_mask"].astype(bool)
        if values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32 or valid_mask.shape != values.shape:
            raise ValueError(f"{asset_id} NPZ shape/dtype 不匹配")
        nodata = float(record["raster"]["nodata"])
        recomputed_valid = (values != np.float32(nodata)) & np.isfinite(values) & (values >= 0)
        if not np.array_equal(valid_mask, recomputed_valid):
            raise ValueError(f"{asset_id} valid_mask 与原始 float32 值不一致")
        valid_fraction = float(valid_mask.mean())
        if valid_fraction < minimum_valid_fraction or not math.isclose(valid_fraction, float(record["raster"]["valid_fraction"]), rel_tol=0, abs_tol=1e-15):
            raise ValueError(f"{asset_id} 有效比例与冻结阈值/清单不符")
        values_valid = values[valid_mask]
        if not values_valid.size or not np.isfinite(values_valid).all() or (values_valid < 0).any():
            raise ValueError(f"{asset_id} 有效 RTC 值包含 NaN/Inf/负值")
        network = record.get("network_monitor", {})
        received = int(network.get("tcp_bytes_received_high_water_sum", 0))
        if (
            network.get("monitor_error") is not False
            or network.get("stop_reason") is not None
            or network.get("worker_exit_code") != 0
            or int(network.get("poll_samples_with_worker_sockets", 0)) <= 0
            or received <= 0
            or received >= per_asset_limit
        ):
            raise ValueError(f"{asset_id} TCP 读取边界监控未通过")
        total_bytes += received
        range_record = {key: record.get(key) for key in ("range_http_status", "range_content_range", "range_body_bytes_read")}
        if range_record["range_http_status"] != 206 or range_record["range_body_bytes_read"] != 65536 or not str(range_record["range_content_range"]).startswith("bytes 0-65535/"):
            raise ValueError(f"{asset_id} 64 KiB Range 预检不匹配")
        unsigned = record.get("asset", {}).get("href_without_query", "")
        parsed = urllib.parse.urlsplit(unsigned)
        if parsed.scheme != "https" or parsed.hostname != "sentinel1euwestrtc.blob.core.windows.net" or parsed.query:
            raise ValueError(f"{asset_id} 持久化的源 URL 不安全或含 query/token")
        if record.get("credential_saved") is not False or record.get("signed_url_saved") is not False or "token" in record:
            raise ValueError(f"{asset_id} 凭证/签名 URL 被保存")
        by_group[spec["candidate_id"]].append(record)
        asset_reports.append({
            "asset_id": asset_id,
            "status": "PASS",
            "sample_sha256": sample_sha,
            "valid_fraction": valid_fraction,
            "tcp_bytes_received": received,
            "dtype": str(values.dtype),
            "window_geo_transform": record["raster"]["window_geo_transform"],
        })

    if total_bytes != int(manifest["network"]["total_tcp_bytes_received_high_water_sum"]):
        raise ValueError("v1t 根清单总字节与逐资产监控复算不一致")
    if total_bytes >= int(protocol["read_limits"]["all_96_asset_tcp_bytes_received_max"]):
        raise ValueError("v1t 全部 COG 读取触及冻结总流量上限")
    if int(summary["asset_count"]) != 96 or int(summary["group_count"]) != 12:
        raise ValueError("v1t 汇总计数不匹配")
    tolerance = float(protocol["window_rules"]["alignment_rule"].split("within ")[-1].split(" m")[0])
    group_reports = []
    aligned_count = 0
    for group in protocol["groups"]:
        group_assets = by_group[group["candidate_id"]]
        dates = {item["date_utc"] for item in group_assets}
        pols = {item["band"] for item in group_assets}
        if len(group_assets) != 8 or len(dates) != 4 or pols != {"vv", "vh"}:
            raise ValueError(f"{group['candidate_id']} 未具备 4 日期×VV/VH 完整样本")
        aligned, reason = _aligned(group_assets, tolerance)
        if aligned:
            aligned_count += 1
        summary_group = next(item for item in summary["groups"] if item["candidate_id"] == group["candidate_id"])
        if summary_group.get("temporal_pixel_grid_aligned_vv_vh") != aligned:
            raise ValueError(f"{group['candidate_id']} 汇总中的网格对齐与独立复算不一致")
        group_reports.append({
            "candidate_id": group["candidate_id"],
            "asset_count": len(group_assets),
            "unique_dates": sorted(dates),
            "pixel_grid_aligned_across_vv_vh_and_dates": aligned,
            "alignment_failure": reason,
            "worldcover_2021_qualifying_classes": group["worldcover_2021_qualifying_classes"],
        })
    if aligned_count != int(summary.get("temporally_pixel_aligned_group_count", -1)):
        raise ValueError("v1t 网格对齐组数汇总与独立复算不一致")
    result = {
        "audit_id": "phase-l-l5-mpc-sentinel1-independent-audit-v1t",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_sha256": protocol_hash,
        "manifest_sha256": _sha256(MANIFEST_PATH),
        "summary_sha256": _sha256(SUMMARY_PATH),
        "status": "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY",
        "group_count": 12,
        "asset_count": 96,
        "network_total_tcp_bytes_received": total_bytes,
        "temporally_pixel_aligned_group_count": aligned_count,
        "grid_alignment_gate": "DESCRIPTIVE_ONLY_NO_PREDECLARED_MINIMUM_GROUP_COUNT",
        "worldcover_2021_role": "ancillary labels only; not 2026 ground truth",
        "no_clean_reference_or_recovery_metrics": True,
        "test_set_accessed": False,
        "groups": group_reports,
        "assets": asset_reports,
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(AUDIT_PATH, result)
    print(json.dumps({"status": result["status"], "groups": 12, "assets": 96, "aligned_groups": aligned_count, "tcp_bytes": total_bytes, "audit_path": AUDIT_PATH.as_posix()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
