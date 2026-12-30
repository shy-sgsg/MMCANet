"""离线独立复算 WorldCover v1s 的样本、网络边界与多类型门槛。"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_worldcover_site_classification_v1s.json")
V1R_MANIFEST_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1r/worldcover_site_manifest.json"
)
OUTPUT_ROOT = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_worldcover_landcover_validation_20261218_v1s"
)
MANIFEST_PATH = OUTPUT_ROOT / "worldcover_site_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "worldcover_classification_summary.json"
AUDIT_PATH = OUTPUT_ROOT / "worldcover_independent_audit.json"
VALID_CLASSES = {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}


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


def _class_counts(values: np.ndarray, valid: np.ndarray, protocol: dict[str, Any]) -> tuple[dict[str, int], dict[str, float], dict[str, int], dict[str, float], list[str]]:
    count = int(valid.sum())
    classes = {str(value): int(np.count_nonzero(values[valid] == value)) for value in sorted(VALID_CLASSES)}
    fractions = {key: value / count for key, value in classes.items()} if count else {}
    broad = {
        name: int(sum(classes[str(value)] for value in members))
        for name, members in protocol["window_and_summary_rules"]["broad_class_mapping"].items()
    }
    broad_fraction = {name: value / count for name, value in broad.items()} if count else {}
    threshold = float(protocol["window_and_summary_rules"]["per_site_broad_class_threshold_fraction"])
    qualifying = [name for name in ("urban", "agriculture", "forest", "water") if broad_fraction.get(name, 0.0) >= threshold]
    return classes, fractions, broad, broad_fraction, qualifying


def main() -> int:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    v1r = json.loads(V1R_MANIFEST_PATH.read_text(encoding="utf-8"))
    protocol_hash = _sha256(PROTOCOL_PATH)
    if protocol.get("protocol_id") != "phase-l-l5-worldcover-site-classification-v1s" or protocol.get("status") != "FROZEN_BEFORE_V1S_NEW_PIXEL_READS":
        raise ValueError("v1s 冻结协议标识或状态不正确")
    if manifest.get("status") != "complete" or summary.get("status") != "complete":
        raise ValueError("v1s 站点清单或汇总未完整完成")
    if manifest.get("protocol_sha256") != protocol_hash or summary.get("protocol_sha256") != protocol_hash:
        raise ValueError("v1s 结果清单未引用当前冻结协议 hash")
    if manifest.get("v1r_failure_manifest_sha256") != protocol["failure_evidence"]["manifest_sha256"] or _sha256(V1R_MANIFEST_PATH) != protocol["failure_evidence"]["manifest_sha256"]:
        raise ValueError("v1r 失败证据 hash 不匹配")
    if v1r.get("status") != "failed" or v1r.get("failure", {}).get("candidate_id") != "AGR-01":
        raise ValueError("v1r 失败边界事实已改变")
    if any(manifest.get("scope_flags", {}).get(key) for key in (
        "sar_cog_opened", "sar_pixels_read", "training_started", "test_set_accessed",
        "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed",
    )):
        raise ValueError("v1s manifest 记录了冻结范围之外的访问")
    if manifest.get("scope_flags", {}).get("new_worldcover_pixels_read") is not True:
        raise ValueError("v1s 新像元读取标志未置位")
    if manifest.get("network", {}).get("retry_count") != 0:
        raise ValueError("v1s 记录了网络重试")
    if manifest.get("network", {}).get("total_new_site_limit_bytes") != protocol["read_limits"]["all_new_site_reads_tcp_bytes_received_max"]:
        raise ValueError("v1s 网络总上限与冻结协议不匹配")

    expected_sites = protocol["sites"]
    actual_sites = manifest.get("sites", [])
    expected_ids = [site["candidate_id"] for site in expected_sites]
    if [site.get("candidate_id") for site in actual_sites] != expected_ids or len(expected_ids) != 12:
        raise ValueError("v1s 实际站点集合/顺序与冻结清单不一致")
    if summary.get("site_count") != 12 or len(summary.get("sites", [])) != 12:
        raise ValueError("v1s 汇总样本数不等于 12")

    total_new_bytes = 0
    qualifying_union: set[str] = set()
    audited_sites = []
    for frozen, actual, summary_site in zip(expected_sites, actual_sites, summary["sites"], strict=True):
        site_id = frozen["candidate_id"]
        if actual.get("status") != "complete" or summary_site.get("candidate_id") != site_id:
            raise ValueError(f"{site_id} 状态不完整")
        expected_shape = tuple(frozen["shape_pixels"])
        expected_sample_path = OUTPUT_ROOT / f"{site_id}.npz"
        sample = actual.get("sample", {})
        if sample.get("path") != expected_sample_path.name or not expected_sample_path.is_file():
            raise ValueError(f"{site_id} 样本路径缺失或不符合冻结命名")
        sample_hash = _sha256(expected_sample_path)
        if sample.get("sha256") != sample_hash or sample.get("size_bytes") != expected_sample_path.stat().st_size:
            raise ValueError(f"{site_id} 样本 hash/大小不匹配")
        with np.load(expected_sample_path, allow_pickle=False) as archive:
            values = archive["class_values"]
            valid_mask = archive["valid_mask"].astype(bool)
            unknown_mask = archive["unknown_mask"].astype(bool)
        if values.shape != expected_shape or values.dtype != np.uint8 or valid_mask.shape != expected_shape or unknown_mask.shape != expected_shape:
            raise ValueError(f"{site_id} NPZ shape/dtype 不匹配")
        nodata_mask = values == 0
        expected_valid = np.isin(values, np.fromiter(VALID_CLASSES, dtype=np.uint8)) & ~nodata_mask
        expected_unknown = ~(np.isin(values, np.fromiter(VALID_CLASSES, dtype=np.uint8)) | nodata_mask)
        if not np.array_equal(valid_mask, expected_valid) or not np.array_equal(unknown_mask, expected_unknown):
            raise ValueError(f"{site_id} NPZ valid/unknown mask 与类别值不一致")
        valid_fraction = float(valid_mask.mean())
        if valid_fraction < float(protocol["window_and_summary_rules"]["minimum_valid_fraction_per_window"]):
            raise ValueError(f"{site_id} 有效像元比例低于冻结门槛")
        classes, fractions, broad, broad_fractions, qualifying = _class_counts(values, valid_mask, protocol)
        stored_summary = actual.get("window", {}).get("class_summary", {})
        if (
            stored_summary.get("valid_class_counts") != classes
            or stored_summary.get("valid_class_fractions") != fractions
            or stored_summary.get("broad_class_counts") != broad
            or stored_summary.get("broad_class_fractions") != broad_fractions
            or stored_summary.get("qualifying_broad_classes_ge_threshold") != qualifying
        ):
            raise ValueError(f"{site_id} 保存的分类统计与 NPZ 像元独立复算不一致")
        if not math.isclose(float(actual["window"]["valid_fraction"]), valid_fraction, rel_tol=0, abs_tol=1e-15):
            raise ValueError(f"{site_id} 保存的有效比例与 NPZ 独立复算不一致")
        if summary_site.get("broad_class_fractions") != broad_fractions or summary_site.get("qualifying_broad_classes_ge_threshold") != qualifying:
            raise ValueError(f"{site_id} 总结表与像元统计不一致")
        qualifying_union.update(qualifying)

        carried = bool(frozen.get("reuse_v1r_sample"))
        if carried:
            if site_id != "URB-01" or actual.get("worldcover_pixels_read_reused") is not True or actual.get("new_worldcover_pixels_read") is not False:
                raise ValueError("URB-01 未按 v1r 证据继承")
            prior_site = next(item for item in v1r["sites"] if item["candidate_id"] == site_id)
            if sample_hash != prior_site["sample"]["sha256"] or actual.get("carried_forward_from", {}).get("pixel_read_repeated") is not False:
                raise ValueError("URB-01 继承不是原样本的 byte-identical 拷贝")
        else:
            network = actual.get("network_monitor", {})
            if (
                actual.get("new_worldcover_pixels_read") is not True
                or network.get("monitor_error") is not False
                or network.get("stop_reason") is not None
                or network.get("worker_exit_code") != 0
                or int(network.get("tcp_bytes_received_high_water_sum", 0)) <= 0
                or int(network.get("tcp_bytes_received_high_water_sum", 0)) >= int(protocol["read_limits"]["per_site_tcp_bytes_received_max"])
                or int(network.get("poll_samples_with_worker_sockets", 0)) <= 0
            ):
                raise ValueError(f"{site_id} 网络范围监控未通过")
            total_new_bytes += int(network["tcp_bytes_received_high_water_sum"])
            expected_segments = frozen["segments"]
            actual_segments = actual.get("segments", [])
            if len(actual_segments) != len(expected_segments):
                raise ValueError(f"{site_id} 读取瓦片片段数不匹配")
            for planned_segment, read_segment in zip(expected_segments, actual_segments, strict=True):
                if read_segment.get("tile_id") != planned_segment["tile_id"]:
                    raise ValueError(f"{site_id} tile 顺序与冻结协议不匹配")
                if read_segment.get("pixel_window_xywh") != planned_segment["tile_pixel_window_xywh"]:
                    raise ValueError(f"{site_id} 源瓦片像元窗口与冻结协议不匹配")
                if read_segment.get("site_window_xywh") != planned_segment["site_pixel_window_xywh"]:
                    raise ValueError(f"{site_id} 目标窗口像元分段与冻结协议不匹配")
                if read_segment.get("range", {}).get("range_http_status") != 206 or read_segment.get("range", {}).get("range_body_bytes_read") != 65536:
                    raise ValueError(f"{site_id} 瓦片 HTTP Range 预检未通过")
                if read_segment.get("raster_size_pixels") != [36000, 36000] or read_segment.get("crs") != "EPSG:4326" or read_segment.get("dtype") != "uint8":
                    raise ValueError(f"{site_id} 瓦片栅格元数据不符合冻结合同")
        audited_sites.append({
            "candidate_id": site_id,
            "status": "PASS",
            "sample_sha256": sample_hash,
            "valid_fraction": valid_fraction,
            "new_worldcover_pixels_read": not carried,
            "qualifying_classes_ge_threshold": qualifying,
            "tile_count": len(frozen["segments"]),
        })

    if total_new_bytes != manifest["network"]["total_new_site_tcp_bytes_received_high_water_sum"]:
        raise ValueError("v1s 累计 TCP 字节与逐站监控复算不一致")
    if total_new_bytes >= int(protocol["read_limits"]["all_new_site_reads_tcp_bytes_received_max"]):
        raise ValueError("v1s 累计 TCP 字节触及冻结上限")
    required = ["urban", "agriculture", "forest", "water"]
    recomputed_gate = "PASS" if len(qualifying_union.intersection(required)) >= 3 else "FAIL"
    if summary.get("worldcover_2021_broad_class_diversity_gate") != recomputed_gate:
        raise ValueError("v1s 多类型门槛与逐站样本复算不一致")
    if recomputed_gate != "PASS" or summary.get("qualifying_classes_among_urban_agriculture_forest_water") != [name for name in required if name in qualifying_union]:
        raise ValueError("v1s WorldCover 多类型门槛失败或分类清单不匹配")

    result = {
        "audit_id": "phase-l-l5-worldcover-independent-audit-v1s",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": protocol_hash,
        "site_manifest_sha256": _sha256(MANIFEST_PATH),
        "classification_summary_sha256": _sha256(SUMMARY_PATH),
        "status": "PASS_WORLDcover_SAMPLES_AND_DIVERSITY_GATE".upper(),
        "sample_count": len(audited_sites),
        "new_pixel_read_count": 11,
        "carried_forward_count": 1,
        "total_new_site_tcp_bytes_received_high_water_sum": total_new_bytes,
        "qualifying_broad_classes": [name for name in required if name in qualifying_union],
        "diversity_gate": recomputed_gate,
        "sites": audited_sites,
        "test_set_accessed": False,
        "sar_pixels_read": False,
        "recovery_metrics_computed": False,
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json(AUDIT_PATH, result)
    print(json.dumps({"status": result["status"], "sample_count": result["sample_count"], "new_site_bytes": total_new_bytes, "diversity_gate": recomputed_gate, "audit_path": AUDIT_PATH.as_posix()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
