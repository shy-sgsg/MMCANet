"""核验冻结 L5 v1p 柏林四时相 RTC 窗口的值域与栅格网格。"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from osgeo import osr
osr.UseExceptions()

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_mpc_berlin_multitemporal_pilot_v1p.json")
OUTPUT_PATH = Path("experiments/phase_l_robust_noisy_supervision_20261216/l5_mpc_berlin_four_times_20261218_v1p")
AUDIT_PATH = OUTPUT_PATH / "grid_value_audit_v2_window_grid.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def epsg_from_wkt(wkt: str) -> int | None:
    spatial_ref = osr.SpatialReference()
    if spatial_ref.ImportFromWkt(wkt) != 0:
        return None
    spatial_ref.AutoIdentifyEPSG()
    code = spatial_ref.GetAuthorityCode("PROJCS") or spatial_ref.GetAuthorityCode(None)
    return int(code) if code and str(code).isdigit() else None


def main() -> int:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    index_path = OUTPUT_PATH / "pilot_group_manifest.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    expected = {(a["item_id"], a["band"]) for a in protocol["assets"]}
    if index.get("protocol_sha256") != sha256(PROTOCOL_PATH) or index.get("status") != "complete":
        raise ValueError("v1p protocol hash or pilot status does not match")

    manifest_paths = [Path(index["first_asset_reference"]["manifest"])] + [Path(a["manifest"]) for a in index["assets"]]
    rows: list[dict[str, Any]] = []
    for manifest_path in manifest_paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        item_id, band_name = manifest["item_id"], manifest["band"]
        if manifest.get("status") != "complete" or (item_id, band_name) not in expected:
            raise ValueError(f"资产清单未通过状态/allowlist 检查: {manifest_path}")
        if any(manifest.get(key) is not False for key in (
            "test_set_accessed", "test_set_used", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed"
        )):
            raise ValueError(f"资产清单范围标记异常: {manifest_path}")
        sample_path = manifest_path.parent / manifest["sample"]["path"]
        if not sample_path.is_file() or sha256(sample_path) != manifest["sample"]["sha256"]:
            raise ValueError(f"样本文件缺失或 SHA256 不匹配: {sample_path}")
        with np.load(sample_path, allow_pickle=False) as sample:
            key = "values" if "values" in sample else band_name
            values = sample[key]
            valid = sample["valid_mask"].astype(bool)
        raster = manifest["raster"]
        if values.shape != (256, 256) or values.dtype != np.float32 or valid.shape != values.shape:
            raise ValueError(f"窗口 shape/dtype/mask 不符合冻结协议: {sample_path}")
        if not valid.any() or not np.isfinite(values[valid]).all() or np.any(values[valid] < 0):
            raise ValueError(f"有效像元含非有限值或负值: {sample_path}")
        nodata = raster["nodata"]
        if nodata is not None and np.any(values[~valid] != np.float32(nodata)):
            raise ValueError(f"无效像元未保持原 NoData: {sample_path}")
        transform = [float(v) for v in raster["geo_transform"]]
        pixel_window = [int(v) for v in raster["pixel_window_xy"]]
        xoff, yoff = pixel_window
        window_transform = [
            transform[0] + xoff * transform[1] + yoff * transform[2],
            transform[1],
            transform[2],
            transform[3] + xoff * transform[4] + yoff * transform[5],
            transform[4],
            transform[5],
        ]
        rows.append({
            "item_id": item_id,
            "acquisition_datetime": manifest["cohort_attributes"]["datetime"],
            "band": band_name,
            "manifest": manifest_path.as_posix(),
            "manifest_sha256": sha256(manifest_path),
            "sample": sample_path.as_posix(),
            "sample_sha256": sha256(sample_path),
            "dtype": str(values.dtype),
            "shape": list(values.shape),
            "nodata": nodata,
            "valid_fraction": float(valid.mean()),
            "valid_min": float(values[valid].min()),
            "valid_median": float(np.median(values[valid])),
            "valid_max": float(values[valid].max()),
            "valid_quantiles_01_50_99": np.quantile(values[valid], [0.01, 0.5, 0.99]).tolist(),
            "epsg": epsg_from_wkt(raster["crs_wkt"]),
            "source_dataset_geo_transform": transform,
            "pixel_window_xy": pixel_window,
            "window_geo_transform": window_transform,
            "pixel_spacing_m": raster["pixel_spacing_m"],
            "valid_value_checks": "finite_and_nonnegative_pass",
        })

    if len(rows) != len(expected) or {(r["item_id"], r["band"]) for r in rows} != expected:
        raise ValueError("资产清单集合与冻结的 4×2 资产集合不一致")
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["item_id"], []).append(row)
    scene_checks = []
    for item_id, scene_rows in sorted(groups.items()):
        vv = next(r for r in scene_rows if r["band"] == "vv")
        vh = next(r for r in scene_rows if r["band"] == "vh")
        same_crs = vv["epsg"] == vh["epsg"]
        max_transform_abs_diff = max(abs(a - b) for a, b in zip(vv["window_geo_transform"], vh["window_geo_transform"]))
        scene_checks.append({
            "item_id": item_id,
            "vv_vh_same_epsg": same_crs,
            "vv_vh_max_abs_geo_transform_difference": max_transform_abs_diff,
            "vv_vh_same_pixel_grid": same_crs and max_transform_abs_diff <= 1e-6,
        })
    reference = rows[0]
    all_same_crs = all(row["epsg"] == reference["epsg"] for row in rows)
    max_inter_scene_window_transform_abs_diff = max(
        abs(a - b)
        for row in rows
        for a, b in zip(row["window_geo_transform"], reference["window_geo_transform"])
    )
    max_inter_scene_dataset_origin_abs_diff = max(
        abs(a - b)
        for row in rows
        for a, b in zip(row["source_dataset_geo_transform"], reference["source_dataset_geo_transform"])
    )
    network_bytes = [
        int(index["first_asset_reference"]["network_monitor"]["tcp_bytes_received_high_water_sum"])
    ] + [int(a["network_monitor"]["tcp_bytes_received_high_water_sum"]) for a in index["assets"]]
    budget_checks = all(0 < value < int(protocol["network_budget"]["max_tcp_bytes_per_asset_worker"]) for value in network_bytes)
    additional_budget_check = sum(network_bytes[1:]) <= int(protocol["network_budget"]["max_additional_tcp_bytes_for_seven_assets"])
    report = {
        "audit_id": "phase-l-l5-mpc-berlin-grid-value-audit-v1p",
        "status": "complete" if budget_checks and additional_budget_check and len(rows) == 8 else "failed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": sha256(PROTOCOL_PATH),
        "pilot_group_manifest": index_path.as_posix(),
        "pilot_group_manifest_sha256": sha256(index_path),
        "source_code": Path(__file__).as_posix(),
        "source_code_sha256": sha256(Path(__file__)),
        "asset_count": len(rows),
        "scene_count": len(groups),
        "assets": rows,
        "network_budget": {
            "per_asset_limit_bytes": protocol["network_budget"]["max_tcp_bytes_per_asset_worker"],
            "per_asset_received_bytes": network_bytes,
            "aggregate_received_bytes": sum(network_bytes),
            "seven_new_asset_aggregate_limit_bytes": protocol["network_budget"]["max_additional_tcp_bytes_for_seven_assets"],
            "all_assets_below_per_asset_limit": budget_checks,
            "seven_new_assets_within_aggregate_limit": additional_budget_check,
        },
        "grid_alignment": {
            "epsg_values": sorted({row["epsg"] for row in rows}, key=lambda value: -1 if value is None else value),
            "all_assets_same_epsg": all_same_crs,
            "max_abs_window_geo_transform_difference_from_first_asset": max_inter_scene_window_transform_abs_diff,
            "max_abs_source_dataset_geo_transform_difference_from_first_asset": max_inter_scene_dataset_origin_abs_diff,
            "per_scene_vv_vh_checks": scene_checks,
            "supersedes_diagnostic": "grid_value_audit.json 将完整源栅格左上角误作所读窗口网格；该文件保留为早期诊断。此版本依据 pixel_window_xy 计算窗口仿射变换。",
            "interpretation_zh": "此项核验的是固定坐标所读窗口 CRS 与仿射网格；网格一致不证明完整影像配准精度、地物稳定性或参考噪声独立。",
        },
        "scope_flags": protocol["scope_flags"],
    }
    AUDIT_PATH.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "asset_count": report["asset_count"],
        "scene_count": report["scene_count"],
        "epsg_values": report["grid_alignment"]["epsg_values"],
        "max_abs_window_geo_transform_difference_from_first_asset": max_inter_scene_window_transform_abs_diff,
        "per_scene_vv_vh_checks": scene_checks,
        "aggregate_tcp_bytes": sum(network_bytes),
        "audit_path": AUDIT_PATH.as_posix(),
    }, ensure_ascii=False, sort_keys=True))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
