"""登记L5已获取RTC样本的探索性地理组角色与资产哈希，不读取像元。"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_real_data_group_roles_v1x.json")
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_real_data_group_roles_20261218_v1x"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_role_manifest(
    protocol: dict[str, Any], acquisition: dict[str, Any], audit: dict[str, Any]
) -> dict[str, Any]:
    train_groups = list(protocol["group_roles"]["exploratory_train"])
    development_groups = list(protocol["group_roles"]["exploratory_development"])
    if len(set(train_groups)) != len(train_groups) or len(set(development_groups)) != len(development_groups):
        raise ValueError("地理组角色列表含重复项")
    if set(train_groups) & set(development_groups):
        raise ValueError("探索训练与开发地理组必须互斥")
    expected_groups = {group["candidate_id"] for group in json.loads(
        Path(protocol["evidence_inputs"]["v1t_acquisition_protocol"]).read_text(encoding="utf-8")
    )["groups"]}
    if set(train_groups) | set(development_groups) != expected_groups:
        raise ValueError("探索训练/开发角色没有恰好覆盖v1t的12个地理组")
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY" or audit.get("asset_count") != 96:
        raise ValueError("v1t独立资产审计未通过")
    if acquisition.get("status") != "complete" or len(acquisition.get("assets", [])) != 96:
        raise ValueError("v1t采集manifest未完整")
    expected_protocol_hash = protocol["evidence_inputs"]["v1t_acquisition_protocol_sha256"]
    if acquisition.get("protocol_sha256") != expected_protocol_hash or audit.get("protocol_sha256") != expected_protocol_hash:
        raise ValueError("v1t manifest/audit没有绑定冻结的读取协议")
    if audit.get("manifest_sha256") != protocol["evidence_inputs"]["v1t_acquisition_manifest_sha256"]:
        raise ValueError("v1t audit未绑定冻结的acquisition manifest")
    forbidden = ("sar_test_set_accessed", "training_started", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed")
    if any(acquisition.get("scope_flags", {}).get(flag) for flag in forbidden):
        raise ValueError("v1t acquisition触及冻结范围外数据/阶段")
    if audit.get("test_set_accessed") or audit.get("training_started"):
        raise ValueError("v1t独立audit触及test或训练")
    group_audit = {item["candidate_id"]: item for item in audit["groups"]}
    assets_by_group: dict[str, list[dict[str, Any]]] = {group: [] for group in sorted(expected_groups)}
    audited_hashes = {item["asset_id"]: item["sample_sha256"] for item in audit["assets"]}
    for asset in acquisition["assets"]:
        group_id = asset["candidate_id"]
        if group_id not in assets_by_group:
            raise ValueError(f"资产属于未登记地理组：{group_id}")
        if asset.get("status") != "complete" or asset.get("sample", {}).get("sha256") != audited_hashes.get(asset["asset_id"]):
            raise ValueError(f"{asset.get('asset_id')}样本hash与独立审计不符")
        if any(asset.get(flag) for flag in forbidden if flag in asset):
            raise ValueError(f"{asset.get('asset_id')}资产记录触及冻结范围外数据/阶段")
        if float(asset.get("raster", {}).get("valid_fraction", 0.0)) < 0.9:
            raise ValueError(f"{asset.get('asset_id')}有效覆盖低于冻结阈值")
        role = "exploratory_train" if group_id in train_groups else "exploratory_development"
        assets_by_group[group_id].append({
            "asset_id": asset["asset_id"],
            "role": role,
            "date_utc": asset["date_utc"],
            "band": asset["band"],
            "item_id": asset["item_id"],
            "sample_path": asset["sample"]["path"],
            "sample_sha256": asset["sample"]["sha256"],
            "sample_size_bytes": int(asset["sample"]["size_bytes"]),
            "crs_authority": asset["raster"]["crs_authority"],
            "window_geo_transform": asset["raster"]["window_geo_transform"],
            "window_shape_pixels": asset["raster"]["window_shape_pixels"],
            "valid_fraction": float(asset["raster"]["valid_fraction"]),
        })
    groups: list[dict[str, Any]] = []
    for group_id in sorted(expected_groups):
        entries = sorted(assets_by_group[group_id], key=lambda item: (item["date_utc"], item["band"]))
        if len(entries) != 8 or len({item["date_utc"] for item in entries}) != 4 or {item["band"] for item in entries} != {"vv", "vh"}:
            raise ValueError(f"{group_id}不具备4日期×VV/VH完整资产集")
        if not group_audit[group_id]["pixel_grid_aligned_across_vv_vh_and_dates"]:
            raise ValueError(f"{group_id}不符合冻结的网格对齐条件")
        role = "exploratory_train" if group_id in train_groups else "exploratory_development"
        groups.append({"candidate_id": group_id, "role": role, "assets": entries})
    scope_flags = {
        "training_started": False,
        "model_evaluation_started": False,
        "test_set_accessed": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    return {
        "manifest_id": "phase-l-l5-real-data-group-roles-v1x",
        "status": "FROZEN_EXPLORATORY_ROLES_ONLY_NO_TEST_ROLE",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "acquisition_manifest_sha256": protocol["evidence_inputs"]["v1t_acquisition_manifest_sha256"],
        "independent_audit_sha256": protocol["evidence_inputs"]["v1t_independent_audit_sha256"],
        "candidate_metadata_sha256": protocol["evidence_inputs"]["v1q_candidate_metadata_sha256"],
        "candidate_audit_sha256": protocol["evidence_inputs"]["v1q_candidate_audit_sha256"],
        "group_counts": {"exploratory_train": len(train_groups), "exploratory_development": len(development_groups)},
        "asset_counts": {
            "exploratory_train": sum(len(group["assets"]) for group in groups if group["role"] == "exploratory_train"),
            "exploratory_development": sum(len(group["assets"]) for group in groups if group["role"] == "exploratory_development"),
        },
        "all_groups_previously_pixel_accessed_for_qualification": True,
        "untouched_test_or_confirmation": False,
        "pixel_arrays_read_by_role_registration": False,
        "groups": groups,
        "scope_flags": scope_flags,
        "environment": {"python": sys.version, "platform": platform.platform()},
    }


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    source_protocol = Path(protocol["evidence_inputs"]["v1t_acquisition_protocol"])
    manifest_path = Path(protocol["evidence_inputs"]["v1t_acquisition_manifest"])
    audit_path = Path(protocol["evidence_inputs"]["v1t_independent_audit"])
    candidate_metadata_path = Path(
        "experiments/phase_l_robust_noisy_supervision_20261216/"
        "l5_mpc_geography_candidates_20261218_v1q/candidate_metadata.json"
    )
    candidate_audit_path = Path(
        "experiments/phase_l_robust_noisy_supervision_20261216/"
        "l5_mpc_geography_candidates_20261218_v1q/candidate_independent_audit.json"
    )
    expected_hashes = {
        source_protocol: protocol["evidence_inputs"]["v1t_acquisition_protocol_sha256"],
        manifest_path: protocol["evidence_inputs"]["v1t_acquisition_manifest_sha256"],
        audit_path: protocol["evidence_inputs"]["v1t_independent_audit_sha256"],
        candidate_metadata_path: protocol["evidence_inputs"]["v1q_candidate_metadata_sha256"],
        candidate_audit_path: protocol["evidence_inputs"]["v1q_candidate_audit_sha256"],
    }
    for path, expected in expected_hashes.items():
        if _sha256(path) != expected:
            raise ValueError(f"证据输入hash不符：{path}")
    acquisition = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    result = build_role_manifest(protocol, acquisition, audit)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    output_path = OUTPUT_DIR / "group_role_manifest.json"
    temporary = output_path.with_name(output_path.name + ".part")
    temporary.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    print(
        "L5探索性角色清单已生成：训练8组/64资产，开发4组/32资产；"
        f"12组均已用于先前资格读取，未建立test角色。文件：{output_path.as_posix()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
