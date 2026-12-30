"""只用已冻结L5探索训练组估计逐极化全局线性RTC尺度。"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_train_scale_target_construction_v1y.json")
ACQUISITION_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t"
)
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_global_scale_calibration_20261218_v1y"
)
EXPECTED_BANDS = {"vv", "vh"}
QUANTILE_LEVELS = (0.5, 0.99, 0.999, 0.9999)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _assert_no_forbidden_flags(flags: dict[str, Any], *, label: str) -> None:
    forbidden = (
        "test_set_accessed",
        "sar_test_set_accessed",
        "evaluation_l4_accessed",
        "l6_evaluation_accessed",
        "stress_accessed",
        "training_started",
        "model_evaluation_started",
    )
    if any(flags.get(key) is True for key in forbidden):
        raise ValueError(f"{label}触及禁止的数据角色")


def select_training_assets(
    protocol: dict[str, Any],
    role_manifest: dict[str, Any],
    acquisition: dict[str, Any],
    audit: dict[str, Any],
) -> list[dict[str, Any]]:
    """核对角色与资产元数据；返回训练资产，不读取任何像元。"""
    evidence = protocol["evidence_inputs"]
    groups = role_manifest.get("groups", [])
    role_groups = evidence["role_groups"]
    expected_train = set(role_groups["exploratory_train"])
    expected_development = set(role_groups["exploratory_development"])
    if expected_train & expected_development:
        raise ValueError("协议中的训练组与开发组相交")
    group_roles = {item["candidate_id"]: item["role"] for item in groups}
    if len(group_roles) != len(groups):
        raise ValueError("role manifest含重复地理组")
    if set(group_roles) != expected_train | expected_development:
        raise ValueError("role manifest地理组与冻结角色集合不一致")
    if {key for key, value in group_roles.items() if value == "exploratory_train"} != expected_train:
        raise ValueError("role manifest训练组与协议不一致")
    if {key for key, value in group_roles.items() if value == "exploratory_development"} != expected_development:
        raise ValueError("role manifest开发组与协议不一致")
    if role_manifest.get("untouched_test_or_confirmation") is not False:
        raise ValueError("不得将已访问探索组标为untouched test/confirmation")
    if role_manifest.get("status") != "FROZEN_EXPLORATORY_ROLES_ONLY_NO_TEST_ROLE":
        raise ValueError("role manifest状态不符合冻结的探索角色协议")
    if role_manifest.get("all_groups_previously_pixel_accessed_for_qualification") is not True:
        raise ValueError("role manifest缺少先前像元访问边界记录")
    _assert_no_forbidden_flags(acquisition.get("scope_flags", {}), label="acquisition manifest")
    _assert_no_forbidden_flags(audit.get("scope_flags", {}), label="independent audit")
    _assert_no_forbidden_flags(role_manifest.get("scope_flags", {}), label="role manifest")
    expected_total_asset_count = (len(expected_train) + len(expected_development)) * 4 * 2
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY" or audit.get("asset_count") != expected_total_asset_count:
        raise ValueError("v1t独立资产审计未通过")
    if acquisition.get("status") != "complete" or len(acquisition.get("assets", [])) != expected_total_asset_count:
        raise ValueError("v1t采集manifest未完整")
    if acquisition.get("protocol_sha256") != evidence["acquisition_protocol_sha256"]:
        raise ValueError("acquisition manifest未绑定冻结的v1t协议")
    if audit.get("protocol_sha256") != evidence["acquisition_protocol_sha256"]:
        raise ValueError("independent audit未绑定冻结的v1t协议")
    if audit.get("manifest_sha256") != evidence["acquisition_manifest_sha256"]:
        raise ValueError("independent audit未绑定冻结的采集manifest")
    if audit.get("test_set_accessed") is not False:
        raise ValueError("independent audit缺少test未访问证明")
    if role_manifest.get("protocol_sha256") != evidence["role_protocol_sha256"]:
        raise ValueError("role manifest未绑定冻结的角色协议")
    if role_manifest.get("acquisition_manifest_sha256") != evidence["acquisition_manifest_sha256"]:
        raise ValueError("role manifest未绑定冻结的采集manifest")
    if role_manifest.get("independent_audit_sha256") != evidence["independent_asset_audit_sha256"]:
        raise ValueError("role manifest未绑定v1t独立资产审计")

    acquisition_assets = {item["asset_id"]: item for item in acquisition["assets"]}
    audited_assets = {item["asset_id"]: item for item in audit.get("assets", [])}
    if len(acquisition_assets) != expected_total_asset_count or len(audited_assets) != expected_total_asset_count:
        raise ValueError("acquisition/audit asset_id重复或数量错误")

    role_asset_ids: set[str] = set()
    role_asset_metadata: dict[str, tuple[str, str, str, str, int]] = {}
    for group in groups:
        group_assets = group.get("assets", [])
        if len(group_assets) != 8:
            raise ValueError(f"{group['candidate_id']}角色组必须含4日期×VV/VH共8项元数据")
        dates = {item["date_utc"] for item in group_assets}
        bands = {item["band"] for item in group_assets}
        per_date_bands = {
            date: [item["band"] for item in group_assets if item["date_utc"] == date]
            for date in dates
        }
        if len(dates) != 4 or bands != EXPECTED_BANDS or any(
            sorted(values) != ["vh", "vv"] for values in per_date_bands.values()
        ):
            raise ValueError(f"{group['candidate_id']}资产元数据未覆盖4日期×VV/VH")
        for item in group_assets:
            if item["asset_id"] in role_asset_ids:
                raise ValueError(f"role manifest重复资产：{item['asset_id']}")
            role_asset_ids.add(item["asset_id"])
            role_asset_metadata[item["asset_id"]] = (
                group["candidate_id"], item["date_utc"], item["band"],
                item["sample_path"], int(item["sample_size_bytes"]),
            )
    if role_asset_ids != set(acquisition_assets) or role_asset_ids != set(audited_assets):
        raise ValueError("role/acquisition/audit资产集合不完全相同")
    for asset_id, (candidate_id, date_utc, band, sample_path, size_bytes) in role_asset_metadata.items():
        asset = acquisition_assets[asset_id]
        audited = audited_assets[asset_id]
        sample = asset.get("sample", {})
        if (
            asset.get("candidate_id") != candidate_id
            or asset.get("date_utc") != date_utc
            or asset.get("band") != band
            or sample.get("path") != sample_path
            or int(sample.get("size_bytes", -1)) != size_bytes
            or sample.get("sha256") != audited.get("sample_sha256")
        ):
            raise ValueError(f"role/acquisition/audit资产元数据或hash不符：{asset_id}")

    selected: list[dict[str, Any]] = []
    expected_id_set: set[str] = set()
    for group in groups:
        if group["role"] != "exploratory_train":
            continue
        for role_asset in group.get("assets", []):
            asset_id = role_asset["asset_id"]
            if asset_id in expected_id_set:
                raise ValueError(f"role manifest重复资产：{asset_id}")
            expected_id_set.add(asset_id)
            asset = acquisition_assets.get(asset_id)
            audited = audited_assets.get(asset_id)
            if asset is None or audited is None:
                raise ValueError(f"训练资产不在采集清单或独立审计中：{asset_id}")
            if asset.get("candidate_id") != group["candidate_id"] or asset.get("status") != "complete":
                raise ValueError(f"训练资产分组/状态不一致：{asset_id}")
            if asset.get("band") not in EXPECTED_BANDS:
                raise ValueError(f"训练资产极化未知：{asset_id}")
            sample = asset.get("sample", {})
            if (
                sample.get("path") != role_asset.get("sample_path")
                or sample.get("sha256") != role_asset.get("sample_sha256")
                or sample.get("sha256") != audited.get("sample_sha256")
                or int(sample.get("size_bytes", -1)) != int(role_asset.get("sample_size_bytes", -2))
            ):
                raise ValueError(f"训练资产hash/路径与冻结角色清单或独立审计不符：{asset_id}")
            if float(asset.get("raster", {}).get("valid_fraction", 0.0)) != 1.0:
                raise ValueError(f"训练资产不是完整有效窗口：{asset_id}")
            selected.append(asset)

    expected_asset_count = len(expected_train) * 4 * 2
    if len(selected) != expected_asset_count:
        raise ValueError(f"训练资产数量应为{expected_asset_count}，实为{len(selected)}")
    if {item["band"] for item in selected} != EXPECTED_BANDS:
        raise ValueError("训练资产未同时包含VV和VH")
    for band in EXPECTED_BANDS:
        band_assets = [item for item in selected if item["band"] == band]
        if len(band_assets) != len(expected_train) * 4:
            raise ValueError(f"{band}训练资产数与8组×4时相不一致")
    return sorted(selected, key=lambda item: (item["band"], item["candidate_id"], item["date_utc"]))


def compute_band_scale(arrays: Iterable[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """按冻结协议计算合并像元的精确分位数；任何无效值均失败。"""
    flattened: list[np.ndarray] = []
    array_count = 0
    for values, valid in arrays:
        values = np.asarray(values)
        valid = np.asarray(valid, dtype=bool)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape != valid.shape:
            raise ValueError("RTC值必须是shape匹配的二维float32数组与valid mask")
        if not valid.all():
            raise ValueError("冻结的训练资产应100%有效；不允许填补或静默丢弃无效像元")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("训练RTC有效像元必须有限且非负")
        flattened.append(values.astype(np.float64, copy=False).reshape(-1))
        array_count += 1
    if array_count != 32:
        raise ValueError(f"每个极化应恰有32个训练资产，实为{array_count}")
    pooled = np.concatenate(flattened)
    q = np.quantile(pooled, QUANTILE_LEVELS, method="linear")
    if not np.isfinite(q).all() or q[2] <= 0:
        raise ValueError("训练组分位尺度必须为有限正数")
    return {
        "training_asset_count": array_count,
        "training_valid_pixel_count": int(pooled.size),
        "quantile_method": "NumPy quantile(method='linear')",
        "pooled_training_quantiles": {
            f"p{level * 100:g}": float(value)
            for level, value in zip(QUANTILE_LEVELS, q, strict=True)
        },
        "p99_9_linear_intensity_divisor": float(q[2]),
        "maximum_training_value": float(pooled.max()),
        "minimum_training_value": float(pooled.min()),
        "values_above_scale_are_clipped": False,
    }


def _load_pixel_array(asset: dict[str, Any], acquisition_dir: Path) -> tuple[np.ndarray, np.ndarray, Path]:
    sample_path = (acquisition_dir / asset["sample"]["path"]).resolve()
    try:
        sample_path.relative_to(acquisition_dir.resolve())
    except ValueError as error:
        raise ValueError(f"样本路径越出冻结采集目录：{asset['asset_id']}") from error
    if not sample_path.is_file() or sha256(sample_path) != asset["sample"]["sha256"]:
        raise ValueError(f"训练RTC样本缺失或SHA256不符：{asset['asset_id']}")
    with np.load(sample_path, allow_pickle=False) as sample:
        value_key = "values" if "values" in sample.files else asset["band"]
        values = sample[value_key]
        valid = sample["valid_mask"].astype(bool)
    if values.shape != (256, 256) or valid.shape != values.shape:
        raise ValueError(f"训练RTC窗口shape不符：{asset['asset_id']}")
    return values, valid, sample_path


def build_calibration_manifest(
    protocol: dict[str, Any],
    scales: dict[str, dict[str, Any]],
    selected_assets: list[dict[str, Any]],
    sample_hashes: dict[str, str],
    *,
    protocol_hash: str,
    role_manifest_hash: str,
    script_hash: str,
) -> dict[str, Any]:
    return {
        "manifest_id": "phase-l-l5-global-scale-calibration-v1y",
        "status": "complete_train_role_only_global_linear_scale",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": protocol_hash,
        "role_manifest_sha256": role_manifest_hash,
        "source_code": Path(__file__).as_posix(),
        "source_code_sha256": script_hash,
        "role_groups": protocol["evidence_inputs"]["role_groups"],
        "read_boundary": {
            "pixel_value_roles_read": ["exploratory_train"],
            "train_asset_count": len(selected_assets),
            "development_asset_count_declared_only": len(
                protocol["evidence_inputs"]["role_groups"]["exploratory_development"]
            ) * 4 * 2,
            "development_pixel_arrays_read": False,
            "test_evaluation_l4_l6_stress_accessed": False,
        },
        "calibration_by_polarization": scales,
        "read_training_assets": [
            {
                "asset_id": item["asset_id"],
                "candidate_id": item["candidate_id"],
                "band": item["band"],
                "date_utc": item["date_utc"],
                "sample_sha256": sample_hashes[item["asset_id"]],
            }
            for item in selected_assets
        ],
        "scope_flags": {
            "training_started": False,
            "model_evaluation_started": False,
            "test_set_accessed": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "interpretation_limit": "每极化单一训练组尺度；不对图像或开发组逐图归一化，不裁剪RTC亮值。该尺度仅用于数值表示，目标仍是含噪多时相pseudo-target。",
    }


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    evidence = protocol["evidence_inputs"]
    if protocol.get("status") != "FROZEN_BEFORE_TRAIN_ROLE_SCALE_CALIBRATION":
        raise ValueError("v1y协议未冻结在尺度计算之前")
    inputs = {
        "acquisition_protocol": Path(evidence["acquisition_protocol"]),
        "acquisition_manifest": Path(evidence["acquisition_manifest"]),
        "independent_asset_audit": Path(evidence["independent_asset_audit"]),
        "role_protocol": Path(evidence["role_protocol"]),
        "role_manifest": Path(evidence["role_manifest"]),
    }
    expected_hashes = {
        "acquisition_protocol": evidence["acquisition_protocol_sha256"],
        "acquisition_manifest": evidence["acquisition_manifest_sha256"],
        "independent_asset_audit": evidence["independent_asset_audit_sha256"],
        "role_protocol": evidence["role_protocol_sha256"],
        "role_manifest": evidence["role_manifest_sha256"],
    }
    for name, path in inputs.items():
        if sha256(path) != expected_hashes[name]:
            raise ValueError(f"冻结输入SHA256不符：{name}")

    acquisition = json.loads(inputs["acquisition_manifest"].read_text(encoding="utf-8"))
    audit = json.loads(inputs["independent_asset_audit"].read_text(encoding="utf-8"))
    role_manifest = json.loads(inputs["role_manifest"].read_text(encoding="utf-8"))
    selected = select_training_assets(protocol, role_manifest, acquisition, audit)

    arrays_by_band: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {band: [] for band in EXPECTED_BANDS}
    sample_hashes: dict[str, str] = {}
    for asset in selected:
        values, valid, sample_path = _load_pixel_array(asset, ACQUISITION_DIR)
        arrays_by_band[asset["band"]].append((values, valid))
        sample_hashes[asset["asset_id"]] = sha256(sample_path)
    scales = {
        band: compute_band_scale(arrays_by_band[band])
        for band in sorted(EXPECTED_BANDS)
    }
    manifest = build_calibration_manifest(
        protocol,
        scales,
        selected,
        sample_hashes,
        protocol_hash=sha256(PROTOCOL_PATH),
        role_manifest_hash=sha256(inputs["role_manifest"]),
        script_hash=sha256(Path(__file__)),
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    output_path = OUTPUT_DIR / "calibration_manifest.json"
    temporary = output_path.with_name(output_path.name + ".part")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    for band in sorted(scales):
        print(
            f"{band.upper()}训练组全局尺度已计算："
            f"p99.9={scales[band]['p99_9_linear_intensity_divisor']:.9g}，"
            f"资产={scales[band]['training_asset_count']}，"
            f"像元={scales[band]['training_valid_pixel_count']}"
        )
    print(f"开发像元读取数=0；清单：{output_path.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
