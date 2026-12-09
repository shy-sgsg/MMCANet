"""S23E015 单组、固定 ROI 的描述性参考纹理/日期差异诊断。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DEFAULT_PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr2_s23e015_real_diagnostic_v1r1_20261207.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length < 1 or not 1 <= count <= length:
        raise ValueError("period count must be between one and the role length")
    return np.rint(np.linspace(0, length - 1, count)).astype(int).tolist()


def _text_values(array: np.ndarray) -> list[str]:
    values = np.asarray(array)
    if values.ndim != 1:
        raise ValueError("member identity/role arrays must be one-dimensional")
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in values.tolist()]


def _spatial_stats(image: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(image, dtype=np.float64)[valid]
    if not values.size or not np.isfinite(values).all():
        raise ValueError("ROI has no finite common valid support")
    mean = float(values.mean())
    if not np.isfinite(mean) or mean <= 0:
        raise ValueError("ROI mean intensity must be positive and finite")
    variance = float(values.var(ddof=0))
    cv2 = variance / (mean * mean)
    enl = 1.0 / cv2 if cv2 > 0 else None
    return mean, variance, cv2, enl


def analyze_group(
    q_vv: np.ndarray,
    q_masks: np.ndarray,
    ab_vv: np.ndarray,
    ab_masks: np.ndarray,
    roles: Sequence[str],
    stable_mask: np.ndarray,
    *,
    q_dates: Sequence[str],
    ab_dates: Sequence[str],
    roi_specs: Sequence[Mapping[str, Any]],
    period_counts: Sequence[int] = (1, 2, 4, 8),
) -> dict[str, Any]:
    q_vv, q_masks = np.asarray(q_vv), np.asarray(q_masks)
    ab_vv, ab_masks = np.asarray(ab_vv), np.asarray(ab_masks)
    roles = [str(role) for role in roles]
    stable_mask = np.asarray(stable_mask, dtype=bool)
    if q_vv.ndim != 3 or q_masks.shape != q_vv.shape:
        raise ValueError("Q VV/MASK must be matching [T,H,W] arrays")
    if ab_vv.ndim != 3 or ab_masks.shape != ab_vv.shape:
        raise ValueError("A/B VV/MASK must be matching [T,H,W] arrays")
    if tuple(q_vv.shape[1:]) != tuple(ab_vv.shape[1:]) or stable_mask.shape != tuple(q_vv.shape[1:]):
        raise ValueError("Q, A/B, and stable mask must share one frozen spatial grid")
    if len(q_dates) != q_vv.shape[0] or len(ab_dates) != ab_vv.shape[0]:
        raise ValueError("date lists do not match frozen stack lengths")
    if len(roles) != ab_vv.shape[0]:
        raise ValueError("A/B roles do not match frozen archive length")
    a_indices = [index for index, role in enumerate(roles) if role == "A"]
    b_indices = [index for index, role in enumerate(roles) if role == "B"]
    if len(a_indices) != 8 or len(b_indices) != 8 or any(role not in {"A", "B", "I"} for role in roles):
        raise ValueError("frozen archive must contain exactly eight A and eight B members")
    if len(q_dates) != 6 or len(set(q_dates)) != len(q_dates) or len(set(ab_dates)) != len(ab_dates):
        raise ValueError("frozen date identities must be unique and include six Q dates")
    if set(q_dates) & set(ab_dates):
        raise ValueError("Q and A/B acquisition dates must be disjoint")
    ab_reference_indices = a_indices + b_indices
    if not np.isin(q_masks, (0, 1, 2)).all() or not np.isin(ab_masks[ab_reference_indices], (0, 1, 2)).all():
        raise ValueError("mask contains an unexpected class code")
    common = stable_mask.copy()
    for stack, masks in (
        (q_vv, q_masks),
        (ab_vv[ab_reference_indices], ab_masks[ab_reference_indices]),
    ):
        common &= np.all((masks == 1) & np.isfinite(stack), axis=0)
    if not common.any():
        raise ValueError("empty common valid support")

    role_a = ab_vv[a_indices].astype(np.float64)
    role_b = ab_vv[b_indices].astype(np.float64)
    pooled_ab = (role_a.mean(axis=0) + role_b.mean(axis=0)) / 2.0
    member_rows: list[dict[str, Any]] = []
    reference_period_rows: list[dict[str, Any]] = []

    for roi in roi_specs:
        name = str(roi["name"])
        row0, col0, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
        if min(row0, col0) < 0 or size < 1 or row0 + size > common.shape[0] or col0 + size > common.shape[1]:
            raise ValueError(f"ROI is outside the frozen image: {name}")
        roi_support = common[row0 : row0 + size, col0 : col0 + size]
        if not roi_support.any():
            raise ValueError(f"ROI has no common valid support: {name}")
        pooled_values = pooled_ab[row0 : row0 + size, col0 : col0 + size]
        pooled_mean = float(pooled_values[roi_support].mean())
        if not np.isfinite(pooled_mean) or pooled_mean <= 0:
            raise ValueError(f"pooled A/B mean is invalid in ROI {name}")

        for index, image in enumerate(q_vv):
            values = image[row0 : row0 + size, col0 : col0 + size]
            mean, variance, cv2, enl = _spatial_stats(values, roi_support)
            member_rows.append({
                "roi": name,
                "role": "Q",
                "role_index": index,
                "date": str(q_dates[index]),
                "valid_pixel_count": int(roi_support.sum()),
                "roi_mean": mean,
                "spatial_variance": variance,
                "spatial_cv2": cv2,
                "spatial_enl": enl,
                "relative_mean_difference_to_pooled_ab16": (mean - pooled_mean) / pooled_mean,
            })

        baseline_enl: dict[str, float | None] = {"A": None, "B": None}
        for role_name, role_stack, role_indices in (("A", role_a, a_indices), ("B", role_b, b_indices)):
            for role_index, archive_index in enumerate(role_indices):
                values = role_stack[role_index, row0 : row0 + size, col0 : col0 + size]
                mean, variance, cv2, enl = _spatial_stats(values, roi_support)
                member_rows.append({
                    "roi": name,
                    "role": role_name,
                    "role_index": role_index,
                    "date": str(ab_dates[archive_index]),
                    "valid_pixel_count": int(roi_support.sum()),
                    "roi_mean": mean,
                    "spatial_variance": variance,
                    "spatial_cv2": cv2,
                    "spatial_enl": enl,
                    "relative_mean_difference_to_pooled_ab16": (mean - pooled_mean) / pooled_mean,
                })

        for period_count in period_counts:
            a_selected = evenly_spaced_indices(len(a_indices), int(period_count))
            b_selected = evenly_spaced_indices(len(b_indices), int(period_count))
            mean_a = role_a[a_selected].mean(axis=0)
            mean_b = role_b[b_selected].mean(axis=0)
            a_values = mean_a[row0 : row0 + size, col0 : col0 + size]
            b_values = mean_b[row0 : row0 + size, col0 : col0 + size]
            a_mean, a_variance, a_cv2, a_enl = _spatial_stats(a_values, roi_support)
            b_mean, b_variance, b_cv2, b_enl = _spatial_stats(b_values, roi_support)
            diff = a_values[roi_support] - b_values[roi_support]
            rms_difference = float(np.sqrt(np.mean(np.square(diff))))
            split_mean = (a_mean + b_mean) / 2.0
            spread_proxy = rms_difference / abs(split_mean)
            reference_period_rows.append({
                "roi": name,
                "period_count": int(period_count),
                "selected_a_indices_zero_based": a_selected,
                "selected_b_indices_zero_based": b_selected,
                "selected_a_dates": [str(ab_dates[a_indices[i]]) for i in a_selected],
                "selected_b_dates": [str(ab_dates[b_indices[i]]) for i in b_selected],
                "a_mean": a_mean,
                "b_mean": b_mean,
                "a_spatial_variance": a_variance,
                "b_spatial_variance": b_variance,
                "a_spatial_cv2": a_cv2,
                "b_spatial_cv2": b_cv2,
                "a_spatial_enl": a_enl,
                "b_spatial_enl": b_enl,
                "a_spatial_enl_gain_vs_n1": None,
                "b_spatial_enl_gain_vs_n1": None,
                "a_minus_b_mean": float(np.mean(diff)),
                "a_minus_b_rmse": rms_difference,
                "a_b_normalized_rms_spread_proxy": spread_proxy,
                "a_b_normalized_rms_spread_ratio_to_n1": None,
                "interpretation": "单组开发性 A/B split spread proxy；不等于纯散斑方差或经校准噪声估计。",
            })

    for roi in roi_specs:
        name = str(roi["name"])
        roi_rows = [row for row in reference_period_rows if row["roi"] == name]
        baseline = next(row for row in roi_rows if row["period_count"] == 1)
        for row in roi_rows:
            for role_name in ("a", "b"):
                current_enl = row[f"{role_name}_spatial_enl"]
                baseline_value = baseline[f"{role_name}_spatial_enl"]
                row[f"{role_name}_spatial_enl_gain_vs_n1"] = (
                    current_enl / baseline_value
                    if current_enl is not None and baseline_value is not None and baseline_value > 0
                    else None
                )
            baseline_spread = baseline["a_b_normalized_rms_spread_proxy"]
            row["a_b_normalized_rms_spread_ratio_to_n1"] = (
                row["a_b_normalized_rms_spread_proxy"] / baseline_spread
                if baseline_spread > 0
                else None
            )

    return {
        "support_pixel_count": int(common.sum()),
        "member_rows": member_rows,
        "reference_period_rows": reference_period_rows,
        "development_only": True,
        "formal_qualification": False,
        "clean_reference_claim": False,
        "independent_generalization_claim": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
        "i_role_values_used_in_support_or_metrics": False,
        "interpretation_boundary": "空间 ENL、日期差和 A/B split spread 同时含纹理、剩余噪声、时间变化与产品处理影响；该单组描述分析不能识别纯纹理下限或纯散斑方差，也不能解释历史 J3 失败的因果占比。",
    }


def _load_archive(archive_path: Path, expected_keys: Sequence[str]) -> dict[str, np.ndarray]:
    with np.load(archive_path, allow_pickle=False) as archive:
        missing = set(expected_keys) - set(archive.files)
        if missing:
            raise ValueError(f"archive is missing frozen members: {sorted(missing)}")
        return {key: archive[key] for key in expected_keys}


def _load_protocol_inputs(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "PHASE-JR2.3-S23E015-DESCRIPTIVE-V1R1":
        raise ValueError("unexpected JR2.3 S23E015 protocol")
    base = ROOT / protocol["input_contract"]["root"]
    contract = protocol["input_contract"]
    freeze_path = base / contract["freeze_manifest"]
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if sha256_file(freeze_path) != contract["freeze_manifest_sha256"]:
        raise ValueError("S23E015 date freeze hash mismatch")
    for key in ("q_archive", "ab_archive", "reference_products"):
        spec = contract[key]
        manifest_path = base / spec["manifest"]
        archive_path = base / spec["path"]
        if sha256_file(manifest_path) != spec["manifest_sha256"]:
            raise ValueError(f"{key} ingest manifest hash mismatch")
        if sha256_file(archive_path) != spec["sha256"]:
            raise ValueError(f"{key} archive hash mismatch")
    qualification_path = base / contract["reference_products"]["manifest"]
    qualification = json.loads(qualification_path.read_text(encoding="utf-8"))
    if qualification.get("q_archive_sha256") != contract["q_archive"]["sha256"]:
        raise ValueError("reference qualification does not bind the frozen Q archive")
    if qualification.get("ab_archive_sha256") != contract["ab_archive"]["sha256"]:
        raise ValueError("reference qualification does not bind the frozen A/B archive")
    if qualification.get("reference_products_sha256") != contract["reference_products"]["sha256"]:
        raise ValueError("reference qualification does not bind the frozen products archive")
    return protocol, freeze


def load_and_analyze(protocol_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    protocol, freeze = _load_protocol_inputs(protocol_path)
    base = ROOT / protocol["input_contract"]["root"]
    contract = protocol["input_contract"]
    q_spec, ab_spec, ref_spec = contract["q_archive"], contract["ab_archive"], contract["reference_products"]
    q_archive = _load_archive(base / q_spec["path"], q_spec["keys"])
    ab_archive = _load_archive(base / ab_spec["path"], ab_spec["keys"])
    ref_archive = _load_archive(base / ref_spec["path"], ref_spec["keys"])

    q_group_manifest = next(row for row in json.loads((base / q_spec["manifest"]).read_text(encoding="utf-8"))["groups"] if row["label"] == "S23E015")
    ab_group_manifest = next(row for row in json.loads((base / ab_spec["manifest"]).read_text(encoding="utf-8"))["groups"] if row["label"] == "S23E015")
    q_members = _text_values(q_archive["S23E015_member_ids"])
    ab_members = _text_values(ab_archive["S23E015_member_ids"])
    roles = _text_values(ab_archive["S23E015_roles"])
    q_records = q_group_manifest["member_records"]
    ab_records = ab_group_manifest["member_records"]
    if q_members != [row["item_id"] for row in q_records]:
        raise ValueError("Q member IDs/order differ from the frozen ingest manifest")
    if ab_members != [row["item_id"] for row in ab_records]:
        raise ValueError("A/B member IDs/order differ from the frozen ingest manifest")
    if roles != [row["role"] for row in ab_records]:
        raise ValueError("A/B/I roles/order differ from the frozen ingest manifest")
    if any(row["role"] != "Q" for row in q_records):
        raise ValueError("Q archive contains a non-Q role")
    q_dates = [str(row["date"]) for row in q_records]
    ab_dates = [str(row["date"]) for row in ab_records]
    freeze_group = next(row for row in freeze["groups"] if row["label"] == "S23E015")
    frozen_roles = freeze_group["role_assignment"]["members"]
    frozen_q_members = [row["item_id"] for row in frozen_roles["Q"]]
    frozen_ab_members = [
        row["item_id"]
        for role_name in ("A", "B", "I")
        for row in frozen_roles[role_name]
    ]
    if q_members != frozen_q_members or ab_members != frozen_ab_members:
        raise ValueError("archive members differ from the frozen date-role mapping")
    result = analyze_group(
        q_archive["S23E015_vv"],
        q_archive["S23E015_mask"],
        ab_archive["S23E015_vv"],
        ab_archive["S23E015_mask"],
        roles,
        ref_archive["S23E015_stable_mask"],
        q_dates=q_dates,
        ab_dates=ab_dates,
        roi_specs=protocol["analysis"]["fixed_rois_hr"],
        period_counts=protocol["analysis"]["period_counts"],
    )
    result.update({
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(protocol_path),
        "group": "S23E015",
        "group_role": "development_only",
        "q_dates": q_dates,
        "a_dates": [date for date, role in zip(ab_dates, roles) if role == "A"],
        "b_dates": [date for date, role in zip(ab_dates, roles) if role == "B"],
        "q_a_b_dates_disjoint": not bool(set(q_dates) & set(ab_dates)),
        "i_role_pixels_decoded_with_stacked_ab_archive": True,
        "i_role_values_used_in_support_or_metrics": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
        "formal_j3_status_changed": False,
        "formal_j4_status_changed": False,
    })
    inputs = {
        "protocol_sha256": sha256_file(protocol_path),
        "freeze_manifest_sha256": sha256_file(base / contract["freeze_manifest"]),
        "q_archive_sha256": sha256_file(base / q_spec["path"]),
        "q_manifest_sha256": sha256_file(base / q_spec["manifest"]),
        "ab_archive_sha256": sha256_file(base / ab_spec["path"]),
        "ab_manifest_sha256": sha256_file(base / ab_spec["manifest"]),
        "reference_products_sha256": sha256_file(base / ref_spec["path"]),
        "reference_qualification_sha256": sha256_file(base / ref_spec["manifest"]),
    }
    return result, inputs


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty result table: {path}")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(value), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="对 S23E015 已访问的 development 归档做固定 ROI 描述性诊断。")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    output_root = args.output_root or (ROOT / protocol["output_root"])
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output root already contains files: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    summary, inputs = load_and_analyze(args.protocol)
    metrics_path = output_root / "jr2_s23e015_member_metrics.csv"
    periods_path = output_root / "jr2_s23e015_reference_period_metrics.csv"
    summary_path = output_root / "jr2_s23e015_summary.json"
    _write_csv(metrics_path, summary["member_rows"])
    _write_csv(periods_path, summary["reference_period_rows"])
    summary_for_disk = {key: value for key, value in summary.items() if key not in {"member_rows", "reference_period_rows"}}
    _write_json(summary_path, summary_for_disk)
    manifest = {
        "schema_version": 1,
        "run_id": protocol["protocol_id"].removeprefix("PHASE-"),
        "status": "COMPLETE_DEVELOPMENT_DESCRIPTIVE_ONLY",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": inputs["protocol_sha256"],
        "input_hashes": inputs,
        "source_sha256": {"scripts/phase_jr2_real_diagnostic.py": sha256_file(Path(__file__))},
        "output_files": {
            metrics_path.name: {"sha256": sha256_file(metrics_path), "bytes": metrics_path.stat().st_size, "rows": len(summary["member_rows"])},
            periods_path.name: {"sha256": sha256_file(periods_path), "bytes": periods_path.stat().st_size, "rows": len(summary["reference_period_rows"])},
            summary_path.name: {"sha256": sha256_file(summary_path), "bytes": summary_path.stat().st_size},
        },
        "support_pixel_count": summary["support_pixel_count"],
        "runtime_seconds": time.perf_counter() - started,
        "numpy_version": np.__version__,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "S23E015_accessed_in_prior_jr4": True,
        "i_role_pixels_decoded_with_stacked_ab_archive": True,
        "i_role_values_used_in_support_or_metrics": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
        "formal_j3_status_changed": False,
        "formal_j4_status_changed": False,
        "clean_reference_claim": False,
        "independent_generalization_claim": False,
    }
    _write_json(output_root / "jr2_s23e015_run_manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "support_pixel_count": manifest["support_pixel_count"], "output_root": str(output_root)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
