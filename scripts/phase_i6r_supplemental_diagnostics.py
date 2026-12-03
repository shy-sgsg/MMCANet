"""Descriptive post-qualification diagnostics for the frozen Phase I6-R series."""
from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from scipy import ndimage

from scripts.phase_i6r_public_data import append_access_record

ROOT = Path(__file__).resolve().parents[1]


def _pearson(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64).ravel()
    right = np.asarray(right, dtype=np.float64).ravel()
    finite = np.isfinite(left) & np.isfinite(right)
    left, right = left[finite], right[finite]
    if left.size < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _summary(values: np.ndarray, mask: np.ndarray) -> dict[str, float | int | None]:
    selected = np.asarray(values, dtype=np.float64)[mask]
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        return {"count": 0, "median": None, "p95": None}
    return {
        "count": int(selected.size),
        "median": float(np.median(selected)),
        "p95": float(np.quantile(selected, 0.95)),
    }


def _local_variance_summary(values: np.ndarray, stable: np.ndarray) -> dict[str, float | int | None]:
    image = np.asarray(values, dtype=np.float64)
    local_mean = ndimage.uniform_filter(image, size=7, mode="reflect")
    local_second_moment = ndimage.uniform_filter(image * image, size=7, mode="reflect")
    variance = np.maximum(local_second_moment - local_mean * local_mean, 0.0)
    return _summary(variance, stable & np.isfinite(image))


def _edge_gradient(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    filled = np.where(valid, image, np.nanmedian(image[valid]))
    log_image = np.log1p(np.maximum(filled, 0.0))
    gx = ndimage.sobel(log_image, axis=1, mode="nearest") / 8.0
    gy = ndimage.sobel(log_image, axis=0, mode="nearest") / 8.0
    return np.hypot(gx, gy)


def validate_frozen_series(
    series: dict[str, Any],
    qualification: dict[str, Any],
    series_sha256: str,
) -> dict[str, Any]:
    expected_sha = qualification.get("series_freeze_sha256")
    if not expected_sha or series_sha256 != expected_sha:
        raise ValueError("series freeze hash does not match the qualification report")

    members = series.get("chronological_members")
    if not isinstance(members, list) or len(members) != 12:
        raise ValueError("series freeze must contain exactly 12 chronological members")

    dates = [str(member.get("date", "")) for member in members]
    try:
        parsed_dates = [datetime.fromisoformat(value.replace("Z", "+00:00")) for value in dates]
    except ValueError as exc:
        raise ValueError("series freeze contains an invalid date") from exc
    if any(value.tzinfo is None for value in parsed_dates):
        raise ValueError("series freeze dates must include a timezone")
    day_labels = [value[:10] for value in dates]
    if day_labels != sorted(day_labels) or len(set(day_labels)) != 12:
        raise ValueError("series freeze dates must be unique and ascending")

    role_indices = qualification.get("role_indices_zero_based", {})
    expected_roles: list[str | None] = [None] * 12
    for role, indices in role_indices.items():
        if role not in {"input", "reference_A", "reference_B"}:
            raise ValueError("qualification report contains an unexpected role")
        for index in indices:
            if not isinstance(index, int) or index < 0 or index >= 12 or expected_roles[index] is not None:
                raise ValueError("qualification role indices are invalid or overlapping")
            expected_roles[index] = role
    roles = [member.get("role") for member in members]
    if roles != expected_roles:
        raise ValueError("series roles do not match the qualification report")
    role_counts = Counter(roles)
    if dict(role_counts) != {"input": 2, "reference_A": 5, "reference_B": 5}:
        raise ValueError("series roles must follow the frozen 2/5/5 assignment")
    return {
        "series_freeze_sha256": series_sha256,
        "dates": dates,
        "role_counts": dict(role_counts),
    }


def compute_diagnostics(
    values: np.ndarray,
    valid: np.ndarray,
    dates: Sequence[str],
    input_indices: Sequence[int],
    reference_a: np.ndarray,
    reference_b: np.ndarray,
    stable: np.ndarray,
) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    reference_a = np.asarray(reference_a, dtype=np.float64)
    reference_b = np.asarray(reference_b, dtype=np.float64)
    stable = np.asarray(stable, dtype=bool)
    if values.ndim != 3 or valid.shape != values.shape:
        raise ValueError("values/valid must have matching [date, height, width] shapes")
    if len(dates) != values.shape[0] or len(input_indices) != 2:
        raise ValueError("dates must match the series and exactly two frozen inputs are required")
    if reference_a.shape != values.shape[1:] or reference_b.shape != values.shape[1:] or stable.shape != values.shape[1:]:
        raise ValueError("reference and stable-mask grids must match the SAR window")
    if len(set(input_indices)) != 2 or any(i < 0 or i >= values.shape[0] for i in input_indices):
        raise ValueError("input indices must be two distinct in-range dates")

    common_valid = valid.all(axis=0) & np.isfinite(values).all(axis=0)
    common_stable = common_valid & stable
    day = np.asarray([np.datetime64(date[:10]).astype("datetime64[D]").astype(int) for date in dates], dtype=np.float64)
    t = day - day.mean()
    slope = np.tensordot(t, values, axes=(0, 0)) / np.dot(t, t)
    residual = values - (values.mean(axis=0) + t[:, None, None] * slope)
    temporal_left = residual[:-1, common_stable].ravel()
    temporal_right = residual[1:, common_stable].ravel()
    temporal_corr = _pearson(temporal_left, temporal_right)

    spatial_h, spatial_v = [], []
    for image in values:
        logged = np.log1p(np.maximum(image, 0.0))
        highpass = logged - ndimage.uniform_filter(logged, size=3, mode="reflect")
        hmask = common_stable[:, :-1] & common_stable[:, 1:]
        vmask = common_stable[:-1, :] & common_stable[1:, :]
        spatial_h.append(_pearson(highpass[:, :-1][hmask], highpass[:, 1:][hmask]))
        spatial_v.append(_pearson(highpass[:-1, :][vmask], highpass[1:, :][vmask]))
    finite_h = [value for value in spatial_h if value is not None]
    finite_v = [value for value in spatial_v if value is not None]

    input_stack = values[list(input_indices)]
    bright_values = input_stack[:, common_valid].ravel()
    threshold = float(np.quantile(bright_values, 0.999)) if bright_values.size else None
    bright_mask = np.zeros(common_stable.shape, dtype=bool)
    if threshold is not None:
        bright_mask = common_valid & np.any(input_stack >= threshold, axis=0)
    bright_count = int(bright_mask.sum())
    bright = {
        "input_only_threshold_p99_9": threshold,
        "pixel_count": bright_count,
        "input_peaks": [float(np.max(values[i][bright_mask])) if bright_count else None for i in input_indices],
        "input_sums": [float(np.sum(values[i][bright_mask], dtype=np.float64)) if bright_count else None for i in input_indices],
        "input_means": [float(np.mean(values[i][bright_mask])) if bright_count else None for i in input_indices],
        "reference_A_peak": float(np.max(reference_a[bright_mask])) if bright_count else None,
        "reference_B_peak": float(np.max(reference_b[bright_mask])) if bright_count else None,
        "reference_A_sum": float(np.sum(reference_a[bright_mask], dtype=np.float64)) if bright_count else None,
        "reference_B_sum": float(np.sum(reference_b[bright_mask], dtype=np.float64)) if bright_count else None,
        "reference_A_mean": float(np.mean(reference_a[bright_mask])) if bright_count else None,
        "reference_B_mean": float(np.mean(reference_b[bright_mask])) if bright_count else None,
    }

    gradient_a = _edge_gradient(reference_a, common_stable)
    gradient_b = _edge_gradient(reference_b, common_stable)
    edge_a = common_stable & (gradient_a >= np.quantile(gradient_a[common_stable], 0.95))
    edge_b = common_stable & (gradient_b >= np.quantile(gradient_b[common_stable], 0.95))
    edge_union = edge_a | edge_b
    edge_summary = {
        "edge_union_pixel_count": int(edge_union.sum()),
        "reference_A_gradient": _summary(gradient_a, edge_union),
        "reference_B_gradient": _summary(gradient_b, edge_union),
        "edge_width": "UNMEASURED_NO_FROZEN_WIDTH_OPERATOR",
    }
    mean_a = edge_summary["reference_A_gradient"]["median"]
    mean_b = edge_summary["reference_B_gradient"]["median"]
    edge_summary["median_gradient_relative_difference"] = (
        abs(mean_a - mean_b) / max(abs((mean_a + mean_b) / 2.0), np.finfo(float).eps)
        if mean_a is not None and mean_b is not None else None
    )

    return {
        "schema_version": 1,
        "status": "DESCRIPTIVE_ONLY_NOT_A_QUALIFICATION_GATE",
        "dates": list(dates),
        "common_valid_pixel_count": int(common_valid.sum()),
        "valid_pixel_count": int(common_stable.sum()),
        "temporal_residual_lag1_correlation": {
            "method": "pooled Pearson correlation between adjacent-date residuals after per-pixel OLS linear trend removal using UTC day indices",
            "pooled": temporal_corr,
        },
        "spatial_highpass_residual_lag1_correlation": {
            "method": "per-date Pearson lag-1 correlation of log1p(VV) minus 3x3 local uniform mean on common stable pixels",
            "horizontal_by_date": spatial_h,
            "vertical_by_date": spatial_v,
            "horizontal_median": float(np.median(finite_h)) if finite_h else None,
            "vertical_median": float(np.median(finite_v)) if finite_v else None,
            "limitation": "high-pass residuals mix speckle and real texture; not a pure-speckle estimate",
        },
        "local_variance_7x7_linear_VV": {
            "dates": [_local_variance_summary(values[i], common_stable) for i in range(values.shape[0])],
            "reference_A": _local_variance_summary(reference_a, common_stable),
            "reference_B": _local_variance_summary(reference_b, common_stable),
            "limitation": "local variance includes texture and is not ENL or a homogeneous-ROI estimate",
        },
        "bright_structure_summary": bright,
        "edge_gradient_summary": edge_summary,
        "unchanged_qualification_status": "NOT_QUALIFIED_FOR_CPU_PILOT",
        "cpu_pilot_allowed": False,
        "gpu_seconds": 0,
    }


def main() -> int:
    run = ROOT / "experiments/phase_i6r_deafrica_20261203"
    data_root = ROOT / "data/phase_i6r_deafrica_20261203"
    protocol_path = ROOT / "protocols/mmcanet_phase_i6r/postqualification_diagnostics_v3_20261203.json"
    protocol = json.loads(protocol_path.read_text())
    output_path = ROOT / protocol["output"]
    if output_path.exists():
        raise FileExistsError(output_path)
    series_path = run / "selected_series_freeze.json"
    series_bytes = series_path.read_bytes()
    series = json.loads(series_bytes)
    qualification_path = run / "reference_qualification_v3.json"
    qualification = json.loads(qualification_path.read_text())
    series_validation = validate_frozen_series(
        series, qualification, hashlib.sha256(series_bytes).hexdigest()
    )
    values, valid, dates, roles = [], [], [], []
    verified_inputs = {}
    for member in series["chronological_members"]:
        item_id = member["item_id"]
        vv_path, mask_path = data_root / f"{item_id}_VV.tif", data_root / f"{item_id}_MASK.tif"
        for path in (vv_path, mask_path):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if qualification["source_asset_sha256"].get(path.name) != digest:
                raise ValueError(f"input hash differs from frozen qualification: {path.name}")
            verified_inputs[path.name] = digest
        with rasterio.open(vv_path) as ds:
            values.append(ds.read(1))
        with rasterio.open(mask_path) as ds:
            valid.append(ds.read(1) == 1)
        dates.append(member["date"])
        roles.append(member["role"])
    values_np = np.stack(values)
    valid_np = np.stack(valid) & np.isfinite(values_np)
    input_indices = [i for i, role in enumerate(roles) if role == "input"]
    ref_paths = {
        name: (Path(info["path"]) if Path(info["path"]).is_absolute() else ROOT / info["path"])
        for name, info in qualification["generated_outputs"].items()
    }
    for name, path in ref_paths.items():
        expected = qualification["generated_outputs"][name]["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"generated output hash mismatch: {name}")
    with rasterio.open(ref_paths["reference_A"]) as ds:
        ref_a = ds.read(1)
    with rasterio.open(ref_paths["reference_B"]) as ds:
        ref_b = ds.read(1)
    with rasterio.open(ref_paths["stable_mask"]) as ds:
        stable = ds.read(1) == 1
    result = compute_diagnostics(values_np, valid_np, dates, input_indices, ref_a, ref_b, stable)
    result.update({
        "protocol_path": str(protocol_path.relative_to(ROOT)),
        "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        "series_freeze_sha256": series_validation["series_freeze_sha256"],
        "series_dates": series_validation["dates"],
        "series_role_counts": series_validation["role_counts"],
        "qualification_report_sha256": hashlib.sha256(qualification_path.read_bytes()).hexdigest(),
        "source_asset_sha256": verified_inputs,
        "test_or_confirmation_accessed": False,
        "gate_or_selection_changed": False,
    })
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    append_access_record(run / "supplemental_diagnostics_access.jsonl", {
        "status": result["status"],
        "output": str(output_path.relative_to(ROOT)),
        "test_or_confirmation_accessed": False,
        "gate_or_selection_changed": False,
    })
    print(json.dumps({
        "分析状态": result["status"],
        "common_stable_pixels": result["valid_pixel_count"],
        "temporal_residual_lag1_correlation": result["temporal_residual_lag1_correlation"]["pooled"],
        "bright_structure_pixels": result["bright_structure_summary"]["pixel_count"],
        "CPU_pilot": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
