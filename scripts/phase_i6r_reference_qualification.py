"""Build independent temporal SAR references and evaluate frozen qualification gates."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import rasterio
from affine import Affine
from scipy import ndimage

from scripts.phase_i6r_public_data import append_access_record
from scripts.phase_i6r_raster_windows import write_window_exclusive

ROOT = Path(__file__).resolve().parents[1]
EPS = float(np.finfo(np.float32).eps)


def construct_references(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    reference_a_indices: Sequence[int],
    reference_b_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average linear intensities on pixels valid in every selected date."""
    values = np.asarray(values)
    valid = np.asarray(valid, dtype=bool)
    if values.ndim != 3 or valid.shape != values.shape:
        raise ValueError("values and valid must have matching [date, height, width] shapes")
    if len(reference_a_indices) != 5 or len(reference_b_indices) != 5:
        raise ValueError("the frozen statistical reference split requires five dates per group")
    if set(reference_a_indices).intersection(reference_b_indices):
        raise ValueError("reference A and B must use distinct acquisitions")
    common = valid.all(axis=0) & np.isfinite(values).all(axis=0)
    refs = []
    for indices in (reference_a_indices, reference_b_indices):
        mean = np.mean(values[list(indices)].astype(np.float64), axis=0).astype(np.float32)
        mean[~common] = np.nan
        refs.append(mean)
    return refs[0], refs[1], common


def _phase_shift(reference: np.ndarray, moving: np.ndarray, valid: np.ndarray) -> dict[str, float | None]:
    """Estimate subpixel translation from phase correlation of log-gradient images."""
    def feature(image: np.ndarray) -> np.ndarray:
        filled = np.where(valid, image, np.nanmedian(image[valid]))
        log_image = np.log1p(np.maximum(filled, 0.0))
        gy, gx = np.gradient(log_image)
        gradient = np.hypot(gx, gy)
        gradient[~valid] = 0.0
        gradient -= gradient[valid].mean()
        taper = np.outer(np.hanning(gradient.shape[0]), np.hanning(gradient.shape[1]))
        return gradient * taper

    a, b = feature(reference), feature(moving)
    cross = np.fft.fft2(a) * np.conj(np.fft.fft2(b))
    magnitude = np.abs(cross)
    if not np.any(magnitude > 0):
        return {"dy": None, "dx": None, "magnitude_pixels": None, "peak_to_sidelobe": None, "uncertainty_pixels": None}
    corr = np.fft.ifft2(cross / np.maximum(magnitude, EPS)).real
    py, px = np.unravel_index(np.argmax(corr), corr.shape)

    def subpixel(before: float, center: float, after: float) -> float:
        denominator = before - 2.0 * center + after
        return 0.5 * (before - after) / denominator if abs(denominator) > EPS else 0.0

    dy = float(py if py <= corr.shape[0] // 2 else py - corr.shape[0])
    dx = float(px if px <= corr.shape[1] // 2 else px - corr.shape[1])
    dy += subpixel(corr[(py - 1) % corr.shape[0], px], corr[py, px], corr[(py + 1) % corr.shape[0], px])
    dx += subpixel(corr[py, (px - 1) % corr.shape[1]], corr[py, px], corr[py, (px + 1) % corr.shape[1]])
    excluded = corr.copy()
    excluded[max(0, py - 2):py + 3, max(0, px - 2):px + 3] = np.nan
    sidelobes = excluded[np.isfinite(excluded)]
    psr = float((corr[py, px] - sidelobes.mean()) / (sidelobes.std() + EPS)) if sidelobes.size else None
    return {"dy": dy, "dx": dx, "magnitude_pixels": float(math.hypot(dy, dx)), "peak_to_sidelobe": psr, "uncertainty_pixels": float(1.0 / max(psr, 1.0)) if psr is not None else None}


def _edge_position_p95(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float | None:
    """Sobel edge sets at each image's valid-pixel 95th gradient percentile; symmetric distance."""
    def edges(image: np.ndarray) -> np.ndarray:
        image = np.where(valid, image, np.nanmedian(image[valid]))
        image = np.log1p(np.maximum(image, 0.0))
        gx = ndimage.sobel(image, axis=1, mode="nearest") / 8.0
        gy = ndimage.sobel(image, axis=0, mode="nearest") / 8.0
        strength = np.hypot(gx, gy)
        threshold = np.quantile(strength[valid], 0.95)
        return (strength >= threshold) & valid

    edge_a, edge_b = edges(a), edges(b)
    if not edge_a.any() or not edge_b.any():
        return None
    dist_to_b = ndimage.distance_transform_edt(~edge_b)
    dist_to_a = ndimage.distance_transform_edt(~edge_a)
    distances = np.concatenate([dist_to_b[edge_a], dist_to_a[edge_b]])
    return float(np.quantile(distances, 0.95)) if distances.size else None


def _enl(values: np.ndarray) -> float | None:
    flat = np.asarray(values, dtype=np.float64)
    flat = flat[np.isfinite(flat)]
    if flat.size < 2:
        return None
    variance = float(np.var(flat, ddof=1))
    return float(np.mean(flat) ** 2 / variance) if variance > 0 else None


def write_reference_artifacts(
    output_dir: str | Path,
    result: dict[str, Any],
    ref_a: np.ndarray,
    ref_b: np.ndarray,
    common: np.ndarray,
    stable: np.ndarray,
    profile: dict[str, Any],
    *,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write A/B and stable-mask GeoTIFFs exclusively, then bind their hashes in JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path) if report_path is not None else output_dir / "reference_qualification.json"
    paths = {
        "reference_A": output_dir / "stat_reference_A_VV_mean.tif",
        "reference_B": output_dir / "stat_reference_B_VV_mean.tif",
        "stable_mask": output_dir / "stable_mask_A_B.tif",
        "report": report_path,
    }
    existing = [path for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(existing[0])

    float_profile = dict(profile)
    float_profile.update(driver="GTiff", width=ref_a.shape[1], height=ref_a.shape[0], count=1, dtype="float32", nodata=float("nan"), compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    out_a, out_b = ref_a.astype(np.float32, copy=True), ref_b.astype(np.float32, copy=True)
    out_a[~common], out_b[~common] = np.nan, np.nan
    write_window_exclusive(paths["reference_A"], out_a, float_profile)
    write_window_exclusive(paths["reference_B"], out_b, float_profile)
    mask_profile = dict(float_profile, dtype="uint8", nodata=255)
    stable_output = stable.astype(np.uint8)
    stable_output[~common] = 255
    write_window_exclusive(paths["stable_mask"], stable_output, mask_profile)

    report = dict(result)
    report["generated_outputs"] = {}
    for name in ("reference_A", "reference_B", "stable_mask"):
        path = paths[name]
        with rasterio.open(path) as dataset:
            nodata = dataset.nodata
        report["generated_outputs"][name] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(stable.shape),
            "dtype": "uint8" if name == "stable_mask" else "float32",
            "nodata": 255 if name == "stable_mask" else ("NaN" if nodata is not None and math.isnan(nodata) else nodata),
        }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    return report


def qualify(values: np.ndarray, valid: np.ndarray, dates: Sequence[str], roles: Sequence[str]) -> dict[str, Any]:
    if values.shape[0] != 12 or valid.shape != values.shape or len(dates) != 12 or len(roles) != 12:
        raise ValueError("qualification requires the exact frozen 12-date series")
    a_indices = [i for i, role in enumerate(roles) if role == "reference_A"]
    b_indices = [i for i, role in enumerate(roles) if role == "reference_B"]
    input_indices = [i for i, role in enumerate(roles) if role == "input"]
    if len(a_indices) != 5 or len(b_indices) != 5 or len(input_indices) != 2:
        raise ValueError("role counts must be exactly 2/5/5")
    ref_a, ref_b, common = construct_references(values, valid, reference_a_indices=a_indices, reference_b_indices=b_indices)
    values64 = values.astype(np.float64)
    average = (ref_a.astype(np.float64) + ref_b.astype(np.float64)) / 2.0
    relative_difference = np.abs(ref_a.astype(np.float64) - ref_b.astype(np.float64)) / np.maximum(np.abs(average), EPS)
    stable = common & (relative_difference <= 0.5)
    common_count = int(common.sum())
    stable_fraction = float(stable.sum() / common_count) if common_count else 0.0
    a_flat, b_flat = ref_a[common].astype(np.float64), ref_b[common].astype(np.float64)
    a_mean, b_mean = float(a_flat.mean()), float(b_flat.mean())
    a_median, b_median = float(np.median(a_flat)), float(np.median(b_flat))
    mean_relative_difference = abs(a_mean - b_mean) / max(abs((a_mean + b_mean) / 2), EPS)
    median_relative_difference = abs(a_median - b_median) / max(abs((a_median + b_median) / 2), EPS)
    correlation = float(np.corrcoef(a_flat, b_flat)[0, 1]) if common_count > 1 and np.std(a_flat) > 0 and np.std(b_flat) > 0 else None
    day_numbers = np.asarray([np.datetime64(day[:10]).astype("datetime64[D]").astype(int) for day in dates], dtype=np.float64)
    t = day_numbers - day_numbers.mean()
    temporal_mean = np.mean(values64, axis=0)
    slope = np.tensordot(t, values64, axes=(0, 0)) / np.dot(t, t)
    span_fraction = np.abs(slope * (day_numbers.max() - day_numbers.min())) / np.maximum(np.abs(temporal_mean), EPS)
    trend_values = span_fraction[common]
    trend = {"median": float(np.median(trend_values)), "p95": float(np.quantile(trend_values, 0.95)), "maximum": float(np.max(trend_values))} if trend_values.size else {"median": None, "p95": None, "maximum": None}
    shifts = [_phase_shift(values[0], values[i], common) for i in range(1, 12)]
    max_shift = max((s["magnitude_pixels"] for s in shifts if s["magnitude_pixels"] is not None), default=None)
    edge_p95 = _edge_position_p95(ref_a, ref_b, common) if common_count else None
    input_enl = [_enl(values[i][stable]) for i in input_indices]
    reference_enl = [_enl(ref_a[stable]), _enl(ref_b[stable])]
    valid_input_enl = [x for x in input_enl if x is not None]
    enl_gain = (min(x for x in reference_enl if x is not None) / float(np.median(valid_input_enl))) if all(x is not None for x in reference_enl) and valid_input_enl else None
    # The full 256x256 land-cover mixture is not an independently identified homogeneous ROI.
    # Its spatial ENL is a diagnostic only and cannot satisfy the frozen ENL qualification gate.
    thresholds = {
        "valid_fraction_each_date_min": 0.8,
        "common_valid_fraction_all_12_min": 0.7,
        "maximum_estimated_translation_pixels": 0.5,
        "maximum_abs_linear_trend_over_span_fraction_of_temporal_mean": 0.1,
        "maximum_A_B_mean_relative_difference": 0.1,
        "maximum_A_B_median_relative_difference": 0.2,
        "minimum_A_B_spatial_correlation": 0.9,
        "maximum_A_B_edge_position_p95_pixels": 2.0,
        "minimum_reference_ENL_gain_over_median_input_ENL": 1.5,
        "minimum_stable_pixel_fraction": 0.7,
    }
    per_date_fraction = [float(valid[i].mean()) for i in range(12)]
    gates = {
        "per_date_coverage": min(per_date_fraction) >= thresholds["valid_fraction_each_date_min"],
        "common_coverage": float(common.mean()) >= thresholds["common_valid_fraction_all_12_min"],
        "registration": max_shift is not None and max_shift <= thresholds["maximum_estimated_translation_pixels"],
        "temporal_trend": trend["maximum"] is not None and trend["maximum"] <= thresholds["maximum_abs_linear_trend_over_span_fraction_of_temporal_mean"],
        "A_B_mean": mean_relative_difference <= thresholds["maximum_A_B_mean_relative_difference"],
        "A_B_median": median_relative_difference <= thresholds["maximum_A_B_median_relative_difference"],
        "A_B_correlation": correlation is not None and correlation >= thresholds["minimum_A_B_spatial_correlation"],
        "A_B_edge_position": edge_p95 is not None and edge_p95 <= thresholds["maximum_A_B_edge_position_p95_pixels"],
        "stable_pixel_fraction": stable_fraction >= thresholds["minimum_stable_pixel_fraction"],
        "reference_ENL": "UNMEASURED_NO_INDEPENDENT_HOMOGENEOUS_ROI",
    }
    eligible = all(value is True for value in gates.values())
    return {
        "schema_version": 1,
        "status": "QUALIFIED_FOR_CPU_PILOT" if eligible else "NOT_QUALIFIED_FOR_CPU_PILOT",
        "decision": "PASS" if eligible else "FAIL_OR_UNMEASURED_GATE",
        "measurement_domain": "linear VV backscatter; arithmetic temporal means; no dB averaging",
        "reference_interpretation": "A/B are independent 5-date statistical low-speckle candidates, not clean ground truth",
        "role_indices_zero_based": {"input": input_indices, "reference_A": a_indices, "reference_B": b_indices},
        "date_valid_fraction": per_date_fraction,
        "common_valid_fraction": float(common.mean()),
        "common_valid_pixel_count": common_count,
        "zero_value_fraction_by_date_on_valid": [float(np.count_nonzero((values[i] == 0) & valid[i]) / max(1, valid[i].sum())) for i in range(12)],
        "reference_summary_common_valid": {"A_mean": a_mean, "B_mean": b_mean, "A_median": a_median, "B_median": b_median, "mean_relative_difference": mean_relative_difference, "median_relative_difference": median_relative_difference, "spatial_correlation": correlation},
        "stable_pixel_fraction": stable_fraction,
        "unstable_pixel_fraction": float(1.0 - stable_fraction),
        "linear_temporal_trend_span_fraction": trend,
        "registration": {"method": "phase correlation on Hann-tapered gradient magnitude of log1p(linear VV); compared each date to input index 0", "translation_to_input_0": shifts, "maximum_translation_pixels": max_shift, "uncertainty_method": "inverse peak-to-sidelobe ratio, heuristic; not a calibrated confidence interval"},
        "edge_position": {"method": "Sobel gradient of log1p(linear VV), threshold each reference at its valid-pixel 95th percentile, symmetric Euclidean distance", "A_B_p95_pixels": edge_p95},
        "spatial_ENL_diagnostic_not_gate": {"ROI": "entire common stable window, land-cover homogeneity not established", "input_values": input_enl, "reference_values": reference_enl, "minimum_reference_gain_over_median_input": enl_gain, "gate_status": "UNMEASURED_NO_INDEPENDENT_HOMOGENEOUS_ROI"},
        "unmeasured_diagnostics": [
            "spatial_speckle_residual_correlation",
            "temporal_residual_correlation",
            "bright_structure_peak_and_local_integral_error",
            "edge_width_and_gradient_difference",
        ],
        "thresholds": thresholds,
        "gates": gates,
        "cpu_pilot_allowed": bool(eligible),
    }, ref_a, ref_b, common, stable


def main() -> int:
    run = ROOT / "experiments/phase_i6r_deafrica_20261203"
    data_dir = ROOT / "data/phase_i6r_deafrica_20261203"
    parser = argparse.ArgumentParser(description="基于冻结的 VV/MASK 时序资格审查并写出带哈希的参考产物")
    parser.add_argument("--data-dir", type=Path, default=data_dir)
    parser.add_argument("--output-dir", type=Path, default=data_dir / "qualification_outputs_v3")
    parser.add_argument("--report-path", type=Path, default=run / "reference_qualification_v3.json")
    args = parser.parse_args()
    output_paths = [args.output_dir / name for name in ("stat_reference_A_VV_mean.tif", "stat_reference_B_VV_mean.tif", "stable_mask_A_B.tif")]
    output_paths.append(args.report_path)
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(existing[0])
    series = json.loads((run / "selected_series_freeze.json").read_text())
    window_freeze = json.loads((run / "pixel_window_freeze.json").read_text())
    members = series["chronological_members"]
    values, masks, dates, roles = [], [], [], []
    input_hashes = {}
    for member in members:
        item_id = member["item_id"]
        vv_path, mask_path = args.data_dir / f"{item_id}_VV.tif", args.data_dir / f"{item_id}_MASK.tif"
        with rasterio.open(vv_path) as ds:
            values.append(ds.read(1))
            profile = ds.profile.copy()
        with rasterio.open(mask_path) as ds:
            masks.append(ds.read(1))
        input_hashes[vv_path.name] = hashlib.sha256(vv_path.read_bytes()).hexdigest()
        input_hashes[mask_path.name] = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        dates.append(member["date"])
        roles.append(member["role"])
    values_np = np.stack(values)
    masks_np = np.stack(masks)
    valid = (masks_np == 1) & np.isfinite(values_np)
    result, ref_a, ref_b, common, stable = qualify(values_np, valid, dates, roles)
    result.update({
        "protocol_path": "protocols/mmcanet_phase_i6r/deafrica_reference_v1_20261203.json",
        "protocol_sha256": hashlib.sha256((ROOT / "protocols/mmcanet_phase_i6r/deafrica_reference_v1_20261203.json").read_bytes()).hexdigest(),
        "series_freeze_sha256": hashlib.sha256((run / "selected_series_freeze.json").read_bytes()).hexdigest(),
        "pixel_window_freeze_sha256": hashlib.sha256((run / "pixel_window_freeze.json").read_bytes()).hexdigest(),
        "metric_definition_freeze_sha256": hashlib.sha256((run / "reference_metric_definition_freeze.json").read_bytes()).hexdigest(),
        "source_asset_sha256": input_hashes,
        "mask_valid_rule": "MASK==1 and finite VV; official DE Africa class definitions recorded in source review",
        "window": window_freeze["window"],
        "test_or_confirmation_accessed": False,
    })
    profile["transform"] = Affine(*window_freeze["window"]["affine_transform"][:6])
    result = write_reference_artifacts(args.output_dir, result, ref_a, ref_b, common, stable, profile, report_path=args.report_path)
    append_access_record(run / "reference_qualification_access.jsonl", {"status": result["status"], "decision": result["decision"], "cpu_pilot_allowed": result["cpu_pilot_allowed"], "reference_qualification_path": str(args.report_path)})
    print(json.dumps({"资格结论": result["status"], "通过门槛": result["gates"], "common_valid_fraction": result["common_valid_fraction"], "stable_pixel_fraction": result["stable_pixel_fraction"], "CPU_pilot": result["cpu_pilot_allowed"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    main()
