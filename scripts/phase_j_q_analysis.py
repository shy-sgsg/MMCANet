"""Q-only registration, temporal stability, ROI, and speckle analysis."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed(freeze_sha256: str, group: str, row: int, col: int, size: int) -> int:
    payload = f"{freeze_sha256}|{group}|{row}|{col}|{size}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    value = np.log1p(np.maximum(np.asarray(image, dtype=np.float64), 0.0))
    gy = ndimage.sobel(value, axis=0, mode="reflect") / 8.0
    gx = ndimage.sobel(value, axis=1, mode="reflect") / 8.0
    return np.hypot(gx, gy)


def estimate_translation(reference: np.ndarray, moving: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float]:
    """Return subpixel (row, column) shift from normalized phase correlation."""
    ref = np.asarray(reference, dtype=np.float64)
    mov = np.asarray(moving, dtype=np.float64)
    if ref.ndim != 2 or ref.shape != mov.shape:
        raise ValueError("registration images must be matching two-dimensional arrays")
    mask = np.isfinite(ref) & np.isfinite(mov)
    if valid is not None:
        valid = np.asarray(valid, dtype=bool)
        if valid.shape != ref.shape:
            raise ValueError("registration mask shape must match the images")
        mask &= valid
    if mask.mean() < 0.9:
        raise ValueError("registration requires at least 90% common valid pixels")
    ref = np.where(mask, ref, np.nanmedian(ref[mask]))
    mov = np.where(mask, mov, np.nanmedian(mov[mask]))
    height, width = ref.shape
    hann = np.outer(np.hanning(height), np.hanning(width))
    f_ref = np.fft.fft2(_gradient_magnitude(ref) * hann)
    f_mov = np.fft.fft2(_gradient_magnitude(mov) * hann)
    cross = f_ref * np.conj(f_mov)
    magnitude = np.abs(cross)
    if not np.isfinite(magnitude).all() or float(magnitude.max()) <= 1e-12:
        raise ValueError("registration phase correlation has no usable gradient energy")
    correlation = np.fft.ifft2(cross / np.maximum(magnitude, 1e-12)).real
    peak = np.unravel_index(int(np.argmax(correlation)), correlation.shape)
    shifts: list[float] = []
    for axis, index in enumerate(peak):
        length = correlation.shape[axis]
        lower = list(peak)
        center = list(peak)
        upper = list(peak)
        lower[axis] = (index - 1) % length
        upper[axis] = (index + 1) % length
        left = float(correlation[tuple(lower)])
        middle = float(correlation[tuple(center)])
        right = float(correlation[tuple(upper)])
        denominator = left - 2.0 * middle + right
        offset = 0.5 * (left - right) / denominator if abs(denominator) > 1e-12 else 0.0
        position = float(index) + float(np.clip(offset, -0.5, 0.5))
        shifts.append(position - length if position > length / 2 else position)
    return shifts[0], shifts[1]


def _block_means(values: np.ndarray, valid: np.ndarray, block_size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(values)
    time_count, height, width = values.shape
    if height % block_size or width % block_size:
        raise ValueError("tile dimensions must be divisible by the spatial block size")
    rows, cols = height // block_size, width // block_size
    shaped_values = np.where(valid, values, 0.0).reshape(time_count, rows, block_size, cols, block_size)
    shaped_valid = valid.reshape(time_count, rows, block_size, cols, block_size)
    totals = shaped_values.sum(axis=(2, 4))
    counts = shaped_valid.sum(axis=(2, 4))
    means = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    fraction = counts / float(block_size * block_size)
    return means.reshape(time_count, -1), fraction.reshape(time_count, -1)


def temporal_equivalence(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    seed: int,
    block_size: int = 8,
    bootstrap_replicates: int = 2000,
    margin: float = 0.10,
) -> dict[str, Any]:
    """Block-bootstrap every date's relative mean versus the same-draw temporal mean."""
    block_values, support = _block_means(values, valid, block_size)
    complete = np.all(np.isfinite(block_values) & (support >= 0.95), axis=0)
    block_values = block_values[:, complete]
    if block_values.shape[1] < 12:
        return {
            "status": "UNCERTAIN",
            "reason": "fewer than 12 complete 8x8 spatial blocks",
            "complete_blocks": int(block_values.shape[1]),
            "intervals": None,
        }
    rng = np.random.default_rng(seed)
    sample_index = rng.integers(0, block_values.shape[1], size=(bootstrap_replicates, block_values.shape[1]))
    draws = block_values[:, sample_index].mean(axis=2)
    draw_baseline = draws.mean(axis=0)
    relative = draws / np.maximum(draw_baseline[None, :], 1e-12) - 1.0
    lower = np.quantile(relative, 0.025, axis=1)
    upper = np.quantile(relative, 0.975, axis=1)
    passed = bool(np.all(lower >= -margin) and np.all(upper <= margin))
    return {
        "status": "PASS" if passed else "FAIL",
        "complete_blocks": int(block_values.shape[1]),
        "bootstrap_replicates": int(bootstrap_replicates),
        "margin": [-float(margin), float(margin)],
        "intervals": [[float(lo), float(hi)] for lo, hi in zip(lower, upper)],
    }


def _robust_texture(values: np.ndarray) -> tuple[float, float]:
    median = float(np.median(values))
    if median <= 0:
        return median, float("inf")
    mad = float(np.median(np.abs(values - median)))
    return median, float(1.4826 * mad / median)


def _candidate_rois(vv: np.ndarray, valid: np.ndarray, *, size: int = 32, texture_max: float = 0.30) -> list[dict[str, Any]]:
    counts = valid.sum(axis=0)
    totals = np.where(valid, vv, 0.0).sum(axis=0, dtype=np.float64)
    temporal_mean = np.divide(totals, counts, out=np.full_like(totals, np.nan), where=counts > 0)
    height, width = temporal_mean.shape
    if height % size or width % size:
        raise ValueError("Q window must be divisible by the ROI grid size")
    candidates: list[dict[str, Any]] = []
    for row in range(0, height, size):
        for col in range(0, width, size):
            tile_valid = valid[:, row : row + size, col : col + size]
            if float(tile_valid.mean()) < 0.95:
                continue
            tile = temporal_mean[row : row + size, col : col + size]
            values = tile[np.isfinite(tile)]
            if values.size < int(size * size * 0.95):
                continue
            median, texture = _robust_texture(values)
            if texture <= texture_max:
                candidates.append({"row_off": row, "col_off": col, "size": size, "median_intensity": median, "robust_texture": texture})
    if len(candidates) < 3:
        return []
    candidates.sort(key=lambda row: (row["median_intensity"], row["row_off"], row["col_off"]))
    strata = np.array_split(np.arange(len(candidates)), 3)
    selected = []
    for intensity_level, indices in zip(("low", "mid", "high"), strata):
        if indices.size == 0:
            return []
        pool = [candidates[int(index)] for index in indices]
        chosen = min(pool, key=lambda row: (row["robust_texture"], row["row_off"], row["col_off"]))
        selected.append({**chosen, "intensity_level": intensity_level})
    return selected


def _lag_correlation(image: np.ndarray, valid: np.ndarray, row_shift: int, col_shift: int) -> float | None:
    height, width = image.shape
    row_a = slice(max(0, row_shift), min(height, height + row_shift))
    row_b = slice(max(0, -row_shift), min(height, height - row_shift))
    col_a = slice(max(0, col_shift), min(width, width + col_shift))
    col_b = slice(max(0, -col_shift), min(width, width - col_shift))
    a, b = image[row_a, col_a], image[row_b, col_b]
    mask = valid[row_a, col_a] & valid[row_b, col_b] & np.isfinite(a) & np.isfinite(b)
    if int(mask.sum()) < 20:
        return None
    a, b = a[mask].astype(np.float64), b[mask].astype(np.float64)
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _roi_speckle(vv: np.ndarray, valid: np.ndarray, roi: dict[str, Any]) -> dict[str, Any]:
    row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
    series = vv[:, row : row + size, col : col + size]
    masks = valid[:, row : row + size, col : col + size]
    per_date = []
    for image, mask in zip(series, masks):
        data = image[mask & np.isfinite(image)].astype(np.float64)
        if data.size < 20:
            per_date.append({"enl": None, "gamma_ks_distance": None, "spatial_lag1_row": None, "spatial_lag1_col": None})
            continue
        mean = float(data.mean())
        variance = float(data.var(ddof=1))
        enl = mean * mean / variance if variance > 0 else float("inf")
        normalized = data / max(mean, 1e-12)
        shape = max(0.05, float(normalized.mean() ** 2 / max(normalized.var(ddof=1), 1e-12)))
        scale = 1.0 / shape
        sorted_values = np.sort(normalized)
        from scipy.stats import gamma

        cdf = gamma.cdf(sorted_values, a=shape, scale=scale)
        n = sorted_values.size
        ecdf_hi = np.arange(1, n + 1, dtype=np.float64) / n
        ecdf_lo = np.arange(0, n, dtype=np.float64) / n
        ks = float(max(np.max(np.abs(ecdf_hi - cdf)), np.max(np.abs(ecdf_lo - cdf))))
        per_date.append({
            "enl": float(enl),
            "gamma_shape_moment": float(shape),
            "gamma_ks_distance_descriptive": ks,
            "spatial_lag1_row": _lag_correlation(image, mask, 1, 0),
            "spatial_lag1_col": _lag_correlation(image, mask, 0, 1),
        })
    return {"roi": roi, "per_date": per_date}


def analyze_q_archive(
    *,
    archive_path: str | Path,
    ingest_manifest_path: str | Path,
    freeze_path: str | Path,
    rules_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    archive_path, ingest_manifest_path = Path(archive_path), Path(ingest_manifest_path)
    freeze_path, rules_path, output_path = Path(freeze_path), Path(rules_path), Path(output_path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    ingest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))
    freeze_sha = _sha256(freeze_path)
    if ingest.get("freeze_sha256") != freeze_sha or ingest.get("archive_sha256") != _sha256(archive_path):
        raise ValueError("Q archive manifest does not match the frozen group/date manifest or archive SHA")
    if rules.get("protocol_id") != "PHASE-J-J3-Q-STABILITY-ANALYSIS-V1":
        raise ValueError("unexpected Q-analysis ruleset")
    ingest_groups = {row["label"]: row for row in ingest.get("groups", [])}
    groups_results: list[dict[str, Any]] = []
    with np.load(archive_path, allow_pickle=False) as archive:
        for group in freeze["groups"]:
            label = str(group["label"])
            group_entry = ingest_groups.get(label)
            if group_entry is None:
                groups_results.append({"label": label, "role": group["role"], "q_stage_status": "FAIL", "reason": "group absent from acquisition manifest"})
                continue
            if group_entry.get("status") != "Q_WINDOWS_COMPLETE":
                groups_results.append({"label": label, "role": group["role"], "q_stage_status": "UNCERTAIN", "reason": "one or more frozen Q members were not acquired", "acquisition": group_entry})
                continue
            vv_key, mask_key, id_key = f"{label}_vv", f"{label}_mask", f"{label}_member_ids"
            if not {vv_key, mask_key, id_key}.issubset(archive.files):
                raise ValueError(f"complete Q group {label} is missing arrays from its archive")
            vv = np.asarray(archive[vv_key], dtype=np.float32)
            masks = np.asarray(archive[mask_key], dtype=np.uint8)
            member_ids = archive[id_key].astype(str).tolist()
            expected_members = list(group["role_assignment"]["members"]["Q"])
            expected_ids = [str(member["item_id"]) for member in expected_members]
            if member_ids != expected_ids or vv.shape != masks.shape or vv.shape[0] != len(expected_ids):
                raise ValueError(f"Q group {label} member order or array shape differs from the freeze")
            valid = (masks == 1) & np.isfinite(vv) & (vv > 0)
            per_member_valid = [float(row.mean()) for row in valid]
            common = np.all(valid, axis=0)
            if common.any():
                q_median = np.nanmedian(np.where(valid, vv, np.nan), axis=0)
            else:
                q_median = np.full(vv.shape[1:], np.nan, dtype=np.float32)
            shifts = []
            for item_id, image, image_valid in zip(member_ids, vv, valid):
                try:
                    row_shift, col_shift = estimate_translation(q_median, image, common & image_valid)
                    status = "PASS" if float(np.hypot(row_shift, col_shift)) <= float(rules["registration"]["acceptance_pixels"]) else "FAIL"
                    shifts.append({"item_id": item_id, "row_shift": row_shift, "col_shift": col_shift, "magnitude_pixels": float(np.hypot(row_shift, col_shift)), "status": status})
                except ValueError as exc:
                    shifts.append({"item_id": item_id, "status": "UNCERTAIN", "error": str(exc)})
            registration_ok = len(shifts) == len(expected_ids) and all(row["status"] == "PASS" for row in shifts)

            temporal_tiles = []
            stable_coverage = 0.0
            tile_size = int(rules["temporal_equivalence"]["stable_coverage_tile_pixels"])
            for row in range(0, vv.shape[1], tile_size):
                for col in range(0, vv.shape[2], tile_size):
                    tile_values = vv[:, row : row + tile_size, col : col + tile_size]
                    tile_valid = valid[:, row : row + tile_size, col : col + tile_size]
                    support = float(tile_valid.mean())
                    result = temporal_equivalence(
                        tile_values, tile_valid,
                        seed=_seed(freeze_sha, label, row, col, tile_size),
                        block_size=int(rules["temporal_equivalence"]["independent_spatial_block_pixels"]),
                        bootstrap_replicates=int(rules["temporal_equivalence"]["replicates"]),
                        margin=float(rules["temporal_equivalence"]["equivalence_margin_relative_full_span"][1]),
                    )
                    temporal_tiles.append({"row_off": row, "col_off": col, "size": tile_size, "valid_fraction": support, **result})
                    if result["status"] == "PASS":
                        stable_coverage += float(np.count_nonzero(np.all(tile_valid, axis=0))) / float(vv.shape[1] * vv.shape[2])

            uncertain_tile_coverage = sum(
                (float(np.count_nonzero(np.all(valid[:, row : row + tile_size, col : col + tile_size], axis=0))) / float(vv.shape[1] * vv.shape[2]))
                for row in range(0, vv.shape[1], tile_size)
                for col in range(0, vv.shape[2], tile_size)
                if next(tile for tile in temporal_tiles if tile["row_off"] == row and tile["col_off"] == col)["status"] == "UNCERTAIN"
            )

            roi_rules = rules["homogeneous_roi_selection"]
            rois = _candidate_rois(vv, valid, size=int(roi_rules["candidate_grid_pixels"]), texture_max=float(roi_rules["texture_max"]))
            roi_results = []
            for roi in rois:
                row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
                roi_valid = valid[:, row : row + size, col : col + size]
                stable = temporal_equivalence(
                    vv[:, row : row + size, col : col + size], roi_valid,
                    seed=_seed(freeze_sha, label, row, col, size),
                    block_size=int(rules["temporal_equivalence"]["independent_spatial_block_pixels"]),
                    bootstrap_replicates=int(rules["temporal_equivalence"]["replicates"]),
                    margin=float(rules["temporal_equivalence"]["equivalence_margin_relative_full_span"][1]),
                )
                roi_results.append({**roi, "valid_fraction_per_member": [float(mask.mean()) for mask in roi_valid], "temporal_equivalence": stable, "speckle": _roi_speckle(vv, valid, roi)})

            minimum_member_valid = min(per_member_valid, default=0.0)
            stable_coverage = min(1.0, stable_coverage)
            roi_statuses = [row["temporal_equivalence"]["status"] for row in roi_results]
            roi_pass = len(roi_results) == 3 and all(status == "PASS" for status in roi_statuses)
            roi_uncertain = len(roi_results) == 3 and any(status == "UNCERTAIN" for status in roi_statuses) and not any(status == "FAIL" for status in roi_statuses)
            coverage_status = "PASS" if stable_coverage >= float(rules["q_stage_gates"]["stable_mask_coverage_min"]) else (
                "UNCERTAIN" if stable_coverage + uncertain_tile_coverage >= float(rules["q_stage_gates"]["stable_mask_coverage_min"]) else "FAIL"
            )
            gates = {
                "all_frozen_q_members_present": True,
                "per_member_valid_fraction": {"observed_min": minimum_member_valid, "required_min": float(rules["q_stage_gates"]["per_member_valid_fraction_min"]), "pass": minimum_member_valid >= float(rules["q_stage_gates"]["per_member_valid_fraction_min"])},
                "common_valid_fraction": {"observed": float(common.mean()), "required_min": float(rules["q_stage_gates"]["common_valid_fraction_min"]), "pass": float(common.mean()) >= float(rules["q_stage_gates"]["common_valid_fraction_min"])},
                "registration": {"maximum_translation_pixels": max((row.get("magnitude_pixels", float("inf")) for row in shifts), default=float("inf")), "required_max": float(rules["registration"]["acceptance_pixels"]), "pass": registration_ok},
                "three_stable_homogeneous_rois": {"count": len(roi_results), "temporal_pass_count": sum(status == "PASS" for status in roi_statuses), "temporal_uncertain_count": sum(status == "UNCERTAIN" for status in roi_statuses), "pass": roi_pass, "status": "PASS" if roi_pass else "UNCERTAIN" if roi_uncertain else "FAIL"},
                "stable_mask_coverage": {"observed": stable_coverage, "maximum_if_uncertain_tiles_pass": min(1.0, stable_coverage + uncertain_tile_coverage), "required_min": float(rules["q_stage_gates"]["stable_mask_coverage_min"]), "pass": coverage_status == "PASS", "status": coverage_status},
            }
            gate_statuses = []
            for name, row in gates.items():
                if not isinstance(row, dict):
                    gate_statuses.append("PASS" if bool(row) else "FAIL")
                    continue
                if name == "three_stable_homogeneous_rois" or name == "stable_mask_coverage":
                    gate_statuses.append(row["status"])
                elif name == "registration":
                    gate_statuses.append("PASS" if registration_ok else "UNCERTAIN" if any(item["status"] == "UNCERTAIN" for item in shifts) else "FAIL")
                else:
                    gate_statuses.append("PASS" if row["pass"] else "FAIL")
            gate_statuses.extend(row["status"] for row in shifts if row["status"] == "UNCERTAIN")
            gate_statuses.extend(row["status"] for row in temporal_tiles if row["status"] == "UNCERTAIN")
            q_status = "Q_STAGE_FAIL" if "FAIL" in gate_statuses else "Q_STAGE_UNCERTAIN" if "UNCERTAIN" in gate_statuses else "Q_STAGE_PASS"
            group_result = {
                "label": label,
                "role": group["role"],
                "q_stage_status": q_status,
                "per_member_valid_fraction": per_member_valid,
                "common_valid_fraction": float(common.mean()),
                "registration": shifts,
                "stable_coverage_fraction": stable_coverage,
                "stable_tiles": temporal_tiles,
                "rois": roi_results,
                "q_gates": gates,
                "interpretation": "Q 阶段结果；通过只允许进入独立 A/B 参考评价，不构成完整参考资格或 CPU pilot 授权。",
            }
            groups_results.append(group_result)

    result = {
        "schema_version": "1.0",
        "protocol_id": rules["protocol_id"],
        "rules_sha256": _sha256(rules_path),
        "freeze_sha256": freeze_sha,
        "archive_sha256": _sha256(archive_path),
        "source_manifest_sha256": ingest["archive_sha256"],
        "scope": "Q-only; no A/B/I raster data was read by this analysis",
        "groups": groups_results,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite Q analysis output: {output_path}")
    temp = output_path.with_name(output_path.name + ".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temp.replace(output_path)
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="仅分析 Phase J 冻结 Q 角色窗口")
    parser.add_argument("--archive", default="experiments/phase_j_real_sar_reference_pilot_20261203/q_windows.npz")
    parser.add_argument("--ingest-manifest", default="experiments/phase_j_real_sar_reference_pilot_20261203/q_ingest_manifest_v2.json")
    parser.add_argument("--freeze", default="experiments/phase_j_real_sar_reference_pilot_20261203/group_date_freeze_v2.json")
    parser.add_argument("--rules", default="protocols/mmcanet_phase_j/j3_q_stability_analysis_v1_20261203.json")
    parser.add_argument("--output", default="experiments/phase_j_real_sar_reference_pilot_20261203/q_analysis_v1.json")
    args = parser.parse_args()
    result = analyze_q_archive(
        archive_path=args.archive,
        ingest_manifest_path=args.ingest_manifest,
        freeze_path=args.freeze,
        rules_path=args.rules,
        output_path=args.output,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
