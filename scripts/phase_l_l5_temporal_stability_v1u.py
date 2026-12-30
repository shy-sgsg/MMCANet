"""冻结方案下的 L5 真实 RTC 多时相稳定性探索分析。"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_temporal_stability_exploratory_v1u.json")
ACQUISITION_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t"
)
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_temporal_stability_exploratory_20261218_v1u"
)
WINDOW_SIZE = 256
EPSILON = 1e-12
MIN_PAIR_PIXELS = 1000
NEIGHBORHOOD = 9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _quantiles(values: np.ndarray, prefix: str = "") -> dict[str, float | None]:
    if values.size == 0:
        return {f"{prefix}median": None, f"{prefix}p90": None, f"{prefix}p95": None}
    q = np.quantile(values.astype(np.float64, copy=False), [0.5, 0.9, 0.95])
    return {f"{prefix}median": float(q[0]), f"{prefix}p90": float(q[1]), f"{prefix}p95": float(q[2])}


def _integral(array: np.ndarray) -> np.ndarray:
    return np.pad(np.cumsum(np.cumsum(array, axis=0), axis=1), ((1, 0), (1, 0)))


def _box_sum(integral: np.ndarray, size: int) -> np.ndarray:
    return (
        integral[size:, size:]
        - integral[:-size, size:]
        - integral[size:, :-size]
        + integral[:-size, :-size]
    )


def local_cv_values(values: np.ndarray, valid: np.ndarray, size: int = NEIGHBORHOOD) -> np.ndarray:
    """Return CV for fully valid square neighborhoods; no nodata is filled."""
    if values.shape != valid.shape or values.ndim != 2 or size < 1:
        raise ValueError("values/mask shape or neighborhood size is invalid")
    if values.shape[0] < size or values.shape[1] < size:
        return np.empty(0, dtype=np.float64)
    mask = valid & np.isfinite(values) & (values >= 0)
    x = np.where(mask, values, 0).astype(np.float64, copy=False)
    count = _box_sum(_integral(mask.astype(np.float64)), size)
    sums = _box_sum(_integral(x), size)
    sums2 = _box_sum(_integral(x * x), size)
    full = count == size * size
    mean = sums[full] / (size * size)
    variance = np.maximum(sums2[full] / (size * size) - mean * mean, 0.0)
    eligible = mean > EPSILON
    return np.sqrt(variance[eligible]) / mean[eligible]


def _pearson(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float | None, int, str | None]:
    x = a[mask].astype(np.float64, copy=False)
    y = b[mask].astype(np.float64, copy=False)
    n = int(x.size)
    if n < MIN_PAIR_PIXELS:
        return None, n, "fewer_than_1000_pairwise_valid_pixels"
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        return None, n, "nonfinite_values_after_valid_mask"
    if float(np.std(x)) <= 0 or float(np.std(y)) <= 0:
        return None, n, "constant_spatial_array"
    return float(np.corrcoef(x, y)[0, 1]), n, None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _percentiles(values: np.ndarray) -> dict[str, float | None]:
    if not values.size:
        return {"p05": None, "p50": None, "p95": None}
    p = np.quantile(values.astype(np.float64, copy=False), [0.05, 0.5, 0.95])
    return {"p05": float(p[0]), "p50": float(p[1]), "p95": float(p[2])}


def _make_figures(
    output_dir: Path,
    groups: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
    acquisition_rows: list[dict[str, Any]],
) -> list[Path]:
    figure_paths: list[Path] = []
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    aligned_ids = [g["candidate_id"] for g in groups if g["pixel_grid_aligned_across_vv_vh_and_dates"]]
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    positions = np.arange(len(aligned_ids), dtype=float)
    for offset, band, color, marker in [(-0.14, "vv", "#3569a8", "o"), (0.14, "vh", "#c36a29", "s")]:
        means = []
        for candidate_id in aligned_ids:
            values = [
                float(row["pearson_r"])
                for row in pair_rows
                if row["candidate_id"] == candidate_id and row["band"] == band and row["pearson_r"] is not None
            ]
            means.append(float(np.mean(values)) if values else np.nan)
        ax.scatter(positions + offset, means, color=color, marker=marker, label=band.upper(), zorder=3)
        for x, y in zip(positions + offset, means, strict=True):
            if np.isfinite(y):
                ax.vlines(x, 0, y, color=color, alpha=0.16, linewidth=1)
    ax.set_xticks(positions, aligned_ids, rotation=45, ha="right")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("六个时相对的空间 Pearson r 均值")
    ax.set_title("按对齐地理组汇总的 RTC 时序相关（探索性）")
    ax.axhline(0, color="#777777", linewidth=0.7)
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "仅包含窗口网格对齐的组；相关性混合真实场景变化、残余配准误差和测量变化。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )
    path = output_dir / "temporal_correlation_by_group.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    figure_paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    all_ids = [g["candidate_id"] for g in groups]
    for offset, band, color, marker in [(-0.14, "vv", "#3569a8", "o"), (0.14, "vh", "#c36a29", "s")]:
        values = []
        for candidate_id in all_ids:
            local_values = [
                float(row["local_cv_median"])
                for row in acquisition_rows
                if row["candidate_id"] == candidate_id and row["band"] == band and row["local_cv_median"] is not None
            ]
            values.append(float(np.median(local_values)) if local_values else np.nan)
        ax.scatter(np.arange(len(all_ids), dtype=float) + offset, values, color=color, marker=marker, label=band.upper())
    ax.set_xticks(np.arange(len(all_ids)), all_ids, rotation=45, ha="right")
    ax.set_ylabel("9×9 邻域 CV 中位数")
    ax.set_title("单景窗口内局部异质性（仅描述性）")
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "90 米邻域；同时受斑点、边缘、纹理和地理异质性影响。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )
    path = output_dir / "local_heterogeneity_by_group.png"
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    figure_paths.append(path)
    return figure_paths


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"output directory already exists; refusing overwrite: {OUTPUT_DIR}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    acquisition_protocol = json.loads(Path(protocol["inputs"]["acquisition_protocol"]).read_text(encoding="utf-8"))
    manifest_path = Path(protocol["inputs"]["acquisition_manifest"])
    audit_path = Path(protocol["inputs"]["independent_audit"])
    summary_path = Path(protocol["inputs"]["qualification_summary"])
    if _sha256(Path(protocol["inputs"]["acquisition_protocol"])) != protocol["inputs"]["acquisition_protocol_sha256"]:
        raise ValueError("v1t 冻结协议哈希不一致")
    if protocol["status"] != "FROZEN_BEFORE_TEMPORAL_ANALYSIS_NOT_FORMAL_GATE":
        raise ValueError("v1u 协议不是冻结的探索分析状态")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY" or audit.get("asset_count") != 96:
        raise ValueError("v1t 独立审计未通过")
    if manifest.get("status") != "complete" or manifest.get("protocol_sha256") != _sha256(Path(protocol["inputs"]["acquisition_protocol"])):
        raise ValueError("v1t acquisition manifest 未完成或协议哈希不符")
    if audit.get("manifest_sha256") != _sha256(manifest_path) or audit.get("summary_sha256") != _sha256(summary_path):
        raise ValueError("v1t independent audit 未绑定当前 acquisition manifest/summary")
    if summary.get("status") != "complete" or summary.get("asset_count") != 96 or summary.get("group_count") != 12:
        raise ValueError("v1t summary 不完整")
    if any(manifest.get("scope_flags", {}).get(key) for key in ("sar_test_set_accessed", "training_started", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed")):
        raise ValueError("v1t acquisition 超出冻结的数据角色")

    audit_assets = {item["asset_id"]: item for item in audit["assets"]}
    group_audits = {item["candidate_id"]: item for item in audit["groups"]}
    acquisitions = {item["asset_id"]: item for item in manifest["assets"]}
    if set(audit_assets) != set(acquisitions) or len(audit_assets) != 96:
        raise ValueError("v1t manifest 与 independent audit 资产集合不一致")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    group_rows = []
    acquisition_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    samples: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]] = {}

    for group in acquisition_protocol["groups"]:
        candidate_id = group["candidate_id"]
        group_audit = group_audits[candidate_id]
        group_rows.append(group_audit)
        for item in group["metadata_group"]["items"]:
            date = item["date_utc"]
            for band in ("vv", "vh"):
                asset_id = f"{candidate_id}__{date.replace('-', '')}__{band.upper()}"
                acquisition = acquisitions[asset_id]
                audit_asset = audit_assets[asset_id]
                sample_path = ACQUISITION_DIR / acquisition["sample"]["path"]
                if _sha256(sample_path) != audit_asset["sample_sha256"] or _sha256(sample_path) != acquisition["sample"]["sha256"]:
                    raise ValueError(f"{asset_id} NPZ hash 与审计不符")
                with np.load(sample_path, allow_pickle=False) as archive:
                    values = archive["values"].copy()
                    valid = archive["valid_mask"].astype(bool, copy=True)
                if values.shape != (WINDOW_SIZE, WINDOW_SIZE) or values.dtype != np.float32 or valid.shape != values.shape:
                    raise ValueError(f"{asset_id} shape/dtype 不符")
                if not np.isfinite(values[valid]).all() or (values[valid] < 0).any():
                    raise ValueError(f"{asset_id} 有效像元含非法值")
                samples[asset_id] = (values, valid, acquisition)
                x = values[valid].astype(np.float64)
                local = local_cv_values(values, valid)
                row: dict[str, Any] = {
                    "candidate_id": candidate_id,
                    "date_utc": date,
                    "band": band,
                    "asset_id": asset_id,
                    "aligned_group": bool(group_audit["pixel_grid_aligned_across_vv_vh_and_dates"]),
                    "provisional_landcover_hypothesis": group.get("provisional_landcover_hypothesis"),
                    "worldcover_2021_qualifying_classes_ancillary": ",".join(group.get("worldcover_2021_qualifying_classes", [])),
                    "valid_pixel_count": int(valid.sum()),
                    "valid_fraction": float(valid.mean()),
                    "mean_raw_rtc": float(x.mean()),
                    "median_raw_rtc": float(np.median(x)),
                    "std_raw_rtc": float(x.std()),
                    "p05_raw_rtc": float(np.quantile(x, 0.05)),
                    "p95_raw_rtc": float(np.quantile(x, 0.95)),
                    "local_cv_valid_neighborhood_count": int(local.size),
                }
                row.update(_quantiles(local, "local_cv_"))
                acquisition_rows.append(row)

    for group in acquisition_protocol["groups"]:
        candidate_id = group["candidate_id"]
        aligned = bool(group_audits[candidate_id]["pixel_grid_aligned_across_vv_vh_and_dates"])
        dates = [item["date_utc"] for item in group["metadata_group"]["items"]]
        for band in ("vv", "vh"):
            band_samples = [samples[f"{candidate_id}__{date.replace('-', '')}__{band.upper()}"] for date in dates]
            if not aligned:
                stability_rows.append({
                    "candidate_id": candidate_id,
                    "band": band,
                    "metric": "four_date_stability",
                    "status": "not_computed_unaligned_grid",
                    "valid_pixel_count": None,
                    "median": None,
                    "p90": None,
                    "p95": None,
                    "reason": "frozen v1t rule prohibits pixelwise temporal statistics without identical grid",
                })
                for i in range(len(dates)):
                    for j in range(i + 1, len(dates)):
                        pair_rows.append({
                            "candidate_id": candidate_id,
                            "band": band,
                            "date_a": dates[i],
                            "date_b": dates[j],
                            "status": "not_computed_unaligned_grid",
                            "valid_pixel_count": None,
                            "pearson_r": None,
                            "mean_signed_difference": None,
                            "median_absolute_difference": None,
                            "p95_absolute_difference": None,
                            "rmse": None,
                            "reason": "frozen v1t rule prohibits pixelwise temporal statistics without identical grid",
                        })
                continue

            stack = np.stack([entry[0] for entry in band_samples]).astype(np.float64)
            masks = np.stack([entry[1] for entry in band_samples])
            common = masks.all(axis=0)
            series_mean = stack.mean(axis=0)
            positive = common & (series_mean > EPSILON)
            temporal_cv = stack.std(axis=0, ddof=0)[positive] / series_mean[positive]
            temporal_range = (stack.max(axis=0)[positive] - stack.min(axis=0)[positive]) / series_mean[positive]
            stable = {
                "candidate_id": candidate_id,
                "band": band,
                "metric": "four_date_temporal_cv",
                "status": "computed" if int(positive.sum()) >= MIN_PAIR_PIXELS else "undefined",
                "valid_pixel_count": int(positive.sum()),
                "reason": None if int(positive.sum()) >= MIN_PAIR_PIXELS else "fewer_than_1000_common_pixels_with_positive_mean",
            }
            stable.update(_quantiles(temporal_cv))
            stability_rows.append(stable)
            range_row = {
                "candidate_id": candidate_id,
                "band": band,
                "metric": "four_date_normalized_range",
                "status": "computed" if int(positive.sum()) >= MIN_PAIR_PIXELS else "undefined",
                "valid_pixel_count": int(positive.sum()),
                "reason": None if int(positive.sum()) >= MIN_PAIR_PIXELS else "fewer_than_1000_common_pixels_with_positive_mean",
            }
            range_row.update(_quantiles(temporal_range))
            stability_rows.append(range_row)

            for i in range(len(dates)):
                for j in range(i + 1, len(dates)):
                    a, b = stack[i], stack[j]
                    pair_mask = masks[i] & masks[j]
                    corr, count, reason = _pearson(a, b, pair_mask)
                    diff = b[pair_mask] - a[pair_mask]
                    pair_row = {
                        "candidate_id": candidate_id,
                        "band": band,
                        "date_a": dates[i],
                        "date_b": dates[j],
                        "status": "computed" if reason is None else "undefined",
                        "valid_pixel_count": count,
                        "pearson_r": corr,
                        "mean_signed_difference": float(diff.mean()) if count >= MIN_PAIR_PIXELS else None,
                        "median_absolute_difference": float(np.median(np.abs(diff))) if count >= MIN_PAIR_PIXELS else None,
                        "p95_absolute_difference": float(np.quantile(np.abs(diff), 0.95)) if count >= MIN_PAIR_PIXELS else None,
                        "rmse": float(np.sqrt(np.mean(diff * diff))) if count >= MIN_PAIR_PIXELS else None,
                        "reason": reason,
                    }
                    pair_rows.append(pair_row)

    _write_csv(OUTPUT_DIR / "per_acquisition_statistics.csv", acquisition_rows)
    _write_csv(OUTPUT_DIR / "pairwise_temporal_statistics.csv", pair_rows)
    _write_csv(OUTPUT_DIR / "four_date_stability_statistics.csv", stability_rows)
    figures = _make_figures(OUTPUT_DIR, group_rows, pair_rows, acquisition_rows)

    aligned_count = sum(bool(item["pixel_grid_aligned_across_vv_vh_and_dates"]) for item in group_rows)
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    git_status = subprocess.run(
        ["git", "status", "--short", "--untracked-files=all"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    manifest = {
        "analysis_id": "phase-l-l5-temporal-stability-exploratory-v1u",
        "status": "COMPLETE_EXPLORATORY_NOT_A_FORMAL_GATE",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "acquisition_protocol_sha256": _sha256(Path(protocol["inputs"]["acquisition_protocol"])),
        "acquisition_manifest_sha256": _sha256(manifest_path),
        "independent_audit_sha256": _sha256(audit_path),
        "qualification_summary_sha256": _sha256(summary_path),
        "source_code_sha256": _sha256(Path(__file__)),
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "git_head": git_head,
            "git_dirty": bool(git_status.strip()),
        },
        "asset_count": len(samples),
        "group_count": len(group_rows),
        "pixel_aligned_group_count": aligned_count,
        "unaligned_groups_pixelwise_temporal_metrics_skipped": [
            item["candidate_id"] for item in group_rows if not item["pixel_grid_aligned_across_vv_vh_and_dates"]
        ],
        "sample_hashes": {key: audit_assets[key]["sample_sha256"] for key in sorted(audit_assets)},
        "outputs": {path.name: _sha256(path) for path in [
            OUTPUT_DIR / "per_acquisition_statistics.csv",
            OUTPUT_DIR / "pairwise_temporal_statistics.csv",
            OUTPUT_DIR / "four_date_stability_statistics.csv",
            *figures,
        ]},
        "scope_flags": {
            "training_started": False,
            "test_set_accessed": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
        "interpretation_limits": [
            "Pearson association and four-date temporal variability combine actual scene change, residual registration, acquisition differences and measurement variation.",
            "Nine-by-nine local CV mixes speckle, edges, texture and geophysical heterogeneity; it is not a speckle-only metric.",
            "RTC product values are kept in the provider representation; this analysis does not establish clean-reference restoration accuracy or calibrated physical performance.",
            "The sample is a constrained exploratory window panel and does not qualify all Sentinel-1 RTC uses or a real SAR restoration model.",
        ],
    }
    _write_json(OUTPUT_DIR / "analysis_manifest.json", manifest)
    print(
        f"L5时序探索分析完成：{len(group_rows)}组、{len(samples)}个资产，"
        f"网格对齐{aligned_count}组、跨时相记录{len(pair_rows)}行；结果位于{OUTPUT_DIR.as_posix()}。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
