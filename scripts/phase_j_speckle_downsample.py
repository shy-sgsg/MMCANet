"""在 Q_STAGE_PASS 的真实 RTC ROI 上描述 2x2 面积平均的统计变化。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def area_average_2x(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] % 2 or x.shape[2] % 2:
        raise ValueError("input must be [T,H,W] with even H/W")
    return x.reshape(x.shape[0], x.shape[1] // 2, 2, x.shape[2] // 2, 2).mean(axis=(2, 4))


def _enl(image: np.ndarray, valid: np.ndarray) -> float:
    x = np.asarray(image, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(x) & (x > 0)
    x = x[mask]
    if x.size < 2 or x.var(ddof=1) <= 0:
        return float("nan")
    return float(x.mean() ** 2 / x.var(ddof=1))


def analyze_downsampled_q(
    *, archive_path: str | Path, ingest_manifest_path: str | Path, q_analysis_path: str | Path,
    output_json: str | Path, output_csv: str | Path,
) -> dict[str, Any]:
    archive_path, ingest_manifest_path, q_analysis_path = map(Path, (archive_path, ingest_manifest_path, q_analysis_path))
    ingest = json.loads(ingest_manifest_path.read_text(encoding="utf-8"))
    analysis = json.loads(q_analysis_path.read_text(encoding="utf-8"))
    if _sha256(archive_path) != ingest.get("archive_sha256"):
        raise ValueError("Q archive SHA-256 does not match acquisition manifest")
    if _sha256(archive_path) != analysis.get("archive_sha256"):
        raise ValueError("Q archive SHA-256 does not match Q analysis")
    rows: list[dict[str, Any]] = []
    with np.load(archive_path, allow_pickle=False) as archive:
        for group in analysis.get("groups", []):
            if group.get("q_stage_status") != "Q_STAGE_PASS":
                continue
            label = group["label"]
            vv = np.asarray(archive[f"{label}_vv"], dtype=np.float64)
            mask = np.asarray(archive[f"{label}_mask"], dtype=np.uint8) == 1
            lr = area_average_2x(vv)
            lr_mask = mask.reshape(mask.shape[0], mask.shape[1] // 2, 2, mask.shape[2] // 2, 2).all(axis=(2, 4))
            stable_tiles = [t for t in group.get("stable_tiles", []) if t.get("status") == "PASS"]
            stable = np.zeros(vv.shape[1:], dtype=bool)
            for tile in stable_tiles:
                r, c, s = int(tile["row_off"]), int(tile["col_off"]), int(tile["size"])
                stable[r:r+s, c:c+s] = True
            for roi in group.get("rois", []):
                row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
                hr_slice = (slice(row, row + size), slice(col, col + size))
                lr_slice = (slice(row // 2, (row + size) // 2), slice(col // 2, (col + size) // 2))
                for index, image in enumerate(vv):
                    hr_valid = mask[index][hr_slice] & stable[hr_slice]
                    lr_valid = lr_mask[index][lr_slice] & stable[hr_slice].reshape(size // 2, 2, size // 2, 2).all(axis=(1, 3))
                    hr_enl = _enl(image[hr_slice], hr_valid)
                    lr_enl = _enl(lr[index][lr_slice], lr_valid)
                    rows.append({
                        "group": label, "q_role": "Q", "roi_level": roi["intensity_level"],
                        "roi_row_hr": row, "roi_col_hr": col, "roi_size_hr": size,
                        "date_index": index, "hr_pixel_count": int(hr_valid.sum()),
                        "lr_pixel_count": int(lr_valid.sum()), "hr_enl": hr_enl,
                        "lr_2x2_area_average_enl": lr_enl,
                        "enl_ratio_lr_to_hr": float(lr_enl / hr_enl) if np.isfinite(hr_enl) and hr_enl > 0 else None,
                    })
    summary = {
        "schema_version": "1.0", "protocol_id": "PHASE-J-J2-RTC-AREA-AVERAGE-DESCRIPTIVE-V1",
        "archive_sha256": _sha256(archive_path), "q_analysis_sha256": _sha256(q_analysis_path),
        "scope": "仅分析 Q_STAGE_PASS 开发组 Q 成员；比较原 RTC VV 与固定 2x2 面积平均；不读取 A/B/I。",
        "downsampler": "无重叠 2x2 线性强度算术平均；LR ROI 为 Q 冻结 HR ROI 的精确二分映射。",
        "rows": rows,
        "summary": {
            "n_roi_dates": len(rows),
            "median_hr_enl": float(np.nanmedian([r["hr_enl"] for r in rows])) if rows else None,
            "median_lr_enl": float(np.nanmedian([r["lr_2x2_area_average_enl"] for r in rows])) if rows else None,
            "median_enl_ratio": float(np.nanmedian([r["enl_ratio_lr_to_hr"] for r in rows if r["enl_ratio_lr_to_hr"] is not None])) if rows else None,
            "interpretation": "低散斑候选 ROI 的描述性空间矩统计；LR 每个 ROI 仅 16x16 像元且 RTC 像元空间相关，不等同于 clean-reference 误差或独立 Gamma 视数。",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    out_json, out_csv = Path(output_json), Path(output_csv)
    for path in (out_json, out_csv):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with out_csv.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["group"])
        writer.writeheader()
        writer.writerows(rows)
    return summary


def main() -> None:
    base = "experiments/phase_j_real_sar_reference_pilot_20261203/"
    parser = argparse.ArgumentParser(description="统计真实 RTC Q 窗口固定 2x2 面积平均后的 ENL 变化")
    parser.add_argument("--archive", default=base + "q_windows_v3.npz")
    parser.add_argument("--ingest-manifest", default=base + "q_ingest_manifest_v3.json")
    parser.add_argument("--q-analysis", default=base + "q_analysis_v3.json")
    parser.add_argument("--output-json", default=base + "speckle_downsample_v3.json")
    parser.add_argument("--output-csv", default=base + "speckle_downsample_v3.csv")
    args = parser.parse_args()
    result = analyze_downsampled_q(archive_path=args.archive, ingest_manifest_path=args.ingest_manifest, q_analysis_path=args.q_analysis, output_json=args.output_json, output_csv=args.output_csv)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
