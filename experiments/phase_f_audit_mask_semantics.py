"""审核冻结AllClear train/development样本的cloud/shadow通道数值语义。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_masks(f2_path: Path, f3_path: Path, output_dir: Path) -> dict:
    from experiments.phase_f_allclear_payload import read_manifest, select_requested_rows

    f3 = json.loads(f3_path.read_text(encoding="utf-8"))
    if f3.get("qualification") != "PASS" or f3.get("受保护载荷访问") is not False:
        raise ValueError("F3全量载荷清单未通过或受保护数据边界不是false")
    f2_rows = read_manifest(f2_path)
    f3_rows = f3.get("样本", [])
    selected = select_requested_rows(f2_rows, [row["sample_id"] for row in f3_rows])
    if len(selected) != 1200 or len(f3_rows) != 1200:
        raise ValueError("冻结train/development样本必须精确覆盖1,200对")
    f3_by_id = {row["sample_id"]: row for row in f3_rows}
    if len(f3_by_id) != 1200 or set(f3_by_id) != {row["sample_id"] for row in selected}:
        raise ValueError("F2与F3样本集合不完全一致")

    from osgeo import gdal

    gdal.UseExceptions()
    records = []
    for row in selected:
        sample = f3_by_id[row["sample_id"]]
        if sample.get("合同状态") != "PASS":
            raise ValueError(f"F3样本栅格合同未通过：{row['sample_id']}")
        mask_path = Path(sample["raster"]["mask"]["path"])
        if not mask_path.is_file() or sha256_file(mask_path) != sample["raster"]["mask"]["sha256"]:
            raise ValueError(f"cloud/shadow COG缺失或SHA256不匹配：{row['sample_id']}")
        dataset = gdal.Open(str(mask_path), gdal.GA_ReadOnly)
        values = dataset.ReadAsArray()
        dataset = None
        if values.shape[0] != 5 or not np.isfinite(values).all():
            raise ValueError(f"cloud/shadow COG通道数或有限性错误：{row['sample_id']}")
        cloud = np.asarray(values[1], dtype=np.float64)
        shadow = np.asarray(values[4], dtype=np.float64)
        if min(cloud.min(), shadow.min()) < 0.0 or max(cloud.max(), shadow.max()) > 1.0:
            raise ValueError(f"官方cloud/shadow通道超出[0,1]：{row['sample_id']}")
        metadata_sum = float(row["cloud_shadow_sum_percentage"])
        channel_mean_sum = float((cloud.mean() + shadow.mean()) * 100.0)
        thresholded_coverage = float(( (cloud > 0.5) | (shadow > 0.5) ).mean() * 100.0)
        any_positive_coverage = float(((cloud > 0.0) | (shadow > 0.0)).mean() * 100.0)
        records.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "source_group_id": row["source_group_id"],
                "roi_id": row["roi_id"],
                "冻结元数据云影和_百分比": metadata_sum,
                "通道2加通道5均值_百分比": channel_mean_sum,
                "元数据与通道均值差_百分点": channel_mean_sum - metadata_sum,
                "通道2分数像元占比_百分比": float(((cloud != 0.0) & (cloud != 1.0)).mean() * 100.0),
                "通道5分数像元占比_百分比": float(((shadow != 0.0) & (shadow != 1.0)).mean() * 100.0),
                "二值阈值大于0.5并集覆盖率_百分比": thresholded_coverage,
                "任意正值并集覆盖率_百分比": any_positive_coverage,
                "阈值二值覆盖率是否不超过10": thresholded_coverage <= 10.0,
                "任意正值覆盖率是否不超过10": any_positive_coverage <= 10.0,
                "mask_path": str(mask_path),
                "mask_sha256": sample["raster"]["mask"]["sha256"],
            }
        )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"拒绝覆盖已有掩膜语义审计产物：{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "掩膜值审计.csv"
    json_path = output_dir / "掩膜值审计.json"
    with csv_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    metadata_diffs = [item["元数据与通道均值差_百分点"] for item in records]
    thresholded = [item["二值阈值大于0.5并集覆盖率_百分比"] for item in records]
    any_positive = [item["任意正值并集覆盖率_百分比"] for item in records]
    summary = {
        "标题": "AllClear cloud/shadow分数像元语义审计",
        "样本数": len(records),
        "角色计数": {
            split: sum(item["split"] == split for item in records)
            for split in ("train", "development")
        },
        "数据边界": {"官方角色": ["train", "development"], "受保护载荷访问": False},
        "冻结样本清单": str(f2_path),
        "冻结样本清单SHA256": sha256_file(f2_path),
        "F3载荷合并清单": str(f3_path),
        "F3载荷合并清单SHA256": sha256_file(f3_path),
        "通道解释": {"第2波段": "binary cloud mask", "第5波段": "binary shadow mask"},
        "执行规则": "对两个[0,1]通道分别以严格>0.5恢复二值标签，再取并集作为云影无效区；恰为0.5时计为有效。",
        "规则出处": [
            "https://streetstyle.cs.cornell.edu/assets/allclear_supp.pdf",
            "https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/dataset.py",
            "https://github.com/Zhou-Hangyu/allclear/blob/main/allclear/benchmark.py",
        ],
        "全量统计": {
            "冻结云影元数据最大值_百分比": max(item["冻结元数据云影和_百分比"] for item in records),
            "通道均值和与元数据最大绝对差_百分点": max(abs(value) for value in metadata_diffs),
            ">0.5二值并集最大覆盖率_百分比": max(thresholded),
            ">0.5二值并集超过10的样本数": sum(value > 10.0 for value in thresholded),
            "任意正值并集最大覆盖率_百分比": max(any_positive),
            "任意正值并集超过10的样本数": sum(value > 10.0 for value in any_positive),
            "有任意分数像元的样本数": sum(
                item["通道2分数像元占比_百分比"] > 0 or item["通道5分数像元占比_百分比"] > 0
                for item in records
            ),
        },
        "决定": "冻结元数据以通道连续均值统计云影覆盖；模型输入和评价所需二值像元标签使用>0.5。未更改F2样本、数据角色、训练或晋级门槛。",
        "逐样本记录": str(csv_path),
        "qualification": "PASS",
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary["逐样本CSV_SHA256"] = sha256_file(csv_path)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="只审计AllClear冻结train/development掩膜")
    parser.add_argument("--f2-manifest", type=Path, required=True)
    parser.add_argument("--f3-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit_masks(args.f2_manifest, args.f3_manifest, args.output_dir)
    except Exception as error:
        print(f"掩膜语义审计失败：{type(error).__name__}: {error}")
        return 2
    stats = result["全量统计"]
    print(
        "掩膜语义审计通过：1,200样本；"
        f">0.5并集最大覆盖率={stats['>0.5二值并集最大覆盖率_百分比']:.5f}%；"
        f">10样本数={stats['>0.5二值并集超过10的样本数']}；"
        f"任意正值覆盖率>10样本数={stats['任意正值并集超过10的样本数']}"
    )
    print(f"审计结果：{args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
