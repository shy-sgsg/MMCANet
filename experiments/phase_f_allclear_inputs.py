"""构造AllClear受控SAR超分的固定、可哈希训练与评价输入。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def normalize_allclear_s1(s1: np.ndarray) -> np.ndarray:
    """按AllClear官方默认预处理将VV/VH GRD表示映射至[0,1]。"""
    values = np.asarray(s1, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 2:
        raise ValueError("S1必须为[2,H,W]的VV/VH张量")
    if not np.isfinite(values).all():
        raise ValueError("S1含NaN或Inf")
    values = np.maximum(values, -40.0)
    vv = np.clip(values[0] + 25.0, 0.0, 25.0) / 25.0
    vh = np.clip(values[1] + 32.5, 0.0, 32.5) / 32.5
    result = np.stack((vv, vh), axis=0).astype(np.float32)
    if result.min() < 0.0 or result.max() > 1.0:
        raise ValueError("S1固定归一化结果超出[0,1]")
    return result


def normalize_allclear_s2_rgb(s2: np.ndarray) -> np.ndarray:
    """按官方13波段顺序提取B4/B3/B2并固定缩放至[0,1]。"""
    values = np.asarray(s2, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 13:
        raise ValueError("S2必须为[13,H,W]的官方波段顺序张量")
    if not np.isfinite(values).all():
        raise ValueError("S2含NaN或Inf")
    rgb = np.stack((values[3], values[2], values[1]), axis=0)
    result = (np.clip(rgb, 0.0, 10000.0) / 10000.0).astype(np.float32)
    if result.min() < 0.0 or result.max() > 1.0:
        raise ValueError("S2固定归一化结果超出[0,1]")
    return result


def optical_valid_mask(mask: np.ndarray) -> np.ndarray:
    """从AllClear官方默认第2/5波段恢复二值cloud/shadow标签。"""
    values = np.asarray(mask)
    if values.ndim != 3 or values.shape[0] != 5:
        raise ValueError("cloud/shadow mask必须为[5,H,W]")
    if not np.isfinite(values).all():
        raise ValueError("cloud/shadow mask含NaN或Inf")
    cloud = values[1]
    shadow = values[4]
    if (
        cloud.min() < 0.0
        or cloud.max() > 1.0
        or shadow.min() < 0.0
        or shadow.max() > 1.0
    ):
        raise ValueError("AllClear默认cloud/shadow通道超出[0,1]")
    cloudy_or_shadowed = (cloud > 0.5) | (shadow > 0.5)
    return (~cloudy_or_shadowed).astype(np.float32)


def average_pool_2x(hr: np.ndarray) -> np.ndarray:
    """对[ C,H,W ]应用固定的无重叠2×2算术平均退化。"""
    values = np.asarray(hr, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("固定退化输入必须为[C,H,W]")
    _, height, width = values.shape
    if height % 2 or width % 2:
        raise ValueError("固定×2平均退化要求高宽均为偶数")
    if not np.isfinite(values).all():
        raise ValueError("固定退化输入含NaN或Inf")
    channels = values.shape[0]
    return values.reshape(channels, height // 2, 2, width // 2, 2).mean(axis=(2, 4), dtype=np.float32)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_cog(path: Path) -> np.ndarray:
    from osgeo import gdal

    gdal.UseExceptions()
    dataset = gdal.Open(str(path), gdal.GA_ReadOnly)
    if dataset is None:
        raise ValueError(f"GDAL无法读取栅格：{path}")
    array = dataset.ReadAsArray()
    if array is None:
        raise ValueError(f"GDAL无法读取栅格像元：{path}")
    dataset = None
    if array.ndim == 2:
        array = array[None]
    return np.asarray(array)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def prepare_inputs(
    f3_manifest_path: Path,
    f2_manifest_path: Path,
    output_root: Path,
    evidence_json: Path | None = None,
    evidence_csv: Path | None = None,
) -> dict:
    from experiments.phase_f_allclear_payload import select_requested_rows

    f3 = json.loads(f3_manifest_path.read_text(encoding="utf-8"))
    if f3.get("qualification") != "PASS" or f3.get("受保护载荷访问") is not False:
        raise ValueError("F3载荷清单未通过或缺少受保护数据访问边界")
    with f2_manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        f2_rows = list(csv.DictReader(stream))
    f3_samples = f3.get("样本", [])
    sample_ids = [sample["sample_id"] for sample in f3_samples]
    selected_f2 = select_requested_rows(f2_rows, sample_ids)
    if len(selected_f2) != len(f3_samples):
        raise ValueError("F2与F3样本数不一致")
    f3_by_id = {sample["sample_id"]: sample for sample in f3_samples}
    if set(f3_by_id) != {row["sample_id"] for row in selected_f2}:
        raise ValueError("内部样本映射不一致")
    output_root.mkdir(parents=True, exist_ok=False)
    input_rows = []
    result = {
        "标题": "AllClear固定SAR超分输入",
        "状态": "IN_PROGRESS",
        "F3载荷清单": str(f3_manifest_path),
        "F3载荷清单SHA256": sha256_file(f3_manifest_path),
        "F2冻结清单": str(f2_manifest_path),
        "F2冻结清单SHA256": sha256_file(f2_manifest_path),
        "输出目录": str(output_root),
        "受保护载荷访问": False,
        "输入域": {
            "S1": "AllClear官方default：VV clip(x+25,0,25)/25；VH clip(x+32.5,0,32.5)/32.5；低于-40先截到-40",
            "S2": "官方13波段顺序中的B4/B3/B2；clip(0,10000)/10000",
            "LR": "S1归一化HR上的固定AvgPool2d(2,2)",
            "mask": "AllClear cloud/shadow第2与第5波段，合并为有效率",
        },
        "样本数": len(sample_ids),
        "样本": [],
        "样本错误": [],
    }
    directories = ("sar_hr", "sar_lr", "optical_rgb_hr", "optical_valid_hr", "optical_rgb_lr", "optical_valid_lr")
    for role in ("train", "development"):
        for directory in directories:
            (output_root / role / directory).mkdir(parents=True, exist_ok=True)

    for index, f2_row in enumerate(selected_f2, start=1):
        sample_id = f2_row["sample_id"]
        payload = f3_by_id[sample_id]
        try:
            arrays = {}
            for name in ("sar", "optical", "mask"):
                metadata = payload["raster"][name]
                path = Path(metadata["path"])
                if not path.is_file() or sha256_file(path) != metadata["sha256"]:
                    raise ValueError(f"源COG缺失或SHA256不匹配：{name}")
                arrays[name] = read_cog(path)
            sar_hr = normalize_allclear_s1(arrays["sar"])
            optical_rgb = normalize_allclear_s2_rgb(arrays["optical"])
            valid_hr = optical_valid_mask(arrays["mask"])
            if sar_hr.shape[-2:] != (256, 256) or optical_rgb.shape[-2:] != (256, 256):
                raise ValueError("冻结的_AllClear_样本实际栅格尺寸不是256×256")
            if valid_hr.shape != sar_hr.shape[-2:]:
                raise ValueError("云影掩膜和SAR尺寸不匹配")
            actual_cloud_shadow_pct = float((valid_hr == 0.0).mean() * 100.0)
            metadata_cloud_shadow_pct = float(f2_row["cloud_shadow_sum_percentage"])
            if actual_cloud_shadow_pct > 10.0 + 1e-6:
                raise ValueError("实际二值cloud/shadow mask覆盖率超过10%筛选阈值")
            optical_rgb = optical_rgb * valid_hr[None]
            sar_lr = average_pool_2x(sar_hr)
            optical_rgb_lr = average_pool_2x(optical_rgb)
            optical_valid_lr = average_pool_2x(valid_hr[None])
            derived = {
                "sar_hr": sar_hr,
                "sar_lr": sar_lr,
                "optical_rgb_hr": optical_rgb,
                "optical_valid_hr": valid_hr[None],
                "optical_rgb_lr": optical_rgb_lr,
                "optical_valid_lr": optical_valid_lr,
            }
            derived_hashes = {}
            derived_paths = {}
            for name, value in derived.items():
                if not np.isfinite(value).all() or value.min() < 0.0 or value.max() > 1.0:
                    raise ValueError(f"派生张量越界或含非有限值：{name}")
                destination = output_root / f2_row["split"] / name / f"{sample_id}.npy"
                if destination.exists():
                    raise FileExistsError(f"拒绝覆盖固定输入：{destination}")
                np.save(destination, np.ascontiguousarray(value, dtype=np.float32), allow_pickle=False)
                derived_paths[name] = str(destination)
                derived_hashes[name] = sha256_file(destination)
            raw = {name: payload["raster"][name] for name in ("sar", "optical", "mask")}
            input_rows.append(
                {
                    "sample_id": sample_id,
                    "split": f2_row["split"],
                    "official_role": f2_row["official_role"],
                    "development_role": f2_row["development_role"],
                    "source_group_id": f2_row["source_group_id"],
                    "roi_id": f2_row["roi_id"],
                    "latitude": f2_row["latitude"],
                    "longitude": f2_row["longitude"],
                    "sar_time": f2_row["sar_time"],
                    "optical_time": f2_row["optical_time"],
                    "time_gap_hours": f2_row["time_gap_hours"],
                    "metadata_cloud_shadow_percentage": f2_row["cloud_shadow_sum_percentage"],
                    "actual_binary_cloud_shadow_percentage": actual_cloud_shadow_pct,
                    "cloud_shadow_percentage_difference_pp": actual_cloud_shadow_pct - metadata_cloud_shadow_pct,
                    "crs": raw["sar"]["crs_authority_code"],
                    "geotransform": json.dumps(raw["sar"]["geotransform"], separators=(",", ":")),
                    "sar_path": raw["sar"]["path"],
                    "sar_sha256": raw["sar"]["sha256"],
                    "optical_path": raw["optical"]["path"],
                    "optical_sha256": raw["optical"]["sha256"],
                    "mask_path": raw["mask"]["path"],
                    "mask_sha256": raw["mask"]["sha256"],
                    **{f"{name}_path": path for name, path in derived_paths.items()},
                    **{f"{name}_sha256": value for name, value in derived_hashes.items()},
                }
            )
            result["样本"].append(
                {
                    "sample_id": sample_id,
                    "split": f2_row["split"],
                    "source_group_id": f2_row["source_group_id"],
                    "actual_binary_cloud_shadow_percentage": actual_cloud_shadow_pct,
                    "derived_sha256": derived_hashes,
                }
            )
        except Exception as error:
            result["样本错误"].append({"sample_id": sample_id, "错误": f"{type(error).__name__}: {error}"})
        result["已处理样本数"] = index
        write_json(output_root / "manifest.json", result)
        if result["样本错误"]:
            break

    role_counts = {role: sum(row["split"] == role for row in input_rows) for role in ("train", "development")}
    role_groups = {
        role: len({row["source_group_id"] for row in input_rows if row["split"] == role})
        for role in ("train", "development")
    }
    groups_overlap = bool(
        {row["source_group_id"] for row in input_rows if row["split"] == "train"}
        & {row["source_group_id"] for row in input_rows if row["split"] == "development"}
    )
    exact_counts = role_counts == {"train": 1000, "development": 200} and role_groups == {"train": 250, "development": 200}
    result["train样本数与组数"] = {"样本数": role_counts["train"], "来源组数": role_groups["train"]}
    result["development样本数与组数"] = {"样本数": role_counts["development"], "来源组数": role_groups["development"]}
    result["train_development来源组交集"] = groups_overlap
    result["完整"] = not result["样本错误"] and len(input_rows) == len(selected_f2) and exact_counts and not groups_overlap
    result["状态"] = "PASS" if result["完整"] else "FAIL"
    if result["完整"]:
        csv_path = output_root / "固定输入清单.csv"
        with csv_path.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(input_rows[0]))
            writer.writeheader()
            writer.writerows(input_rows)
        result["固定输入清单"] = str(csv_path)
        result["固定输入清单SHA256"] = sha256_file(csv_path)
        result["CSV行数"] = len(input_rows)
        input_manifest_json = output_root / "input_manifest.json"
        write_json(input_manifest_json, result)
        result["固定输入JSON清单"] = str(input_manifest_json)
        result["固定输入JSON清单SHA256"] = sha256_file(input_manifest_json)
        write_json(output_root / "manifest.json", result)
        if evidence_csv is not None:
            evidence_csv.parent.mkdir(parents=True, exist_ok=True)
            if evidence_csv.exists():
                raise FileExistsError(f"拒绝覆盖固定输入清单副本：{evidence_csv}")
            evidence_csv.write_bytes(csv_path.read_bytes())
        if evidence_json is not None:
            if evidence_json.exists():
                raise FileExistsError(f"拒绝覆盖固定输入证据：{evidence_json}")
            write_json(evidence_json, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="按冻结规则生成AllClear固定SAR/Optical输入")
    parser.add_argument("--f3-manifest", type=Path, required=True)
    parser.add_argument("--f2-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--evidence-json", type=Path)
    parser.add_argument("--evidence-csv", type=Path)
    args = parser.parse_args()
    try:
        result = prepare_inputs(
            args.f3_manifest,
            args.f2_manifest,
            args.output_root,
            args.evidence_json,
            args.evidence_csv,
        )
    except Exception as error:
        print(f"固定输入准备失败：{type(error).__name__}: {error}")
        return 2
    print(f"固定输入准备完成：状态={result['状态']}，成功样本={len(result['样本'])}")
    return 0 if result["状态"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
