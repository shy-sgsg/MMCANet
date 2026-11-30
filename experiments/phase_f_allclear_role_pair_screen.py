"""从AllClear公开元数据构造角色限定的配对候选清单，不读取test或图像载荷。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
COMMON_DIR = ROOT / "experiments/data_audits/allclear_train_val_metadata_20261128_v1"
sys.path.insert(0, str(COMMON_DIR))
from audit_allclear_train_val_metadata import iter_top_level_json_object  # noqa: E402

EXPECTED_ARCHIVE_SHA256 = "7e941a8670b5cb9d7ac8d395521e1c7160838e5705b9751805b126ebcd701a63"
TRAIN_JSON = "metadata/datasets/train_tx12_s2-s1_100pct.json"
DEV_JSON = "metadata/datasets/val_tx12_s2-s1_100pct.json"
TRAIN_LIST = "metadata/rois/train_rois_19k.txt"
DEV_LIST = "metadata/rois/val_rois_1k.txt"
S1_META = "metadata/data/s1_metadata.csv"
S2_META = "metadata/data/s2_metadata.csv"
CLOUD_SHADOW_LIMIT_PCT = 10.0
MAX_PAIR_GAP_HOURS = 48.0
SAMPLES_PER_TRAIN_GROUP = 4
TRAIN_GROUP_TARGET = 250
DEVELOPMENT_GROUP_TARGET = 200
DEVELOPMENT_SELECTION_GROUP_TARGET = 40
SEED = 20261130
MIN_GROUP_CENTER_DISTANCE_M = 8_000.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_role(value: str) -> str | None:
    role = value.strip().lower()
    if role == "train":
        return "train"
    if role in {"val", "validation", "development"}:
        return "development"
    return None


def parse_float(row: dict, key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        return float("nan")
    return float(value)


def read_ids(tar: tarfile.TarFile, member_name: str) -> set[str]:
    member = tar.extractfile(member_name)
    if member is None:
        raise ValueError(f"缺少允许角色清单：{member_name}")
    with io.TextIOWrapper(member, encoding="utf-8") as stream:
        return {line.strip() for line in stream if line.strip()}


def build_role_candidates(tar: tarfile.TarFile, role: str, member_name: str, allowed_ids: set[str]):
    member = tar.extractfile(member_name)
    if member is None:
        raise ValueError(f"缺少{role}任务元数据：{member_name}")
    candidates = {}
    group_locations = {}
    allowed_sample_count = 0
    with io.TextIOWrapper(member, encoding="utf-8") as stream:
        for sample_key, sample in iter_top_level_json_object(stream):
            if not isinstance(sample, dict):
                raise ValueError(f"{role}任务样本不是对象")
            roi = sample.get("roi")
            if not isinstance(roi, list) or len(roi) < 2:
                raise ValueError(f"{role}任务样本缺少ROI元数据")
            roi_id = str(roi[0]).strip()
            if roi_id not in allowed_ids:
                raise ValueError(f"{role}任务JSON出现显式角色清单外ROI：{roi_id}")
            coords = roi[1]
            if not isinstance(coords, list) or len(coords) != 2:
                raise ValueError(f"ROI缺少中心经纬度：{roi_id}")
            group_locations.setdefault(roi_id, (float(coords[0]), float(coords[1])))
            allowed_sample_count += 1
            s2_entries = sample.get("s2_toa", [])
            s1_entries = sample.get("s1", [])
            s1_parsed = [
                (datetime.fromisoformat(str(entry[0])), str(entry[1]))
                for entry in s1_entries
                if isinstance(entry, list) and len(entry) >= 2
            ]
            if not s1_parsed:
                continue
            for entry in s2_entries:
                if not isinstance(entry, list) or len(entry) < 2:
                    continue
                s2_time = datetime.fromisoformat(str(entry[0]))
                s2_path = str(entry[1])
                candidates_s1 = [
                    (abs((s1_time - s2_time).total_seconds()) / 3600.0, s1_time, s1_path)
                    for s1_time, s1_path in s1_parsed
                ]
                gap, s1_time, s1_path = min(candidates_s1, key=lambda item: item[0])
                if gap > MAX_PAIR_GAP_HOURS:
                    continue
                key = (roi_id, s2_path, s1_path)
                value = {
                    "official_role": role,
                    "source_group_id": roi_id,
                    "roi_id": roi_id,
                    "sample_id": hashlib.sha256(f"{roi_id}|{s1_path}|{s2_path}".encode()).hexdigest()[:20],
                    "task_sample_key": sample_key,
                    "sar_path": s1_path,
                    "optical_path": s2_path,
                    "sar_time": s1_time.isoformat(sep=" "),
                    "optical_time": s2_time.isoformat(sep=" "),
                    "time_gap_hours": gap,
                    "latitude": group_locations[roi_id][0],
                    "longitude": group_locations[roi_id][1],
                }
                prior = candidates.get(key)
                if prior is None or gap < prior["time_gap_hours"]:
                    candidates[key] = value
    return candidates, group_locations, allowed_sample_count


def read_role_image_metadata(tar: tarfile.TarFile, member_name: str, role: str, candidate_paths: set[str]) -> dict[str, dict]:
    member = tar.extractfile(member_name)
    if member is None:
        raise ValueError(f"缺少train/development影像元数据：{member_name}")
    result = {}
    with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "split" not in reader.fieldnames or "image_file_path" not in reader.fieldnames:
            raise ValueError(f"影像元数据缺少split或image_file_path：{member_name}")
        for row in reader:
            row_role = normalize_role(row.get("split") or "")
            if row_role != role:
                continue
            path = (row.get("image_file_path") or "").strip()
            if path not in candidate_paths:
                continue
            result[path] = row
    return result


def group_pairs(candidates: dict, s1_meta: dict, s2_meta: dict, role: str):
    eligible_by_group = {}
    exclusions = {"缺影像元数据": 0, "ROI或角色不匹配": 0, "含NaN或掩膜空洞": 0, "非10米或CRS不一致": 0, "光学云影超过阈值": 0}
    for pair in candidates.values():
        sar = s1_meta.get(pair["sar_path"])
        optical = s2_meta.get(pair["optical_path"])
        if sar is None or optical is None:
            exclusions["缺影像元数据"] += 1
            continue
        if sar.get("roi") != pair["roi_id"] or optical.get("roi") != pair["roi_id"] or normalize_role(sar.get("split", "")) != role or normalize_role(optical.get("split", "")) != role:
            exclusions["ROI或角色不匹配"] += 1
            continue
        sar_nan = parse_float(sar, "nan_percentage")
        optical_nan = parse_float(optical, "nan_percentage")
        mask_nan = parse_float(optical, "cld_shdw_nan_percentage")
        if not all(math.isfinite(value) for value in (sar_nan, optical_nan, mask_nan)) or max(sar_nan, optical_nan, mask_nan) > 0.0:
            exclusions["含NaN或掩膜空洞"] += 1
            continue
        sar_res = parse_float(sar, "resolution")
        optical_res = parse_float(optical, "resolution")
        if (
            not math.isfinite(sar_res) or not math.isfinite(optical_res)
            or abs(sar_res - 10.0) > 1e-6 or abs(optical_res - 10.0) > 1e-6
            or (sar.get("crs") or "").strip() != (optical.get("crs") or "").strip()
        ):
            exclusions["非10米或CRS不一致"] += 1
            continue
        cloud = parse_float(optical, "cloud_percentage_30")
        shadow = parse_float(optical, "shadow_percentage_30")
        if not math.isfinite(cloud) or not math.isfinite(shadow) or cloud + shadow > CLOUD_SHADOW_LIMIT_PCT:
            exclusions["光学云影超过阈值"] += 1
            continue
        row = {
            **pair,
            "source_dataset": "AllClear",
            "sensor": "Sentinel-1 GRD VV/VH + Sentinel-2 L1C TOA",
            "sar_representation": "AllClear裁剪并归一化的表示域GRD；数据载荷解码前不视为定标强度",
            "resolution_m": 10.0,
            "crs": (sar.get("crs") or "").strip(),
            "sar_nan_percentage": sar_nan,
            "optical_nan_percentage": optical_nan,
            "optical_cloud_percentage_30": cloud,
            "optical_shadow_percentage_30": shadow,
            "cloud_shadow_sum_percentage": cloud + shadow,
            "optical_cloud_shadow_mask_path": (optical.get("cloud_shadow_file_path") or "").strip(),
        }
        eligible_by_group.setdefault(pair["roi_id"], {})[pair["optical_path"]] = row
    return eligible_by_group, exclusions


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    radius = 6_371_008.8
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(h))


def stable_key(roi_id: str) -> bytes:
    return hashlib.sha256(f"{SEED}|{roi_id}".encode()).digest()


def stratified_groups(eligible: dict[str, dict], locations: dict[str, tuple[float, float]], target: int):
    bins: dict[tuple[int, int], list[str]] = {}
    for roi_id in eligible:
        lat, lon = locations[roi_id]
        cell = (math.floor((lat + 90.0) / 10.0), math.floor((lon + 180.0) / 10.0))
        bins.setdefault(cell, []).append(roi_id)
    for roi_ids in bins.values():
        roi_ids.sort(key=stable_key)
    selected = []
    cells = sorted(bins)
    while len(selected) < target:
        progressed = False
        for cell in cells:
            if bins[cell]:
                selected.append(bins[cell].pop(0))
                progressed = True
                if len(selected) == target:
                    break
        if not progressed:
            break
    return selected


def choose_train_pairs(group_rows: dict[str, dict], count: int) -> list[dict]:
    ordered = sorted(group_rows.values(), key=lambda row: (row["optical_time"], row["sample_id"]))
    if len(ordered) < count:
        return []
    if count == 1:
        positions = [len(ordered) // 2]
    else:
        positions = [round(i * (len(ordered) - 1) / (count - 1)) for i in range(count)]
    chosen = [ordered[index] for index in positions]
    # 至少保证S2 acquisition不同，且同一ROI不重复用同一S1影像。
    if len({row["optical_path"] for row in chosen}) != count or len({row["sar_path"] for row in chosen}) != count:
        unique = []
        seen_s1, seen_s2 = set(), set()
        for row in ordered:
            if row["sar_path"] in seen_s1 or row["optical_path"] in seen_s2:
                continue
            seen_s1.add(row["sar_path"])
            seen_s2.add(row["optical_path"])
            unique.append(row)
        if len(unique) < count:
            return []
        if count == 1:
            positions = [len(unique) // 2]
        else:
            positions = [round(i * (len(unique) - 1) / (count - 1)) for i in range(count)]
        chosen = [unique[index] for index in positions]
    return chosen


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空清单：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(archive_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    if sha256(archive_path) != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("AllClear元数据归档SHA-256与已审计版本不一致")
    output_dir.mkdir(parents=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        train_ids = read_ids(tar, TRAIN_LIST)
        dev_ids = read_ids(tar, DEV_LIST)
        if train_ids & dev_ids:
            raise ValueError("官方train与validation角色清单有交集")
        train_candidates, train_locations, train_samples = build_role_candidates(tar, "train", TRAIN_JSON, train_ids)
        dev_candidates, dev_locations, dev_samples = build_role_candidates(tar, "development", DEV_JSON, dev_ids)
        s1_meta_train = read_role_image_metadata(tar, S1_META, "train", {row["sar_path"] for row in train_candidates.values()})
        s1_meta_dev = read_role_image_metadata(tar, S1_META, "development", {row["sar_path"] for row in dev_candidates.values()})
        s2_meta_train = read_role_image_metadata(tar, S2_META, "train", {row["optical_path"] for row in train_candidates.values()})
        s2_meta_dev = read_role_image_metadata(tar, S2_META, "development", {row["optical_path"] for row in dev_candidates.values()})

    train_eligible, train_exclusions = group_pairs(train_candidates, s1_meta_train, s2_meta_train, "train")
    dev_eligible, dev_exclusions = group_pairs(dev_candidates, s1_meta_dev, s2_meta_dev, "development")
    train_locations = {roi: train_locations[roi] for roi in train_eligible}
    dev_locations = {roi: dev_locations[roi] for roi in dev_eligible}
    train_ready = {
        roi: rows for roi, rows in train_eligible.items()
        if len(choose_train_pairs(rows, SAMPLES_PER_TRAIN_GROUP)) == SAMPLES_PER_TRAIN_GROUP
    }
    dev_ready = {roi: rows for roi, rows in dev_eligible.items() if rows}
    chosen_train_groups = stratified_groups(train_ready, train_locations, TRAIN_GROUP_TARGET)
    chosen_dev_groups = stratified_groups(dev_ready, dev_locations, DEVELOPMENT_GROUP_TARGET)

    manifest_rows = []
    dev_selection_groups = set(sorted(chosen_dev_groups, key=stable_key)[:DEVELOPMENT_SELECTION_GROUP_TARGET])
    for roi_id in chosen_train_groups:
        chosen = choose_train_pairs(train_ready[roi_id], SAMPLES_PER_TRAIN_GROUP)
        if len(chosen) != SAMPLES_PER_TRAIN_GROUP:
            raise ValueError(f"train组无法选出固定{SAMPLES_PER_TRAIN_GROUP}个不重复时相：{roi_id}")
        for row in chosen:
            manifest_rows.append({"split": "train", "development_role": "", **row})
    for roi_id in chosen_dev_groups:
        candidates = sorted(dev_ready[roi_id].values(), key=lambda row: (row["optical_time"], row["sample_id"]))
        chosen = choose_train_pairs({str(index): row for index, row in enumerate(candidates)}, 1)
        if len(chosen) != 1:
            raise ValueError(f"development组没有可选配对：{roi_id}")
        dev_role = "checkpoint_selection" if roi_id in dev_selection_groups else "final_screen_evaluation"
        manifest_rows.append({"split": "development", "development_role": dev_role, **chosen[0]})

    enough = len(chosen_train_groups) == TRAIN_GROUP_TARGET and len(chosen_dev_groups) == DEVELOPMENT_GROUP_TARGET and len(manifest_rows) == TRAIN_GROUP_TARGET * SAMPLES_PER_TRAIN_GROUP + DEVELOPMENT_GROUP_TARGET
    min_cross_distance = None
    if chosen_train_groups and chosen_dev_groups:
        min_cross_distance = min(
            haversine_m(train_locations[train_id], dev_locations[dev_id])
            for train_id in chosen_train_groups
            for dev_id in chosen_dev_groups
        )
    if enough and min_cross_distance is not None and min_cross_distance < MIN_GROUP_CENTER_DISTANCE_M:
        raise ValueError(f"抽样后的train/development ROI中心间距低于{MIN_GROUP_CENTER_DISTANCE_M}米")

    eligible_rows = [row for roi in train_eligible.values() for row in roi.values()]
    eligible_rows.extend(row for roi in dev_eligible.values() for row in roi.values())
    report = {
        "审计标题": "AllClear角色限定的SAR-Optical元数据配对筛查",
        "数据源": "AllClear官方公开元数据；仅train与validation角色",
        "元数据归档SHA256": EXPECTED_ARCHIVE_SHA256,
        "读取的成员": [TRAIN_LIST, DEV_LIST, TRAIN_JSON, DEV_JSON, S1_META, S2_META],
        "未打开test专属清单或JSON": True,
        "test角色行": "共享元数据表仅用于角色过滤；test行除split字段外的值不进入筛选、统计或输出。",
        "未读取任何影像载荷": True,
        "train": {
            "官方ROI数": len(train_ids),
            "任务JSON记录数": train_samples,
            "有48小时内S1-S2候选的来源组数": len({row["roi_id"] for row in train_candidates.values()}),
            "满足质量过滤的配对数": sum(map(len, train_eligible.values())),
            "至少有4个不同S1与不同S2配对的来源组数": len(train_ready),
            "质量过滤排除计数": train_exclusions,
            "选定来源组数": len(chosen_train_groups),
            "选定配对数": sum(1 for row in manifest_rows if row["split"] == "train"),
        },
        "development": {
            "官方ROI数": len(dev_ids),
            "任务JSON记录数": dev_samples,
            "有48小时内S1-S2候选的来源组数": len({row["roi_id"] for row in dev_candidates.values()}),
            "满足质量过滤的配对数": sum(map(len, dev_eligible.values())),
            "至少有1个可用配对的来源组数": len(dev_ready),
            "质量过滤排除计数": dev_exclusions,
            "选定来源组数": len(chosen_dev_groups),
            "checkpoint选择组数": len(dev_selection_groups),
            "最终screen评价组数": len(chosen_dev_groups) - len(dev_selection_groups),
            "选定配对数": sum(1 for row in manifest_rows if row["split"] == "development"),
        },
        "预登记质量门槛": {
            "S1-S2时间差小时": MAX_PAIR_GAP_HOURS,
            "光学cloud_percentage_30加shadow_percentage_30上限": CLOUD_SHADOW_LIMIT_PCT,
            "SAR与光学NaN比例": 0.0,
            "cloud-shadow mask NaN比例": 0.0,
            "S1与S2分辨率米": 10.0,
            "S1与S2 CRS": "相同",
        },
        "预登记选样": {
            "seed": SEED,
            "来源组": "AllClear ROI ID",
            "train目标": f"{TRAIN_GROUP_TARGET}组×每组{SAMPLES_PER_TRAIN_GROUP}个时间配对",
            "development目标": f"{DEVELOPMENT_GROUP_TARGET}组×每组1个配对，其中{DEVELOPMENT_SELECTION_GROUP_TARGET}组仅用于checkpoint选择，余下组只做最终screen评价",
            "空间抽样": "按10°经纬度格分层后轮询；格内按seed+ROI SHA256排序",
            "组内训练时相": "按光学时刻排序，取等距时间分位位置；每组SAR/光学路径均不得重复",
            "组内development时相": "按光学时刻排序取中位候选",
            "train-development最小中心距离米": min_cross_distance,
        },
        "qualification": "CONDITIONAL_PASS" if enough else "BLOCKED_INSUFFICIENT_ROLE_GROUPS",
        "未解决资格项": ["尚未完成实际影像栅格/配准实测", "尚未完成与历史C1训练影像的跨数据集地理交叉核验"],
        "训练与development目标达成": enough,
        "总候选配对数": len(eligible_rows),
    }
    if enough:
        manifest_path = output_dir / "冻结样本清单.csv"
        write_csv(manifest_path, manifest_rows)
        report["冻结样本清单SHA256"] = sha256(manifest_path)
    report_path = output_dir / "筛查摘要.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="AllClear train/development角色限定配对screen")
    parser.add_argument("--archive", type=Path, required=True, help="官方AllClear metadata.tar.gz")
    parser.add_argument("--output-dir", type=Path, required=True, help="唯一输出目录")
    args = parser.parse_args()
    report = run(args.archive, args.output_dir)
    print(
        "AllClear train/development元数据筛查完成："
        f"train可用组{report['train']['至少有4个不同S1与不同S2配对的来源组数']}，"
        f"development可用组{report['development']['至少有1个可用配对的来源组数']}，"
        f"结论{report['qualification']}"
    )


if __name__ == "__main__":
    main()
