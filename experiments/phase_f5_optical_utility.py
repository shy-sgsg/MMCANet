"""执行F5冻结的AllClear正确配对Optical效用屏幕。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from experiments.phase_f4_train_allclear_model import (
    build_edsr_model,
    build_method_input,
    build_swinir_model,
    load_records,
    metrics_for_prediction,
)
from experiments.phase_f_run_provenance import collect_run_provenance

SEED = 20261130
BOOTSTRAP_SEED = 20261201
BOOTSTRAP_ITERATIONS = 10_000
SCREEN_ROLE = "final_screen_evaluation"
CONDITIONS = ("Bicubic", "M0", "M1", "M2_matched", "M2_permuted", "M2_missing", "M2_shift_horizontal", "M2_shift_vertical")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict], append: bool = False) -> None:
    if not rows:
        return
    existed = path.exists()
    with path.open("a" if append else "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not existed:
            writer.writeheader()
        writer.writerows(rows)


def _validate_checkpoint_selection(checkpoint_path: Path, payload: dict) -> None:
    if checkpoint_path.name != "best.pt":
        raise ValueError("F5只能使用F4按冻结验证规则选出的best.pt")
    if payload.get("epoch") != payload.get("best_epoch"):
        raise ValueError("F5 checkpoint的epoch与best_epoch不一致")


def fixed_group_permutation(source_group_ids: list[str], seed: int = SEED) -> dict[str, str]:
    """按冻结SHA256顺序循环置换来源组，保证无固定点。"""
    groups = list(source_group_ids)
    if len(groups) < 2 or len(groups) != len(set(groups)):
        raise ValueError("Optical置换要求至少两个唯一来源组")
    ordered = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}{group}".encode("utf-8")).hexdigest(),
    )
    return {group: ordered[(index - 1) % len(ordered)] for index, group in enumerate(ordered)}


def shift_zero_lr(values: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
    """在LR网格整数平移并以零填边；4个HR像素等价于2个LR像素。"""
    array = np.asarray(values)
    if array.ndim not in (2, 3):
        raise ValueError("Optical平移输入必须为[H,W]或[C,H,W]")
    height, width = array.shape[-2:]
    if abs(dy) >= height or abs(dx) >= width:
        raise ValueError("Optical平移距离不得达到图像尺寸")
    shifted = np.zeros_like(array)
    source_y0 = max(0, -dy)
    source_y1 = min(height, height - dy)
    source_x0 = max(0, -dx)
    source_x1 = min(width, width - dx)
    target_y0 = max(0, dy)
    target_y1 = min(height, height + dy)
    target_x0 = max(0, dx)
    target_x1 = min(width, width + dx)
    shifted[..., target_y0:target_y1, target_x0:target_x1] = array[
        ..., source_y0:source_y1, source_x0:source_x1
    ]
    return shifted


def bicubic_upsample(sar_lr: torch.Tensor) -> torch.Tensor:
    if sar_lr.ndim != 4 or sar_lr.shape[1] != 2 or not torch.isfinite(sar_lr).all():
        raise ValueError("Bicubic SAR输入必须是有限[B,2,H,W]")
    return torch.nn.functional.interpolate(
        sar_lr,
        size=(sar_lr.shape[-2] * 2, sar_lr.shape[-1] * 2),
        mode="bicubic",
        align_corners=False,
    ).clamp(0.0, 1.0)


def bootstrap_group_summary(
    values: np.ndarray | list[float],
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size == 0 or not np.isfinite(array).all() or iterations < 1:
        raise ValueError("Bootstrap输入必须为非空有限组级数值，且迭代次数为正")
    rng = np.random.default_rng(seed)
    sampled_indices = rng.integers(0, array.size, size=(iterations, array.size))
    bootstrap_means = array[sampled_indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "groups": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "positive_fraction": float(np.mean(array > 0.0)),
        "negative_fraction": float(np.mean(array < 0.0)),
        "q05": float(np.quantile(array, 0.05)),
        "q95": float(np.quantile(array, 0.95)),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "bootstrap_iterations": int(iterations),
        "bootstrap_seed": int(seed),
    }


def _load_and_validate_f4_rows(input_manifest: Path) -> tuple[list[dict], dict]:
    with input_manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    train = [row for row in rows if row["split"] == "train"]
    selection = [row for row in rows if row["split"] == "development" and row["development_role"] == "checkpoint_selection"]
    screen = [row for row in rows if row["split"] == "development" and row["development_role"] == SCREEN_ROLE]
    if (len(train), len(selection), len(screen)) != (1000, 40, 160):
        raise ValueError("F5固定输入必须恰有1,000 train、40 checkpoint-selection和160 screen-evaluation样本")
    groups = {
        "train": {row["source_group_id"] for row in train},
        "selection": {row["source_group_id"] for row in selection},
        "screen": {row["source_group_id"] for row in screen},
    }
    if tuple(map(len, (groups["train"], groups["selection"], groups["screen"]))) != (250, 40, 160):
        raise ValueError("F5固定输入来源组数量与冻结协议不一致")
    if groups["train"] & groups["selection"] or groups["train"] & groups["screen"] or groups["selection"] & groups["screen"]:
        raise ValueError("F5的train、checkpoint-selection和screen-evaluation来源组不互斥")
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("F5固定输入存在重复样本ID")
    return screen, {
        "train_samples": len(train),
        "train_groups": len(groups["train"]),
        "checkpoint_selection_samples": len(selection),
        "checkpoint_selection_groups": len(groups["selection"]),
        "screen_evaluation_samples": len(screen),
        "screen_evaluation_groups": len(groups["screen"]),
        "screen_sample_ids": [row["sample_id"] for row in screen],
        "screen_source_groups": sorted(groups["screen"]),
    }


def _load_checkpoint_model(method: str, checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"{method}最佳checkpoint不存在：{checkpoint_path}")
    train_manifest_path = checkpoint_path.parent.parent / "manifest.json"
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    expected_hash = train_manifest.get("checkpoint_SHA256", {}).get(checkpoint_path.name)
    actual_hash = sha256_file(checkpoint_path)
    if not expected_hash or actual_hash != expected_hash:
        raise ValueError(f"{method} checkpoint与F4训练manifest的SHA256不匹配")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    _validate_checkpoint_selection(checkpoint_path, payload)
    if payload.get("format") != "phase_f_allclear_deterministic_v1" or payload.get("method") != method:
        raise ValueError(f"{method} checkpoint格式或方法标识错误")
    if payload.get("seed") != SEED or train_manifest.get("status") != "complete":
        raise ValueError(f"{method} checkpoint训练状态或seed不符合F4冻结规则")
    if method == "M0":
        model = build_swinir_model()
    elif method == "M1":
        model = build_edsr_model(2)
    elif method == "M2":
        model = build_edsr_model(6)
    else:
        raise ValueError(f"未知方法：{method}")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    return model, {
        "path": str(checkpoint_path),
        "sha256": actual_hash,
        "method": method,
        "epoch": payload["epoch"],
        "best_epoch": payload["best_epoch"],
        "training_run_id": train_manifest.get("run_id"),
        "training_input_manifest_sha256": train_manifest.get("输入清单SHA256"),
        "training_config_sha256": train_manifest.get("配置SHA256"),
        "training_split_manifest_sha256": train_manifest.get("分区清单SHA256"),
    }


def _condition_optical(record: dict, condition: str, group_to_record: dict[str, dict], permutation: dict[str, str]):
    group = record["source_group_id"]
    source_group = group
    if condition == "M2_permuted":
        source_group = permutation[group]
    source = group_to_record[source_group]
    rgb = source["optical_rgb_lr"]
    valid = source["optical_valid_lr"]
    if condition == "M2_missing":
        return np.zeros_like(rgb), np.zeros_like(valid), ""
    if condition == "M2_shift_horizontal":
        return shift_zero_lr(rgb, dx=2), shift_zero_lr(valid, dx=2), group
    if condition == "M2_shift_vertical":
        return shift_zero_lr(rgb, dy=2), shift_zero_lr(valid, dy=2), group
    return rgb, valid, source_group


def _run_condition(
    model: torch.nn.Module | None,
    method: str,
    condition: str,
    records: list[dict],
    group_to_record: dict[str, dict],
    permutation: dict[str, str],
    output_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[list[dict], dict]:
    if model is not None:
        model.eval()
    prediction_dir = output_dir / "predictions" / condition
    prediction_dir.mkdir(parents=True, exist_ok=False)
    metric_rows = []
    inference_started = time.perf_counter()
    image_seconds = []
    with torch.inference_mode():
        for offset in range(0, len(records), batch_size):
            batch = records[offset : offset + batch_size]
            lr_array = np.stack([record["lr"] for record in batch])
            lr = torch.from_numpy(lr_array).to(device)
            optical_rgb = optical_valid = None
            optical_sources = [""] * len(batch)
            if method == "M2":
                condition_pairs = [
                    _condition_optical(record, condition, group_to_record, permutation)
                    for record in batch
                ]
                optical_rgb = torch.from_numpy(np.stack([item[0] for item in condition_pairs])).to(device)
                optical_valid = torch.from_numpy(np.stack([item[1] for item in condition_pairs])).to(device)
                optical_sources = [item[2] for item in condition_pairs]
            model_input = lr if method == "Bicubic" else build_method_input(method, lr, optical_rgb, optical_valid)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            if method == "Bicubic":
                predictions = bicubic_upsample(model_input)
            else:
                predictions = model(model_input)
            torch.cuda.synchronize(device)
            duration = time.perf_counter() - started
            image_seconds.extend([duration / len(batch)] * len(batch))
            prediction_batch = predictions.float().cpu().numpy()
            if not np.isfinite(prediction_batch).all() or prediction_batch.min() < 0.0 or prediction_batch.max() > 1.0:
                raise FloatingPointError(f"{condition}出现非有限或超出[0,1]范围的预测")
            for index, record in enumerate(batch):
                prediction = np.ascontiguousarray(prediction_batch[index], dtype=np.float32)
                prediction_path = prediction_dir / f"{record['sample_id']}.npy"
                with prediction_path.open("xb") as stream:
                    np.save(stream, prediction, allow_pickle=False)
                metrics = metrics_for_prediction(
                    prediction,
                    record["target"],
                    record["lr"],
                    record["valid_hr"],
                )
                if not all(math.isfinite(float(value)) for value in metrics.values()):
                    raise FloatingPointError(f"{condition}逐图指标出现非有限值：{record['sample_id']}")
                metric_rows.append(
                    {
                        "condition": condition,
                        "sample_id": record["sample_id"],
                        "source_group_id": record["source_group_id"],
                        "development_role": SCREEN_ROLE,
                        "optical_source_group_id": optical_sources[index],
                        "inference_seconds": image_seconds[-1],
                        "prediction_path": str(prediction_path),
                        "prediction_sha256": sha256_file(prediction_path),
                        **metrics,
                    }
                )
    return metric_rows, {
        "images": len(metric_rows),
        "source_groups": len({row["source_group_id"] for row in metric_rows}),
        "inference_seconds_total": float(sum(image_seconds)),
        "wall_seconds_total": float(time.perf_counter() - inference_started),
        "mean_seconds_per_image": float(np.mean(image_seconds)),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _group_rows(rows: list[dict]) -> list[dict]:
    by_group: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_group[row["source_group_id"]].append(row)
    result = []
    for group in sorted(by_group):
        samples = by_group[group]
        result.append(
            {
                "source_group_id": group,
                "sample_count": len(samples),
                **{
                    key: float(np.mean([float(row[key]) for row in samples]))
                    for key in samples[0]
                    if key in {
                        "psnr_db",
                        "rmse",
                        "mae",
                        "ssim",
                        "epi_corr",
                        "edge_strength_ratio",
                        "bright_mean_ratio",
                        "bright_mean_absolute_error",
                        "background_mae",
                        "lr_projection_mae",
                        "saturation_fraction",
                    }
                },
            }
        )
    return result


def _paired_differences(group_rows_by_condition: dict[str, list[dict]]) -> tuple[list[dict], dict]:
    indexed = {
        condition: {row["source_group_id"]: row for row in rows}
        for condition, rows in group_rows_by_condition.items()
    }
    group_ids = sorted(indexed["M1"])
    if any(set(rows) != set(group_ids) for rows in indexed.values()):
        raise ValueError("F5条件间来源组集合不完全相同")
    comparisons = {
        "ΔSAR_Matched-M1": ("M2_matched", "M1"),
        "ΔPair_Matched-Permuted": ("M2_matched", "M2_permuted"),
        "ΔMissing_Matched-Missing": ("M2_matched", "M2_missing"),
        "ΔShiftH_Matched-Horizontal": ("M2_matched", "M2_shift_horizontal"),
        "ΔShiftV_Matched-Vertical": ("M2_matched", "M2_shift_vertical"),
    }
    if "M0" in indexed:
        comparisons["ΔM0_SwinIR-M1"] = ("M0", "M1")
    if "Bicubic" in indexed:
        comparisons["ΔBicubic-M1"] = ("Bicubic", "M1")
    metrics = (
        "psnr_db",
        "rmse",
        "mae",
        "ssim",
        "epi_corr",
        "edge_strength_ratio",
        "bright_mean_ratio",
        "bright_mean_absolute_error",
        "background_mae",
        "lr_projection_mae",
        "saturation_fraction",
    )
    difference_rows = []
    summaries = {}
    for comparison, (left, right) in comparisons.items():
        summary = {}
        for metric in metrics:
            values = np.array(
                [indexed[left][group][metric] - indexed[right][group][metric] for group in group_ids],
                dtype=np.float64,
            )
            summary[metric] = bootstrap_group_summary(values)
            for group, value in zip(group_ids, values):
                difference_rows.append(
                    {
                        "comparison": comparison,
                        "source_group_id": group,
                        "metric": metric,
                        "paired_difference": float(value),
                    }
                )
        summaries[comparison] = summary
    return difference_rows, summaries


def evaluate_f5_gate(group_rows_by_condition: dict[str, list[dict]], difference_summaries: dict) -> dict:
    matched = group_rows_by_condition["M2_matched"]
    baseline = group_rows_by_condition["M1"]
    matched_by_group = {row["source_group_id"]: row for row in matched}
    baseline_by_group = {row["source_group_id"]: row for row in baseline}
    delta_sar = np.array(
        [matched_by_group[group]["psnr_db"] - baseline_by_group[group]["psnr_db"] for group in sorted(matched_by_group)],
        dtype=np.float64,
    )
    positive = np.clip(delta_sar, 0.0, None)
    largest_positive_share = float(positive.max() / positive.sum()) if positive.sum() > 0 else 1.0
    dsar = difference_summaries["ΔSAR_Matched-M1"]["psnr_db"]
    dpair = difference_summaries["ΔPair_Matched-Permuted"]["psnr_db"]
    dssim = difference_summaries["ΔSAR_Matched-M1"]["ssim"]
    depi = difference_summaries["ΔSAR_Matched-M1"]["epi_corr"]
    dprojection = difference_summaries["ΔSAR_Matched-M1"]["lr_projection_mae"]
    dsaturation = difference_summaries["ΔSAR_Matched-M1"]["saturation_fraction"]
    mean_m2_edge = float(np.mean([row["edge_strength_ratio"] for row in matched]))
    mean_m1_edge = float(np.mean([row["edge_strength_ratio"] for row in baseline]))
    mean_m2_bright = float(np.mean([row["bright_mean_ratio"] for row in matched]))
    mean_m1_bright = float(np.mean([row["bright_mean_ratio"] for row in baseline]))
    checks = {
        "ΔSAR_mean_ge_0.05dB": dsar["mean"] >= 0.05,
        "ΔSAR_CI95_lower_gt_0": dsar["ci95_lower"] > 0.0,
        "ΔPair_mean_gt_0": dpair["mean"] > 0.0,
        "ΔPair_CI95_lower_gt_0": dpair["ci95_lower"] > 0.0,
        "ΔSAR_positive_groups_ge_50percent": dsar["positive_fraction"] >= 0.50,
        "single_group_positive_gain_share_lt_25percent": largest_positive_share < 0.25,
        "ΔSSIM_mean_ge_minus_0.002": dssim["mean"] >= -0.002,
        "ΔSSIM_CI95_lower_gt_minus_0.005": dssim["ci95_lower"] > -0.005,
        "ΔEPI_mean_ge_minus_0.02": depi["mean"] >= -0.02,
        "edge_strength_relative_drop_le_5percent": mean_m2_edge / max(abs(mean_m1_edge), 1e-12) >= 0.95,
        "bright_top1_percent_retention_ge_0.95": mean_m2_bright / max(abs(mean_m1_bright), 1e-12) >= 0.95,
        "LR_projection_MAE_degradation_le_0.005": dprojection["mean"] <= 0.005,
        "saturation_increase_le_1_percentage_point": dsaturation["mean"] <= 0.01,
    }
    status = "OPTICAL_UTILITY_SCREEN_PASS" if all(checks.values()) else "OPTICAL_UTILITY_NOT_SUPPORTED"
    return {
        "状态": status,
        "门槛逐项": checks,
        "全部通过": all(checks.values()),
        "单组最大正向ΔPSNR占正向增益总量": largest_positive_share,
        "Matched平均edge-strength ratio": mean_m2_edge,
        "M1平均edge-strength ratio": mean_m1_edge,
        "Matched平均top1_percent保持率": mean_m2_bright,
        "M1平均top1_percent保持率": mean_m1_bright,
        "决策边界": "单数据集角色、单seed development screen；不是独立test或跨地理泛化结论",
    }


def run_screen(
    input_manifest: Path,
    checkpoint_m0: Path | None,
    checkpoint_m1: Path,
    checkpoint_m2: Path,
    output_dir: Path,
    batch_size: int = 4,
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("F5冻结屏幕要求CUDA；当前AISAR进程未检测到CUDA")
    if batch_size < 1:
        raise ValueError("batch size必须为正数")
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    run_provenance = collect_run_provenance(Path(__file__))
    screen_rows, split_meta = _load_and_validate_f4_rows(input_manifest)
    records_m1, meta_m1 = load_records(input_manifest, "M1", "development", SCREEN_ROLE)
    records_m2, meta_m2 = load_records(input_manifest, "M2", "development", SCREEN_ROLE)
    records_m0 = None
    meta_m0 = None
    if checkpoint_m0 is not None:
        records_m0, meta_m0 = load_records(input_manifest, "M0", "development", SCREEN_ROLE)
    expected_ids = [row["sample_id"] for row in screen_rows]
    method_records = [(records_m1, meta_m1, "M1"), (records_m2, meta_m2, "M2")]
    if records_m0 is not None:
        method_records.insert(0, (records_m0, meta_m0, "M0"))
    for records, meta, method in method_records:
        if meta["sample_ids"] != expected_ids:
            raise ValueError(f"{method}屏幕样本顺序与F2冻结顺序不一致")
    if len({row["source_group_id"] for row in records_m2}) != 160:
        raise ValueError("F5屏幕不是160个独立source group")

    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "protocol.md").write_bytes(
        (Path(__file__).resolve().parents[1] / "docs/research/PHASE_F5_OPTICAL_UTILITY_PROTOCOL.md").read_bytes()
    )
    group_to_record = {record["source_group_id"]: record for record in records_m2}
    permutation = fixed_group_permutation(sorted(group_to_record))
    if any(group == donor for group, donor in permutation.items()):
        raise ValueError("Optical permutation出现固定点")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    free_before, total_memory = torch.cuda.mem_get_info(device)
    checkpoint_paths = {"M1": checkpoint_m1, "M2": checkpoint_m2}
    if checkpoint_m0 is not None:
        checkpoint_paths["M0"] = checkpoint_m0
    models = {}
    checkpoint_info = {}
    for method, path in checkpoint_paths.items():
        models[method], checkpoint_info[method] = _load_checkpoint_model(method, path, device)
    expected_input_hash = sha256_file(input_manifest)
    if any(
        checkpoint_info[method]["training_input_manifest_sha256"] != expected_input_hash
        for method in checkpoint_info
    ):
        raise ValueError("M0/M1/M2 checkpoint训练输入manifest与F5固定输入不一致")
    if len({checkpoint_info[method]["training_split_manifest_sha256"] for method in checkpoint_info}) != 1:
        raise ValueError("M0/M1/M2 checkpoint训练分区manifest不一致")
    result = {
        "标题": "F5正确配对Optical效用屏幕",
        "状态": "IN_PROGRESS",
        "开始Unix": time.time(),
        "输入清单": str(input_manifest),
        "输入清单SHA256": expected_input_hash,
        "输入分区统计": split_meta,
        "F4模型checkpoint": checkpoint_info,
        "运行代码": run_provenance,
        "seed": SEED,
        "group_bootstrap_seed": BOOTSTRAP_SEED,
        "group_bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "batch_size": batch_size,
        "CUDA": {
            "device": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "memory_total_bytes": int(total_memory),
            "memory_free_before_bytes": int(free_before),
        },
        "Optical置换映射": permutation,
        "屏幕样本数量": len(expected_ids),
        "条件顺序": [condition for condition in CONDITIONS if condition != "M0" or checkpoint_m0 is not None],
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "Optical_confirmation_or_test_accessed": False,
        "预测": {},
        "metrics": {},
    }
    write_json(output_dir / "manifest.json", result)
    all_metric_rows = []
    group_rows_by_condition = {}
    run_started = time.perf_counter()
    try:
        for condition in result["条件顺序"]:
            if condition == "Bicubic":
                model, method, records = None, "Bicubic", records_m1
            elif condition == "M0":
                model, method, records = models["M0"], "M0", records_m0
            elif condition == "M1":
                model, method, records = models["M1"], "M1", records_m1
            else:
                model, method, records = models["M2"], "M2", records_m2
            torch.cuda.reset_peak_memory_stats(device)
            metric_rows, runtime = _run_condition(
                model,
                method,
                condition,
                records,
                group_to_record,
                permutation,
                output_dir,
                device,
                batch_size,
            )
            if [row["sample_id"] for row in metric_rows] != expected_ids:
                raise ValueError(f"{condition}输出文件顺序与冻结清单不一致")
            all_metric_rows.extend(metric_rows)
            group_rows = _group_rows(metric_rows)
            group_rows_by_condition[condition] = group_rows
            result["预测"][condition] = runtime
            result["metrics"][condition] = {
                key: float(np.mean([row[key] for row in group_rows]))
                for key in group_rows[0]
                if key not in {"source_group_id", "sample_count"}
            }
            write_csv(output_dir / "逐图指标.csv", metric_rows, append=bool((output_dir / "逐图指标.csv").exists()))
            write_csv(output_dir / "来源组指标.csv", [dict(condition=condition, **row) for row in group_rows], append=bool((output_dir / "来源组指标.csv").exists()))
            result["已完成条件"] = list(group_rows_by_condition)
            result["累计耗时秒"] = time.perf_counter() - run_started
            write_json(output_dir / "manifest.json", result)
            print(f"F5推理进度：{condition}完成{len(metric_rows)}个样本，耗时{runtime['wall_seconds_total']:.1f}秒。", flush=True)

        differences, summaries = _paired_differences(group_rows_by_condition)
        write_csv(output_dir / "来源组配对差值.csv", differences)
        gate = evaluate_f5_gate(group_rows_by_condition, summaries)
        result.update(
            {
                "状态": gate["状态"],
                "结束Unix": time.time(),
                "总耗时秒": time.perf_counter() - run_started,
                "来源组配对统计": summaries,
                "预注册门槛审查": gate,
                "test_set_accessed": False,
                "test_set_used": False,
            }
        )
        write_json(output_dir / "决策审查.json", gate)
    except Exception as error:
        result.update(
            {
                "状态": "FAILED_OOM" if isinstance(error, torch.cuda.OutOfMemoryError) else "FAILED",
                "错误": f"{type(error).__name__}: {error}",
                "堆栈": traceback.format_exc(),
                "结束Unix": time.time(),
                "总耗时秒": time.perf_counter() - run_started,
            }
        )
        torch.cuda.empty_cache()
        write_json(output_dir / "失败记录.json", {"错误": result["错误"], "堆栈": result["堆栈"]})
    result["峰值分配字节"] = int(torch.cuda.max_memory_allocated(device))
    result["峰值保留字节"] = int(torch.cuda.max_memory_reserved(device))
    result["预测目录字节"] = sum(path.stat().st_size for path in (output_dir / "predictions").rglob("*") if path.is_file())
    result["预测目录SHA256"] = {
        str(path.relative_to(output_dir)): sha256_file(path)
        for path in sorted((output_dir / "predictions").rglob("*.npy"))
    }
    write_json(output_dir / "runtime.json", {
        "状态": result["状态"],
        "总耗时秒": result.get("总耗时秒"),
        "峰值分配字节": result["峰值分配字节"],
        "峰值保留字节": result["峰值保留字节"],
        "预测目录字节": result["预测目录字节"],
        "GPU": result["CUDA"],
    })
    write_json(output_dir / "manifest.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="执行冻结F5正确配对Optical效用屏幕")
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--m0-checkpoint", type=Path, help="可选；M0未能训练时仍可完成M1/M2主效用screen")
    parser.add_argument("--m1-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    try:
        result = run_screen(
            args.input_manifest,
            args.m0_checkpoint,
            args.m1_checkpoint,
            args.m2_checkpoint,
            args.output_dir,
            args.batch_size,
        )
    except Exception as error:
        print(f"F5启动失败：{type(error).__name__}: {error}")
        return 2
    print(f"F5屏幕结束：状态={result['状态']}，条件数={len(result.get('已完成条件', []))}")
    return 0 if result["状态"] == "OPTICAL_UTILITY_SCREEN_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
