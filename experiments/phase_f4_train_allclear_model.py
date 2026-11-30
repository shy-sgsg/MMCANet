"""AllClear固定输入上的SAR-only与Optical确定性基线训练/评价。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEED = 20261130
EPOCHS = 30
BATCH_SIZE = 4
LR_CROP_SIZE = 64
LEARNING_RATE = 1e-4
DEVELOPMENT_SELECTION_ROLE = "checkpoint_selection"


def build_edsr_model(
    input_channels: int,
    feature_width: int = 64,
    blocks: int = 16,
) -> nn.Module:
    from experiments.phase_d1_edsr_20261124_v1.edsr_sar import load_published_edsr_class

    if input_channels not in (2, 6):
        raise ValueError("EDSR输入通道只支持SAR-only的2或SAR+Optical的6")
    edsr_class = load_published_edsr_class()

    class AllClearEDSR(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = edsr_class(
                num_in_ch=input_channels,
                num_out_ch=2,
                num_feat=feature_width,
                num_block=blocks,
                upscale=2,
                res_scale=1,
                img_range=1.0,
                rgb_mean=(0.0, 0.0, 0.0),
            )
            self.core.mean = torch.zeros(1, input_channels, 1, 1)
            self.output = nn.Sigmoid()
            self.experiment_config = {
                "架构": "仓库vendored BasicSR EDSR 任务适配",
                "输入通道": input_channels,
                "输出通道": 2,
                "特征宽度": feature_width,
                "残差块数": blocks,
                "放大倍率": 2,
                "输出域": "Sigmoid [0,1]",
            }

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            if value.ndim != 4 or value.shape[1] != input_channels:
                raise ValueError(f"EDSR输入必须为[B,{input_channels},H,W]")
            if not torch.isfinite(value).all():
                raise ValueError("EDSR输入含非有限值")
            features = self.core.conv_first(value * self.core.img_range)
            residual = self.core.conv_after_body(self.core.body(features))
            residual = residual + features
            prediction = self.core.conv_last(self.core.upsample(residual)) / self.core.img_range
            prediction = self.output(prediction)
            expected = (value.shape[0], 2, value.shape[2] * 2, value.shape[3] * 2)
            if tuple(prediction.shape) != expected:
                raise RuntimeError("EDSR输出尺寸不符合固定×2合同")
            return prediction

    return AllClearEDSR()


def initialize_m2_from_m1(m1: nn.Module, m2: nn.Module, sar_channels: int = 2) -> None:
    """复制M1初始化；M2新增的Optical首层权重置零。"""
    source = m1.state_dict()
    destination = m2.state_dict()
    for name, value in destination.items():
        if name not in source:
            raise ValueError(f"M1/M2共享结构缺少权重：{name}")
        source_value = source[name]
        if source_value.shape == value.shape:
            destination[name] = source_value.detach().clone()
        elif name == "core.conv_first.weight" and source_value.ndim == 4 and value.ndim == 4:
            if source_value.shape[0] != value.shape[0] or source_value.shape[1] != sar_channels:
                raise ValueError("M1/M2首层权重形状不符合预期")
            if value.shape[1] <= sar_channels:
                raise ValueError("M2首层未增加Optical输入通道")
            new_value = torch.zeros_like(value)
            new_value[:, :sar_channels] = source_value
            destination[name] = new_value
        else:
            raise ValueError(f"M1/M2共享权重形状不一致：{name}")
    m2.load_state_dict(destination, strict=True)


def build_method_input(
    method: str,
    sar_lr: torch.Tensor,
    optical_rgb_lr: torch.Tensor | None = None,
    optical_valid_lr: torch.Tensor | None = None,
) -> torch.Tensor:
    if method in {"M0", "M1"}:
        return sar_lr
    if method != "M2":
        raise ValueError(f"未知方法：{method}")
    if optical_rgb_lr is None or optical_valid_lr is None:
        raise ValueError("M2需要RGB与Optical有效率输入")
    expected_spatial = sar_lr.shape[-2:]
    if optical_rgb_lr.shape != (sar_lr.shape[0], 3, *expected_spatial):
        raise ValueError("M2 RGB输入尺寸不匹配")
    if optical_valid_lr.shape != (sar_lr.shape[0], 1, *expected_spatial):
        raise ValueError("M2有效率输入尺寸不匹配")
    return torch.cat((sar_lr, optical_rgb_lr, optical_valid_lr), dim=1)


def masked_l1(prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("L1预测与目标必须为相同的[B,C,H,W]")
    if valid_mask.shape != (prediction.shape[0], 1, prediction.shape[2], prediction.shape[3]):
        raise ValueError("L1有效掩膜必须为[B,1,H,W]")
    weight = valid_mask.to(dtype=prediction.dtype)
    denominator = weight.sum() * prediction.shape[1]
    if denominator.item() <= 0:
        raise ValueError("L1有效掩膜没有有效像元")
    return ((prediction - target).abs() * weight).sum() / denominator


def _masked_ssim(prediction: np.ndarray, target: np.ndarray, valid: np.ndarray, data_range: float = 1.0) -> float:
    import cv2

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    mu_x = cv2.GaussianBlur(prediction, (11, 11), 1.5)
    mu_y = cv2.GaussianBlur(target, (11, 11), 1.5)
    mu_x_sq, mu_y_sq, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x_sq = cv2.GaussianBlur(prediction * prediction, (11, 11), 1.5) - mu_x_sq
    sigma_y_sq = cv2.GaussianBlur(target * target, (11, 11), 1.5) - mu_y_sq
    sigma_xy = cv2.GaussianBlur(prediction * target, (11, 11), 1.5) - mu_xy
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    support = cv2.erode(valid.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0
    support[:5] = False
    support[-5:] = False
    support[:, :5] = False
    support[:, -5:] = False
    if not support.any():
        raise ValueError("SSIM共同有效掩膜为空")
    return float(score[support].mean())


def metrics_for_prediction(
    prediction: np.ndarray,
    target: np.ndarray,
    sar_lr: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    from MMCANetV2.phase_c3a_metrics import sobel_magnitude
    from experiments.phase_f_allclear_inputs import average_pool_2x

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    sar_lr = np.asarray(sar_lr, dtype=np.float64)
    valid = np.asarray(valid_mask[0] if valid_mask.ndim == 3 else valid_mask, dtype=bool)
    if prediction.shape != target.shape or prediction.ndim != 3 or prediction.shape[0] != 2:
        raise ValueError("指标预测和目标必须为相同的[2,H,W]")
    if sar_lr.shape != (2, prediction.shape[1] // 2, prediction.shape[2] // 2):
        raise ValueError("指标LR尺寸与HR不符合固定×2关系")
    if valid.shape != prediction.shape[-2:] or not valid.any():
        raise ValueError("指标有效掩膜尺寸无效或为空")
    if not all(np.isfinite(value).all() for value in (prediction, target, sar_lr)):
        raise ValueError("指标输入含NaN或Inf")
    errors = prediction - target
    mse = float(np.mean(errors[:, valid] ** 2))
    mae = float(np.mean(np.abs(errors[:, valid])))
    rmse = math.sqrt(mse)
    psnr = 120.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)
    channel_psnr = []
    ssim_values = []
    epi_values = []
    edge_strength = []
    bright_ratios = []
    bright_absolute_errors = []
    background_mae = []
    saturation = []
    for channel in range(2):
        channel_error = errors[channel, valid]
        channel_mse = float(np.mean(channel_error**2))
        channel_psnr.append(120.0 if channel_mse <= 1e-12 else 10.0 * math.log10(1.0 / channel_mse))
        ssim_values.append(_masked_ssim(prediction[channel], target[channel], valid))
        target_edge = sobel_magnitude(target[channel])
        edge_threshold = float(np.quantile(target_edge[valid], 0.90))
        edge_mask = valid & (target_edge >= edge_threshold)
        pred_edge = sobel_magnitude(prediction[channel])[edge_mask]
        ref_edge = target_edge[edge_mask]
        centered_pred = pred_edge - pred_edge.mean()
        centered_ref = ref_edge - ref_edge.mean()
        denominator = float(np.sqrt(np.sum(centered_pred**2) * np.sum(centered_ref**2)))
        if denominator <= 1e-12:
            raise ValueError("EPI梯度方差为零")
        epi_values.append(float(np.sum(centered_pred * centered_ref) / denominator))
        edge_strength.append(float(pred_edge.mean() / (ref_edge.mean() + 1e-12)))
        values = target[channel][valid]
        high_threshold = float(np.quantile(values, 0.99))
        high_mask = valid & (target[channel] >= high_threshold)
        target_bright_mean = float(target[channel][high_mask].mean())
        prediction_bright_mean = float(prediction[channel][high_mask].mean())
        bright_ratios.append(float(prediction_bright_mean / (target_bright_mean + 1e-12)))
        bright_absolute_errors.append(abs(prediction_bright_mean - target_bright_mean))
        background_threshold = float(np.quantile(values, 0.50))
        background_mask = valid & (target[channel] <= background_threshold)
        background_mae.append(float(np.mean(np.abs(errors[channel][background_mask]))))
        saturation.append(float(np.mean((prediction[channel][valid] <= 1e-5) | (prediction[channel][valid] >= 1.0 - 1e-5))))
    projected = average_pool_2x(prediction.astype(np.float32))
    return {
        "psnr_db": float(psnr),
        "rmse": float(rmse),
        "mae": float(mae),
        "vv_psnr_db": float(channel_psnr[0]),
        "vh_psnr_db": float(channel_psnr[1]),
        "ssim": float(np.mean(ssim_values)),
        "epi_corr": float(np.mean(epi_values)),
        "edge_strength_ratio": float(np.mean(edge_strength)),
        "bright_mean_ratio": float(np.mean(bright_ratios)),
        "bright_mean_absolute_error": float(np.mean(bright_absolute_errors)),
        "background_mae": float(np.mean(background_mae)),
        "lr_projection_mae": float(np.mean(np.abs(projected.astype(np.float64) - sar_lr))),
        "saturation_fraction": float(np.mean(saturation)),
        "valid_pixel_fraction": float(valid.mean()),
    }


def group_balanced_mean(rows: list[dict[str, Any]], metric: str = "psnr_db") -> float:
    by_group: dict[str, list[float]] = {}
    for row in rows:
        by_group.setdefault(row["source_group_id"], []).append(float(row[metric]))
    if not by_group:
        raise ValueError("来源组评价数据为空")
    return float(np.mean([np.mean(values) for values in by_group.values()]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_array(path: Path, expected_hash: str, expected_channels: int) -> np.ndarray:
    if not path.is_file() or _sha256(path) != expected_hash:
        raise ValueError(f"固定输入缺失或SHA256不匹配：{path}")
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 3 or array.shape[0] != expected_channels:
        raise ValueError(f"固定输入类型或通道错误：{path}")
    if not np.isfinite(array).all() or array.min() < 0.0 or array.max() > 1.0:
        raise ValueError(f"固定输入值域错误：{path}")
    return np.ascontiguousarray(array)


def load_records(manifest_path: Path, method: str, role: str, development_role: str | None = None) -> tuple[list[dict], dict]:
    if role not in {"train", "development"} or method not in {"M0", "M1", "M2"}:
        raise ValueError("仅支持F4 train/development与M0/M1/M2")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == role]
    if role == "development" and development_role:
        rows = [row for row in rows if row["development_role"] == development_role]
    if not rows:
        raise ValueError(f"固定输入清单没有所需分区：{role}/{development_role}")
    records = []
    for row in rows:
        target = _load_array(Path(row["sar_hr_path"]), row["sar_hr_sha256"], 2)
        lr = _load_array(Path(row["sar_lr_path"]), row["sar_lr_sha256"], 2)
        valid = _load_array(Path(row["optical_valid_hr_path"]), row["optical_valid_hr_sha256"], 1)
        optical_rgb_lr = None
        optical_valid_lr = None
        if method == "M2":
            optical_rgb_lr = _load_array(Path(row["optical_rgb_lr_path"]), row["optical_rgb_lr_sha256"], 3)
            optical_valid_lr = _load_array(Path(row["optical_valid_lr_path"]), row["optical_valid_lr_sha256"], 1)
        records.append(
            {
                "sample_id": row["sample_id"],
                "source_group_id": row["source_group_id"],
                "split": role,
                "development_role": row.get("development_role", ""),
                "lr": lr,
                "target": target,
                "valid_hr": valid,
                "optical_rgb_lr": optical_rgb_lr,
                "optical_valid_lr": optical_valid_lr,
            }
        )
    return records, {
        "split": role,
        "development_role": development_role,
        "sample_count": len(records),
        "source_group_count": len({row["source_group_id"] for row in records}),
        "sample_ids": [row["sample_id"] for row in records],
        "source_groups": sorted({row["source_group_id"] for row in records}),
    }


def crop_training_record(record: dict, rng: np.random.Generator, crop_size: int = LR_CROP_SIZE) -> dict:
    height, width = record["lr"].shape[-2:]
    if crop_size > min(height, width):
        raise ValueError("LR裁剪大小超过固定样本")
    top = int(rng.integers(0, height - crop_size + 1))
    left = int(rng.integers(0, width - crop_size + 1))
    hr_top, hr_left, hr_size = top * 2, left * 2, crop_size * 2
    result = {
        "lr": record["lr"][:, top : top + crop_size, left : left + crop_size],
        "target": record["target"][:, hr_top : hr_top + hr_size, hr_left : hr_left + hr_size],
        "valid_hr": record["valid_hr"][:, hr_top : hr_top + hr_size, hr_left : hr_left + hr_size],
        "optical_rgb_lr": None,
        "optical_valid_lr": None,
    }
    if record["optical_rgb_lr"] is not None:
        result["optical_rgb_lr"] = record["optical_rgb_lr"][:, top : top + crop_size, left : left + crop_size]
        result["optical_valid_lr"] = record["optical_valid_lr"][:, top : top + crop_size, left : left + crop_size]
    horizontal_flip, vertical_flip, transpose = (bool(rng.integers(2)) for _ in range(3))
    for key in ("lr", "target", "valid_hr", "optical_rgb_lr", "optical_valid_lr"):
        value = result[key]
        if value is None:
            continue
        if horizontal_flip:
            value = value[..., ::-1]
        if vertical_flip:
            value = value[..., ::-1, :]
        if transpose:
            value = value.transpose(0, 2, 1)
        result[key] = np.ascontiguousarray(value)
    return result


def build_swinir_model() -> nn.Module:
    from experiments.published_baselines_sar_only_20261123_v1.train_swinir_sar import load_swinir_class

    swinir_class = load_swinir_class()

    class AllClearSwinIR(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = swinir_class(
                img_size=128,
                patch_size=1,
                in_chans=2,
                embed_dim=60,
                depths=(6,),
                num_heads=(6,),
                window_size=8,
                mlp_ratio=2.0,
                upscale=2,
                img_range=1.0,
                upsampler="pixelshuffledirect",
                resi_connection="1conv",
            )
            self.output = nn.Sigmoid()
            self.experiment_config = {
                "架构": "仓库vendored BasicSR SwinIR 任务适配",
                "输入通道": 2,
                "输出通道": 2,
                "embed_dim": 60,
                "depths": [6],
                "num_heads": [6],
                "window_size": 8,
                "mlp_ratio": 2.0,
                "放大倍率": 2,
                "输出域": "Sigmoid [0,1]",
            }

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            if value.ndim != 4 or value.shape[1] != 2:
                raise ValueError("SwinIR输入必须为[B,2,H,W]")
            if any(size % 8 for size in value.shape[-2:]):
                raise ValueError("SwinIR输入高宽必须被8整除")
            if not torch.isfinite(value).all():
                raise ValueError("SwinIR输入含非有限值")
            prediction = self.output(self.core(value))
            expected = (value.shape[0], 2, value.shape[2] * 2, value.shape[3] * 2)
            if tuple(prediction.shape) != expected:
                raise RuntimeError("SwinIR输出尺寸不符合固定×2合同")
            return prediction

    return AllClearSwinIR()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _git_state() -> dict:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short", "--untracked-files=all"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return {"head": head, "dirty": bool(status), "status_short": status}
    except (OSError, subprocess.CalledProcessError) as error:
        return {"head": None, "dirty": True, "error": str(error)}


def _driver_version() -> str | None:
    try:
        value = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return value.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def _write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def _write_csv(path: Path, rows: list[dict], append: bool = False) -> None:
    if not rows:
        return
    mode = "a" if append else "x"
    existed = path.exists()
    with path.open(mode, encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not existed:
            writer.writeheader()
        writer.writerows(rows)
        stream.flush()


def evaluate_records(model: nn.Module, method: str, records: list[dict], device: torch.device) -> tuple[list[dict], dict]:
    model.eval()
    rows = []
    inference_seconds = []
    with torch.inference_mode():
        for record in records:
            lr = torch.from_numpy(record["lr"][None]).to(device)
            if method == "M2":
                optical_rgb = torch.from_numpy(record["optical_rgb_lr"][None]).to(device)
                optical_valid = torch.from_numpy(record["optical_valid_lr"][None]).to(device)
            else:
                optical_rgb = optical_valid = None
            model_input = build_method_input(method, lr, optical_rgb, optical_valid)
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction_tensor = model(model_input)
            torch.cuda.synchronize(device)
            inference_seconds.append(time.perf_counter() - started)
            prediction = prediction_tensor[0].float().cpu().numpy()
            target = record["target"]
            metrics = metrics_for_prediction(prediction, target, record["lr"], record["valid_hr"])
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"development指标含非有限值：{record['sample_id']}")
            rows.append(
                {
                    "sample_id": record["sample_id"],
                    "source_group_id": record["source_group_id"],
                    "development_role": record.get("development_role", ""),
                    **metrics,
                }
            )
    return rows, {
        "sample_count": len(rows),
        "source_group_count": len({row["source_group_id"] for row in rows}),
        "inference_seconds_total": float(sum(inference_seconds)),
        "inference_seconds_median_per_image": float(np.median(inference_seconds)),
    }


def _checkpoint_payload(model: nn.Module, optimizer, method: str, epoch: int, best_epoch: int, best_score: float, config: dict) -> dict:
    return {
        "format": "phase_f_allclear_deterministic_v1",
        "method": method,
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_development_group_balanced_psnr_db": float(best_score),
        "seed": SEED,
        "config": config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }


def run_training(method: str, input_manifest: Path, output_dir: Path, batch_size: int = BATCH_SIZE, epochs: int = EPOCHS) -> dict:
    if method not in {"M0", "M1", "M2"}:
        raise ValueError("方法必须为M0、M1或M2")
    if not torch.cuda.is_available():
        raise RuntimeError("F4冻结训练要求CUDA；当前AISAR进程未检测到CUDA")
    if batch_size < 1 or epochs < 1:
        raise ValueError("batch size与epoch必须为正数")
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")

    train_records, train_meta = load_records(input_manifest, method, "train")
    selection_records, selection_meta = load_records(
        input_manifest, method, "development", DEVELOPMENT_SELECTION_ROLE
    )
    if train_meta["sample_count"] != 1000 or train_meta["source_group_count"] != 250:
        raise ValueError("F4 train数量或来源组数量与冻结协议不一致")
    if selection_meta["sample_count"] != 40 or selection_meta["source_group_count"] != 40:
        raise ValueError("F4 checkpoint selection数量或来源组数量与冻结协议不一致")
    if set(train_meta["source_groups"]) & set(selection_meta["source_groups"]):
        raise ValueError("F4 train与checkpoint selection来源组有交集")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _seed_everything(SEED)
    if method == "M0":
        model = build_swinir_model()
    elif method == "M1":
        model = build_edsr_model(input_channels=2)
    else:
        torch.manual_seed(SEED)
        m1_initial = build_edsr_model(input_channels=2)
        torch.manual_seed(SEED)
        model = build_edsr_model(input_channels=6)
        initialize_m2_from_m1(m1_initial, model, sar_channels=2)
        del m1_initial
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir()
    config = {
        "method": method,
        "seed": SEED,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr_crop_size": LR_CROP_SIZE,
        "hr_crop_size": LR_CROP_SIZE * 2,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.0,
        "loss": "Optical-valid像素上的共同mask L1",
        "amp": False,
        "scheduler": None,
        "deterministic_algorithms": True,
        "checkpoint_selection": "40个独立development source group的group-balanced PSNR最高；并列取早期epoch",
        "parameter_count": parameter_count,
        "architecture": model.experiment_config,
    }
    config_path = output_dir / "config.json"
    split_path = output_dir / "split_manifest.json"
    _write_json(config_path, config)
    _write_json(split_path, {"train": train_meta, "checkpoint_selection": selection_meta})
    git = _git_state()
    free_before, total_memory = torch.cuda.mem_get_info(device)
    manifest = {
        "标题": "AllClear固定退化确定性模型训练",
        "run_id": output_dir.name,
        "status": "running",
        "method": method,
        "started_unix": time.time(),
        "代码提交": git.get("head"),
        "代码工作区dirty": git.get("dirty"),
        "训练脚本SHA256": _sha256(Path(__file__)),
        "输入清单": str(input_manifest),
        "输入清单SHA256": _sha256(input_manifest),
        "配置SHA256": _sha256(config_path),
        "分区清单": str(split_path),
        "分区清单SHA256": _sha256(split_path),
        "train": train_meta,
        "checkpoint_selection": selection_meta,
        "参数量": parameter_count,
        "环境": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device),
            "driver": _driver_version(),
            "gpu_memory_total_bytes": int(total_memory),
            "gpu_memory_free_before_bytes": int(free_before),
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "PROJ_LIB": __import__("os").environ.get("PROJ_LIB"),
            "PROJ_DATA": __import__("os").environ.get("PROJ_DATA"),
        },
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "optical_confirmation_or_test_accessed": False,
        "cuda_oom": False,
        "command": [sys.executable, *sys.argv],
    }
    _write_json(output_dir / "manifest.json", manifest)
    (output_dir / "command.txt").write_text(" ".join(manifest["command"]) + "\n", encoding="utf-8")
    (output_dir / "protocol.md").write_bytes(
        (PROJECT_ROOT / "docs/research/PHASE_F4_BASELINE_PROTOCOL.md").read_bytes()
    )
    (output_dir / "git_state.txt").write_text(
        f"HEAD：{git.get('head')}\n工作区dirty：{git.get('dirty')}\n\n"
        + git.get("status_short", git.get("error", "")),
        encoding="utf-8",
    )
    (output_dir / "environment.txt").write_text(
        f"Python：{platform.python_version()}\nTorch：{torch.__version__}\n"
        f"CUDA：{torch.version.cuda}\nGPU：{torch.cuda.get_device_name(device)}\n"
        f"启动前显存空闲：{free_before / 2**20:.1f} MiB / {total_memory / 2**20:.1f} MiB\n"
        f"驱动：{manifest['环境']['driver']}\n"
        f"CUBLAS_WORKSPACE_CONFIG：{manifest['环境']['CUBLAS_WORKSPACE_CONFIG']}\n"
        f"PROJ_LIB：{manifest['环境']['PROJ_LIB']}\n",
        encoding="utf-8",
    )
    train_fields = (
        "epoch",
        "train_l1_mean",
        "development_group_balanced_psnr_db",
        "development_sample_mean_psnr_db",
        "updates",
        "epoch_seconds",
        "peak_allocated_mib",
        "peak_reserved_mib",
    )
    best_score = -math.inf
    best_epoch = 0
    total_updates = 0
    started = time.perf_counter()
    try:
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, epochs + 1):
            model.train()
            crop_rng = np.random.default_rng(SEED + epoch)
            order_rng = np.random.default_rng(SEED * 10 + epoch)
            order = order_rng.permutation(len(train_records))
            epoch_loss_sum = 0.0
            samples_seen = 0
            epoch_updates = 0
            epoch_started = time.perf_counter()
            for offset in range(0, len(order), batch_size):
                batch = [train_records[int(index)] for index in order[offset : offset + batch_size]]
                crops = [crop_training_record(record, crop_rng) for record in batch]
                lr_batch = torch.from_numpy(np.stack([item["lr"] for item in crops])).to(device)
                target_batch = torch.from_numpy(np.stack([item["target"] for item in crops])).to(device)
                valid_batch = torch.from_numpy(np.stack([item["valid_hr"] for item in crops])).to(device)
                if method == "M2":
                    rgb_batch = torch.from_numpy(np.stack([item["optical_rgb_lr"] for item in crops])).to(device)
                    valid_lr_batch = torch.from_numpy(np.stack([item["optical_valid_lr"] for item in crops])).to(device)
                else:
                    rgb_batch = valid_lr_batch = None
                model_input = build_method_input(method, lr_batch, rgb_batch, valid_lr_batch)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(model_input)
                loss = masked_l1(prediction, target_batch, valid_batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"第{epoch}轮训练loss非有限")
                loss.backward()
                gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
                if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
                    raise FloatingPointError(f"第{epoch}轮梯度缺失或非有限")
                optimizer.step()
                epoch_loss_sum += float(loss.detach()) * len(batch)
                samples_seen += len(batch)
                epoch_updates += 1
                total_updates += 1

            selection_rows, inference = evaluate_records(model, method, selection_records, device)
            selection_score = group_balanced_mean(selection_rows)
            if selection_score > best_score:
                best_score = selection_score
                best_epoch = epoch
            epoch_seconds = time.perf_counter() - epoch_started
            row = {
                "epoch": epoch,
                "train_l1_mean": epoch_loss_sum / max(samples_seen, 1),
                "development_group_balanced_psnr_db": selection_score,
                "development_sample_mean_psnr_db": float(np.mean([item["psnr_db"] for item in selection_rows])),
                "updates": epoch_updates,
                "epoch_seconds": epoch_seconds,
                "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
            }
            _write_csv(output_dir / "train_log.csv", [row], append=(epoch > 1))
            for item in selection_rows:
                _write_csv(output_dir / "selection_per_image_metrics.csv", [dict(epoch=epoch, **item)], append=(epoch > 1 or item != selection_rows[0]))
            checkpoint = _checkpoint_payload(model, optimizer, method, epoch, best_epoch, best_score, config)
            torch.save(checkpoint, checkpoint_dir / f"epoch_{epoch:03d}.pt")
            torch.save(checkpoint, checkpoint_dir / "last.pt")
            if best_epoch == epoch:
                torch.save(checkpoint, checkpoint_dir / "best.pt")
            manifest.update(
                {
                    "completed_epochs": epoch,
                    "total_updates": total_updates,
                    "best_epoch": best_epoch,
                    "best_development_group_balanced_psnr_db": best_score,
                    "last_epoch_seconds": epoch_seconds,
                    "total_runtime_seconds": time.perf_counter() - started,
                    "selection_inference": inference,
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                }
            )
            _write_json(output_dir / "manifest.json", manifest)
            print(
                f"{method}训练进度：第{epoch}/{epochs}轮，train L1={row['train_l1_mean']:.6f}，"
                f"40组development PSNR={selection_score:.4f} dB，峰值显存={row['peak_allocated_mib']:.1f} MiB",
                flush=True,
            )
        manifest["status"] = "complete"
    except torch.cuda.OutOfMemoryError as error:
        manifest.update(
            {
                "status": "failed_oom",
                "cuda_oom": True,
                "error": f"{type(error).__name__}: {error}",
                "completed_epochs": manifest.get("completed_epochs", 0),
                "total_runtime_seconds": time.perf_counter() - started,
            }
        )
        torch.cuda.empty_cache()
        _write_json(output_dir / "失败记录.json", {"错误": traceback.format_exc(), "完成轮数": manifest["completed_epochs"]})
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
                "completed_epochs": manifest.get("completed_epochs", 0),
                "total_runtime_seconds": time.perf_counter() - started,
            }
        )
        _write_json(output_dir / "失败记录.json", {"错误": traceback.format_exc(), "完成轮数": manifest["completed_epochs"]})
    manifest["ended_unix"] = time.time()
    manifest["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    manifest["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    manifest["checkpoint_SHA256"] = {
        path.name: _sha256(path)
        for path in sorted(checkpoint_dir.glob("*.pt"))
        if path.is_file()
    }
    _write_json(
        output_dir / "runtime.json",
        {
            "状态": manifest["status"],
            "开始时间Unix": manifest["started_unix"],
            "结束时间Unix": manifest["ended_unix"],
            "总耗时秒": manifest.get("total_runtime_seconds"),
            "完成轮数": manifest.get("completed_epochs", 0),
            "更新步数": manifest.get("total_updates", 0),
            "GPU": manifest["环境"]["gpu"],
            "总显存字节": manifest["环境"]["gpu_memory_total_bytes"],
            "启动前空闲显存字节": manifest["环境"]["gpu_memory_free_before_bytes"],
            "峰值分配字节": manifest["peak_allocated_bytes"],
            "峰值保留字节": manifest["peak_reserved_bytes"],
            "cuda_oom": manifest["cuda_oom"],
        },
    )
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="训练AllClear SAR-only/Optical确定性基线")
    parser.add_argument("--method", choices=("M0", "M1", "M2"), required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    try:
        result = run_training(args.method, args.input_manifest, args.output_dir, args.batch_size, args.epochs)
    except Exception as error:
        print(f"训练启动失败：{type(error).__name__}: {error}")
        return 2
    print(f"训练结束：方法={args.method}，状态={result['status']}，轮数={result.get('completed_epochs', 0)}")
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
