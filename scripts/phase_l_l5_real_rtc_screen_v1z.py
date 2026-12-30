"""Phase L5真实RTC探索screen：固定目标构造、训练、checkpoint与noisy-target评价。"""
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
from contextlib import nullcontext
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from scripts.phase_l_l5_train_scale_calibration_v1y import (
    ACQUISITION_DIR,
    select_training_assets,
    sha256,
)
from scripts.phase_l_l5_train_scale_calibration_v1y import _load_pixel_array as _load_calibration_pixel
from scripts.phase_l_l5_train_scale_calibration_v1y import _assert_no_forbidden_flags
from scripts.phase_l_l5_train_scale_calibration_v1y import PROTOCOL_PATH as SCALE_PROTOCOL_PATH
from scripts.phase_l_l5_train_scale_calibration_v1y import OUTPUT_DIR as SCALE_OUTPUT_DIR
from scripts.phase_l_models import build_dn_sr_stages, build_phase_l_model
from scripts.phase_l_supervision import reliability_reference_weights


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_real_rtc_screen_v1z.json")
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_real_rtc_screen_20261218_v1z"
)
METHOD_ORDER = ("edsr_m1", "edsr_m3_equal", "edsr_rrns", "dn_sr_m1")
BANDS = ("vv", "vh")
UPDATES = 5000
BATCH_SIZE = 64
PATCH_LR = 64
PATCH_HR = 128
CHECKPOINT_EVERY = 500
LOG_EVERY = 100
SEED = 20261221
LEARNING_RATE = 3e-4
AMP_INIT_SCALE = 4096.0
AMP_GROWTH_INTERVAL = 1_000_000


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期JSON object：{path}")
    return value


def block_mean_2x(values: np.ndarray) -> np.ndarray:
    """在原始线性强度域对齐2×2非重叠块求平均。"""
    array = np.asarray(values)
    if array.dtype != np.float32 or array.ndim != 2 or min(array.shape) < 2:
        raise ValueError("block_mean_2x要求二维float32图像")
    if array.shape[0] % 2 or array.shape[1] % 2:
        raise ValueError("block_mean_2x输入尺寸必须为偶数")
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError("RTC输入必须有限且非负")
    height, width = array.shape
    blocks = array.reshape(height // 2, 2, width // 2, 2).astype(np.float64)
    return blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def nearest_reference_index(dates: list[str], anchor_index: int) -> int:
    if len(dates) != 4 or not 0 <= anchor_index < len(dates):
        raise ValueError("需要4个有序时相和有效anchor索引")
    parsed = [date.fromisoformat(item) for item in dates]
    candidates = [i for i in range(len(dates)) if i != anchor_index]
    return min(candidates, key=lambda i: (abs((parsed[i] - parsed[anchor_index]).days), parsed[i]))


def build_anchor_targets(
    four_dates_linear: np.ndarray,
    dates: list[str],
    anchor_index: int,
    *,
    scale: float,
    temperature: float = 1.0,
    epsilon: float = 1e-4,
) -> dict[str, np.ndarray]:
    """构建一个anchor的LR输入、M1/M3/RRNS HR目标及DN阶段1的LR目标。"""
    stack = np.asarray(four_dates_linear)
    if stack.dtype != np.float32 or stack.shape != (4, 256, 256):
        raise ValueError("four_dates_linear必须为4×256×256 float32")
    if not np.isfinite(stack).all() or (stack < 0).any():
        raise ValueError("RTC时相必须有限且非负")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("固定极化尺度必须为正有限值")
    if len(set(dates)) != 4 or dates != sorted(dates):
        raise ValueError("dates必须为4个唯一且按时间排序的日期")
    refs = np.delete(stack, anchor_index, axis=0).astype(np.float64) / float(scale)
    m1_index = nearest_reference_index(dates, anchor_index)
    m1 = (stack[m1_index].astype(np.float64) / float(scale)).astype(np.float32)
    m3 = refs.mean(axis=0, dtype=np.float64).astype(np.float32)
    reference_tensor = torch.from_numpy(refs.astype(np.float32, copy=False))[None, :, None]
    weights = reliability_reference_weights(
        reference_tensor,
        temperature=temperature,
        epsilon=epsilon,
    )
    rrns = (
        reference_tensor.float() * weights.float()
    ).sum(dim=1)[0, 0].cpu().numpy().astype(np.float32)
    anchor_scaled = (stack[anchor_index].astype(np.float64) / float(scale)).astype(np.float32)
    return {
        "input_lr": block_mean_2x(anchor_scaled),
        "target_m1_hr": m1,
        "target_m1_lr": block_mean_2x(m1),
        "target_m3_hr": m3,
        "target_rrns_hr": rrns,
    }


def lee_filter_2d(values: np.ndarray, *, window_size: int = 7, looks: float = 4.0, epsilon: float = 1e-12) -> np.ndarray:
    """固定looks参数的Lee-style LR滤波；参数是工程baseline，不是RTC实测looks。"""
    array = np.asarray(values)
    if array.dtype != np.float32 or array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Lee输入必须是二维finite float32数组")
    if (array < 0).any() or window_size < 1 or window_size % 2 != 1:
        raise ValueError("Lee输入非负且窗口必须为正奇数")
    if not math.isfinite(looks) or looks <= 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("looks与epsilon必须为正有限数")
    radius = window_size // 2
    padded = np.pad(array.astype(np.float64), radius, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (window_size, window_size))
    local_mean = windows.mean(axis=(-2, -1), dtype=np.float64)
    local_second = np.square(windows).mean(axis=(-2, -1), dtype=np.float64)
    local_variance = np.maximum(local_second - np.square(local_mean), 0.0)
    noise_variance = np.square(local_mean) / float(looks)
    gain = np.maximum(0.0, 1.0 - noise_variance / (local_variance + epsilon))
    output = local_mean + gain * (array.astype(np.float64) - local_mean)
    return output.astype(np.float32)


def bicubic_2x(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype != np.float32 or array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("bicubic输入必须是二维finite float32数组")
    with torch.inference_mode():
        tensor = torch.from_numpy(array.copy())[None, None]
        output = F.interpolate(tensor, scale_factor=2, mode="bicubic", align_corners=False)
    return output[0, 0].numpy().astype(np.float32)


def _sobel_magnitude(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    padded = np.pad(array, 1, mode="reflect")
    gx = (
        padded[:-2, 2:] + 2.0 * padded[1:-1, 2:] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[1:-1, :-2] - padded[2:, :-2]
    ) / 8.0
    gy = (
        padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
        - padded[:-2, :-2] - 2.0 * padded[:-2, 1:-1] - padded[:-2, 2:]
    ) / 8.0
    return np.hypot(gx, gy)


def evaluate_noisy_target(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    bright_thresholds_scaled: dict[str, float],
) -> dict[str, Any]:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(target, dtype=np.float64)
    if pred.ndim != 2 or pred.shape != ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
        raise ValueError("prediction与pseudo-target必须是shape相同的finite二维数组")
    error = pred - ref
    target_mean = float(ref.mean())
    bias = float(error.mean())
    result: dict[str, Any] = {
        "pixel_count": int(ref.size),
        "rmse_scaled": float(np.sqrt(np.mean(np.square(error)))),
        "mae_scaled": float(np.mean(np.abs(error))),
        "signed_mean_bias_scaled": bias,
        "bias_over_target_mean": bias / target_mean if abs(target_mean) > 1e-12 else None,
        "sobel_gradient_magnitude_mae_scaled": float(np.mean(np.abs(_sobel_magnitude(pred) - _sobel_magnitude(ref)))),
        "negative_prediction_fraction": float(np.mean(pred < 0.0)),
    }
    for label, threshold in bright_thresholds_scaled.items():
        mask = ref >= float(threshold)
        count = int(mask.sum())
        suffix = label.lower()
        result[f"{suffix}_support_count"] = count
        if count:
            selected_error = error[mask]
            result[f"{suffix}_absolute_mean_bias_scaled"] = float(abs(selected_error.mean()))
            result[f"{suffix}_pixel_mae_scaled"] = float(np.mean(np.abs(selected_error)))
        else:
            result[f"{suffix}_absolute_mean_bias_scaled"] = None
            result[f"{suffix}_pixel_mae_scaled"] = None
    return result


def _verify_frozen_inputs(protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    evidence = protocol["evidence_inputs"]
    paths = {
        "acquisition_protocol": Path(evidence["acquisition_protocol"]),
        "acquisition_manifest": Path(evidence["acquisition_manifest"]),
        "independent_asset_audit": Path(evidence["independent_asset_audit"]),
        "role_protocol": Path(evidence["role_protocol"]),
        "role_manifest": Path(evidence["role_manifest"]),
        "scale_protocol": Path(evidence["scale_protocol"]),
        "scale_calibration_manifest": Path(evidence["scale_calibration_manifest"]),
    }
    for key, path in paths.items():
        if sha256(path) != evidence[f"{key}_sha256"]:
            raise ValueError(f"冻结输入SHA256不符：{key}")
    return (
        _read_json(paths["acquisition_manifest"]),
        _read_json(paths["independent_asset_audit"]),
        _read_json(paths["role_manifest"]),
        _read_json(paths["scale_calibration_manifest"]),
        _read_json(paths["acquisition_protocol"]),
    )


def _load_role_assets(
    protocol: dict[str, Any],
    role_manifest: dict[str, Any],
    acquisition: dict[str, Any],
    audit: dict[str, Any],
    band: str,
    role: str,
) -> list[dict[str, Any]]:
    if role not in {"exploratory_train", "exploratory_development"} or band not in BANDS:
        raise ValueError("L5 RTC loader只允许冻结的train/development角色与VV/VH")
    groups = [g for g in role_manifest["groups"] if g["role"] == role]
    allowed_groups = set(protocol["scope_and_claims"]["train_groups" if role == "exploratory_train" else "development_groups"])
    if {g["candidate_id"] for g in groups} != allowed_groups:
        raise ValueError(f"{role}地理组与v1z协议不一致")
    group_rows = []
    acquisition_assets = {a["asset_id"]: a for a in acquisition["assets"]}
    audit_assets = {a["asset_id"]: a for a in audit["assets"]}
    for group in sorted(groups, key=lambda item: item["candidate_id"]):
        for role_asset in sorted(group["assets"], key=lambda item: (item["date_utc"], item["band"])):
            if role_asset["band"] != band:
                continue
            asset = acquisition_assets.get(role_asset["asset_id"])
            audited = audit_assets.get(role_asset["asset_id"])
            if asset is None or audited is None:
                raise ValueError(f"RTC资产未在冻结采集清单与独立审计中：{role_asset['asset_id']}")
            if (
                asset.get("candidate_id") != group["candidate_id"]
                or asset.get("date_utc") != role_asset["date_utc"]
                or asset.get("band") != band
                or asset.get("sample", {}).get("sha256") != role_asset["sample_sha256"]
                or audited.get("sample_sha256") != role_asset["sample_sha256"]
            ):
                raise ValueError(f"RTC资产角色/日期/极化/hash不一致：{role_asset['asset_id']}")
            values, valid, path = _load_calibration_pixel(asset, ACQUISITION_DIR)
            if not valid.all() or values.shape != (256, 256) or values.dtype != np.float32:
                raise ValueError(f"RTC有效mask/shape/dtype不符合v1t资格：{role_asset['asset_id']}")
            group_rows.append({
                "candidate_id": group["candidate_id"],
                "date_utc": role_asset["date_utc"],
                "band": band,
                "asset_id": role_asset["asset_id"],
                "sample_sha256": sha256(path),
                "values": values,
            })
    expected_count = len(allowed_groups) * 4
    if len(group_rows) != expected_count:
        raise ValueError(f"{role}/{band}应包含{expected_count}个资产，实为{len(group_rows)}")
    return group_rows


def _make_anchors(rows: list[dict[str, Any]], *, scale: float) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["candidate_id"], []).append(row)
    anchors: list[dict[str, Any]] = []
    for group_id in sorted(groups):
        ordered = sorted(groups[group_id], key=lambda item: item["date_utc"])
        dates = [item["date_utc"] for item in ordered]
        if len(set(dates)) != 4:
            raise ValueError(f"{group_id}必须有4个不同日期")
        stack = np.stack([item["values"] for item in ordered]).astype(np.float32, copy=False)
        for index, row in enumerate(ordered):
            targets = build_anchor_targets(stack, dates, index, scale=scale)
            anchors.append({
                "candidate_id": group_id,
                "date_utc": row["date_utc"],
                "asset_id": row["asset_id"],
                "input_hr": (stack[index].astype(np.float64) / float(scale)).astype(np.float32),
                "input_lr": targets["input_lr"],
                "target_m1_hr": targets["target_m1_hr"],
                "target_m1_lr": targets["target_m1_lr"],
                "target_m3_hr": targets["target_m3_hr"],
                "target_rrns_hr": targets["target_rrns_hr"],
            })
    return anchors


def _training_batch(
    anchors: list[dict[str, Any]],
    *,
    target_kind: str,
    stage: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if len(anchors) != 32:
        raise ValueError("每极化训练batch schedule需要8组×4日期共32个anchor")
    if target_kind not in {"m1", "m3", "rrns"} or stage not in {"edsr", "dn_stage1", "dn_stage2"}:
        raise ValueError("未知训练目标或阶段")
    order = np.repeat(np.arange(len(anchors)), 2)
    rng.shuffle(order)
    x = np.empty((BATCH_SIZE, 1, PATCH_LR, PATCH_LR), dtype=np.float32)
    target_size = PATCH_LR if stage == "dn_stage1" else PATCH_HR
    y = np.empty((BATCH_SIZE, 1, target_size, target_size), dtype=np.float32)
    target_key = "target_m1_lr" if stage == "dn_stage1" else f"target_{target_kind}_hr"
    for batch_index, anchor_index in enumerate(order):
        top_y = int(rng.integers(0, 65)) * 2
        top_x = int(rng.integers(0, 65)) * 2
        if stage == "dn_stage1":
            lr_y, lr_x = top_y // 2, top_x // 2
            source_patch = anchors[anchor_index]["input_lr"][lr_y:lr_y + PATCH_LR, lr_x:lr_x + PATCH_LR]
            target_patch = anchors[anchor_index][target_key][lr_y:lr_y + PATCH_LR, lr_x:lr_x + PATCH_LR]
        else:
            source_patch = anchors[anchor_index]["input_lr"][top_y // 2:top_y // 2 + PATCH_LR, top_x // 2:top_x // 2 + PATCH_LR]
            target_patch = anchors[anchor_index][target_key][top_y:top_y + PATCH_HR, top_x:top_x + PATCH_HR]
        if source_patch.shape != (PATCH_LR, PATCH_LR) or target_patch.shape != (target_size, target_size):
            raise ValueError("随机crop超出固定RTC窗口")
        x[batch_index, 0] = source_patch
        y[batch_index, 0] = target_patch
    return x, y


def _environment(device: torch.device) -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
    }
    if device.type == "cuda":
        record.update({
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory),
        })
    try:
        root = Path(__file__).resolve().parents[1]
        record["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=root, check=True, capture_output=True, text=True,
        ).stdout
        record["git_dirty"] = bool(status)
        record["git_dirty_entries"] = len(status.splitlines())
    except (OSError, subprocess.CalledProcessError):
        record.update({"git_commit": None, "git_dirty": None, "git_dirty_entries": None})
    return record


def training_update(
    model: torch.nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    denoiser: torch.nn.Module | None = None,
) -> dict[str, float]:
    """执行一次真实训练更新并在优化器写入前检查loss与全部梯度。"""
    model.train()
    if denoiser is not None:
        denoiser.eval()
    optimizer.zero_grad(set_to_none=True)
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        if amp_enabled else nullcontext()
    )
    with autocast_context:
        model_input = x
        if denoiser is not None:
            with torch.no_grad():
                model_input = denoiser(x).detach()
        output = model(model_input)
        prediction = getattr(output, "prediction", output)
        if not isinstance(prediction, torch.Tensor) or prediction.shape != target.shape:
            raise ValueError("模型prediction与pseudo-target shape必须完全一致")
        loss = F.mse_loss(prediction.float(), target.float())
    if not torch.isfinite(loss).item():
        raise FloatingPointError("L5训练loss出现NaN或Inf")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    gradients = [parameter.grad.detach().float() for parameter in model.parameters() if parameter.grad is not None]
    if not gradients:
        raise RuntimeError("L5训练更新没有任何梯度")
    finite_flags = torch.stack([torch.isfinite(gradient).all() for gradient in gradients])
    if not finite_flags.all().item():
        raise FloatingPointError("L5训练梯度出现NaN或Inf")
    squared_norm = torch.stack([gradient.square().sum() for gradient in gradients]).sum()
    gradient_norm = float(torch.sqrt(squared_norm).item())
    if not math.isfinite(gradient_norm):
        raise FloatingPointError("L5梯度范数为非有限值")
    learning_rate = float(optimizer.param_groups[0]["lr"])
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    return {
        "loss": float(loss.detach().item()),
        "gradient_norm": gradient_norm,
        "learning_rate": learning_rate,
        "amp_scale": float(scaler.get_scale()),
    }


def _model_for_stage(stage_kind: str) -> torch.nn.Module:
    if stage_kind == "edsr":
        return build_phase_l_model("EDSR-Joint", features=32, blocks=8)
    if stage_kind in {"dn_stage1", "dn_stage2"}:
        denoiser, super_resolver = build_dn_sr_stages(features=32, blocks=8)
        return denoiser if stage_kind == "dn_stage1" else super_resolver
    raise ValueError(f"未知L5训练阶段：{stage_kind}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _source_hashes() -> dict[str, str]:
    paths = (
        Path(__file__),
        Path("scripts/phase_l_l5_train_scale_calibration_v1y.py"),
        Path("scripts/phase_l_l5_real_data_roles_v1x.py"),
        Path("scripts/phase_l_models.py"),
        Path("scripts/phase_l_supervision.py"),
        Path("scripts/phase_k_models.py"),
        Path("scripts/phase_l_training.py"),
        Path("experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py"),
    )
    return {path.as_posix(): sha256(path) for path in paths if path.is_file()}


def _l2_matrix_complete(protocol: dict[str, Any]) -> dict[str, Any]:
    condition = protocol["start_condition"]
    status = _read_json(Path(condition["l2_matrix_status"]))
    required = set(condition["required_completed_run_ids"])
    completed = set(status.get("completed_runs", []))
    if status.get("status") != condition["required_l2_status"] or not required.issubset(completed):
        missing = sorted(required - completed)
        raise RuntimeError(f"L2矩阵尚未完成，L5 GPU训练暂不启动；缺少run：{missing}")
    if status.get("current_run") not in (None, ""):
        raise RuntimeError("L2仍报告活动run；L5不得与其争用GPU")
    if any(status.get(key) for key in (
        "test_set_accessed", "test_set_used", "evaluation_l4_accessed",
        "l6_evaluation_accessed", "stress_accessed",
    )):
        raise RuntimeError("L2状态显示触及冻结评价/测试角色")
    return status


def _gpu_preflight() -> tuple[torch.device, dict[str, Any]]:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("完整L5 screen要求CUDA可见；未创建run目录，也未读取开发像元")
    device = torch.device("cuda:0")
    torch.cuda.init()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    properties = torch.cuda.get_device_properties(device)
    return device, {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "gpu_total_memory_bytes": int(properties.total_memory),
        "cuda_free_memory_preflight_bytes": int(free_bytes),
        "cuda_total_memory_preflight_bytes": int(total_bytes),
        "device_count": int(torch.cuda.device_count()),
    }


def _atomic_torch_save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"checkpoint已存在，拒绝覆盖：{path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.part")
    torch.save(value, temporary)
    os.link(temporary, path)
    temporary.unlink()


def _write_csv_header(path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=fields, extrasaction="raise").writeheader()


def _append_csv_row(path: Path, fields: list[str], row: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writerow(row)
        stream.flush()


def _truncate_uncommitted_log(log_path: Path, durable_step: int) -> None:
    if not log_path.is_file():
        return
    with log_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or "update" not in fields:
        raise ValueError(f"训练日志缺少update列：{log_path}")
    trailing = [row for row in rows if int(row["update"]) > durable_step]
    if not trailing:
        return
    recovery_dir = log_path.parent / "recovery_logs"
    recovery_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = recovery_dir / f"train_log_before_resume_{durable_step}_{stamp}.csv"
    shutil.copy2(log_path, archive)
    kept = [row for row in rows if int(row["update"]) <= durable_step]
    temporary = log_path.with_name(log_path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(kept)
    os.replace(temporary, log_path)


def _git_state(root: Path) -> str:
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    status = subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=root, check=True, capture_output=True, text=True).stdout
    return (
        f"分支：{branch}\n提交：{head}\n工作区存在修改：{'是' if status else '否'}\n"
        f"工作区条目数：{len(status.splitlines())}\n"
    )


def _checkpoint_files(stage_dir: Path) -> list[Path]:
    checkpoints = sorted(stage_dir.glob("step_*.pt"))
    parsed: list[tuple[int, Path]] = []
    for path in checkpoints:
        try:
            step = int(path.stem.removeprefix("step_"))
        except ValueError as error:
            raise ValueError(f"checkpoint文件名不符合冻结格式：{path}") from error
        parsed.append((step, path))
    return [path for _, path in sorted(parsed)]


def _latest_checkpoint(stage_dir: Path) -> tuple[Path | None, int]:
    files = _checkpoint_files(stage_dir)
    if not files:
        return None, 0
    latest = files[-1]
    step = int(latest.stem.removeprefix("step_"))
    return latest, step


def _new_stage_checkpoint(
    *,
    stage_id: str,
    step: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    seed: int,
    elapsed_s: float,
    config_hash: str,
) -> dict[str, Any]:
    return {
        "stage_id": stage_id,
        "completed_updates": int(step),
        "seed": int(seed),
        "config_sha256": config_hash,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "numpy_sampler_state": rng.bit_generator.state,
        "python_rng_state": random.getstate(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "elapsed_s": float(elapsed_s),
        "torch_version": str(torch.__version__),
    }


def _load_stage_checkpoint(
    path: Path,
    *,
    stage_id: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    rng: np.random.Generator,
    seed: int,
    config_hash: str,
    device: torch.device,
) -> tuple[int, float]:
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved.get("stage_id") != stage_id or saved.get("seed") != seed or saved.get("config_sha256") != config_hash:
        raise ValueError(f"resume checkpoint身份/配置不匹配：{path}")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    scheduler.load_state_dict(saved["scheduler_state_dict"])
    scaler.load_state_dict(saved["scaler_state_dict"])
    rng.bit_generator.state = saved["numpy_sampler_state"]
    random.setstate(saved["python_rng_state"])
    torch.set_rng_state(saved["torch_cpu_rng_state"].cpu())
    if device.type == "cuda" and saved.get("torch_cuda_rng_state_all"):
        torch.cuda.set_rng_state_all(saved["torch_cuda_rng_state_all"])
    return int(saved["completed_updates"]), float(saved.get("elapsed_s", 0.0))


def _record_stage(run_manifest: dict[str, Any], manifest_path: Path, stage_id: str, record: dict[str, Any]) -> None:
    run_manifest.setdefault("stages", {})[stage_id] = record
    run_manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write_json(manifest_path, run_manifest)


def _train_stage(
    *,
    stage_id: str,
    method_id: str,
    band: str,
    target_kind: str,
    stage_kind: str,
    anchors: list[dict[str, Any]],
    device: torch.device,
    run_manifest: dict[str, Any],
    manifest_path: Path,
    config_hash: str,
    denoiser: torch.nn.Module | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    stage_dir = OUTPUT_DIR / "checkpoints" / stage_id
    stage_dir.mkdir(parents=True, exist_ok=True)
    seed = SEED
    _seed_everything(seed)
    model = _model_for_stage(stage_kind).to(device)
    if denoiser is not None:
        denoiser = denoiser.to(device).eval()
        for parameter in denoiser.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=UPDATES)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=AMP_INIT_SCALE, growth_interval=AMP_GROWTH_INTERVAL, enabled=amp_enabled
    )
    rng = np.random.default_rng(seed + 991)
    checkpoint_path, durable_step = _latest_checkpoint(stage_dir) if resume else (None, 0)
    prior_elapsed = 0.0
    checkpoint_history: dict[int, dict[str, Any]] = {}
    if resume:
        for saved_path in _checkpoint_files(stage_dir):
            saved_step = int(saved_path.stem.removeprefix("step_"))
            saved_payload = torch.load(saved_path, map_location="cpu", weights_only=False)
            if (
                saved_payload.get("stage_id") != stage_id
                or saved_payload.get("completed_updates") != saved_step
                or saved_payload.get("config_sha256") != config_hash
            ):
                raise ValueError(f"已有checkpoint与stage/config不匹配：{saved_path}")
            checkpoint_history[saved_step] = {
                "update": saved_step,
                "path": saved_path.relative_to(OUTPUT_DIR).as_posix(),
                "sha256": sha256(saved_path),
            }
    if checkpoint_path is not None:
        start_step, prior_elapsed = _load_stage_checkpoint(
            checkpoint_path,
            stage_id=stage_id,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            rng=rng,
            seed=seed,
            config_hash=config_hash,
            device=device,
        )
        if start_step != durable_step or start_step > UPDATES:
            raise ValueError(f"resume checkpoint更新步与文件名/预算不一致：{checkpoint_path}")
    else:
        start_step = 0

    log_path = stage_dir / "train_log.csv"
    _truncate_uncommitted_log(log_path, start_step)
    log_fields = ["stage_id", "method_id", "band", "update", "mse_scaled", "gradient_norm", "learning_rate", "elapsed_s", "amp_scale"]
    _write_csv_header(log_path, log_fields)
    stage_record = {
        "status": "training",
        "stage_kind": stage_kind,
        "method_id": method_id,
        "band": band,
        "target_kind": target_kind,
        "seed": seed,
        "completed_updates": start_step,
        "last_checkpoint": checkpoint_path.relative_to(OUTPUT_DIR).as_posix() if checkpoint_path else None,
        "last_checkpoint_sha256": sha256(checkpoint_path) if checkpoint_path else None,
        "checkpoints": [checkpoint_history[key] for key in sorted(checkpoint_history)],
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_before_resume_s": prior_elapsed,
    }
    _record_stage(run_manifest, manifest_path, stage_id, stage_record)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stage_clock = time.monotonic()

    for step in range(start_step + 1, UPDATES + 1):
        x_np, y_np = _training_batch(anchors, target_kind=target_kind, stage=stage_kind, rng=rng)
        x = torch.from_numpy(x_np).to(device=device, non_blocking=True)
        target = torch.from_numpy(y_np).to(device=device, non_blocking=True)
        metrics = training_update(
            model,
            x,
            target,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            denoiser=denoiser if stage_kind == "dn_stage2" else None,
        )
        elapsed = prior_elapsed + (time.monotonic() - stage_clock)
        if step % LOG_EVERY == 0 or step == 1 or step == UPDATES:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            row = {
                "stage_id": stage_id,
                "method_id": method_id,
                "band": band,
                "update": step,
                "mse_scaled": metrics["loss"],
                "gradient_norm": metrics["gradient_norm"],
                "learning_rate": metrics["learning_rate"],
                "elapsed_s": elapsed,
                "amp_scale": metrics["amp_scale"],
            }
            _append_csv_row(log_path, log_fields, row)
            print(
                f"[{band.upper()} {stage_id}] 更新 {step}/{UPDATES}，"
                f"MSE={metrics['loss']:.7g}，梯度范数={metrics['gradient_norm']:.5g}，"
                f"累计耗时={elapsed:.1f}秒",
                flush=True,
            )
        if step % CHECKPOINT_EVERY == 0 or step == UPDATES:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            payload = _new_stage_checkpoint(
                stage_id=stage_id,
                step=step,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                rng=rng,
                seed=seed,
                elapsed_s=elapsed,
                config_hash=config_hash,
            )
            checkpoint_file = stage_dir / f"step_{step:06d}.pt"
            if checkpoint_file.exists():
                existing = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
                if existing.get("stage_id") != stage_id or existing.get("completed_updates") != step or existing.get("config_sha256") != config_hash:
                    raise FileExistsError(f"同名checkpoint已存在且不匹配，拒绝覆盖：{checkpoint_file}")
            else:
                _atomic_torch_save(checkpoint_file, payload)
            checkpoint_entry = {
                "update": step,
                "path": checkpoint_file.relative_to(OUTPUT_DIR).as_posix(),
                "sha256": sha256(checkpoint_file),
            }
            previous_entry = checkpoint_history.get(step)
            if previous_entry is not None and previous_entry != checkpoint_entry:
                raise ValueError(f"同一步checkpoint hash与既有登记不符：{checkpoint_file}")
            checkpoint_history[step] = checkpoint_entry
            stage_record.update({
                "completed_updates": step,
                "last_checkpoint": checkpoint_file.relative_to(OUTPUT_DIR).as_posix(),
                "last_checkpoint_sha256": sha256(checkpoint_file),
                "checkpoints": [checkpoint_history[key] for key in sorted(checkpoint_history)],
                "elapsed_s": elapsed,
                "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
            })
            _record_stage(run_manifest, manifest_path, stage_id, stage_record)

    final_path = stage_dir / f"step_{UPDATES:06d}.pt"
    final_hash = sha256(final_path)
    stage_record.update({
        "status": "complete",
        "completed_updates": UPDATES,
        "final_checkpoint": final_path.relative_to(OUTPUT_DIR).as_posix(),
        "final_checkpoint_sha256": final_hash,
        "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "elapsed_s": prior_elapsed + (time.monotonic() - stage_clock),
    })
    _record_stage(run_manifest, manifest_path, stage_id, stage_record)
    return stage_record


def _load_frozen_stage(stage_id: str, stage_kind: str, device: torch.device) -> torch.nn.Module:
    checkpoint_path = OUTPUT_DIR / "checkpoints" / stage_id / f"step_{UPDATES:06d}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"缺少固定最终checkpoint：{checkpoint_path}")
    model = _model_for_stage(stage_kind)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device).eval()
    return model


def _csv_bytes(rows: list[dict[str, Any]], fields: list[str]) -> bytes:
    from io import StringIO

    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _write_unique_bytes(path: Path, payload: bytes) -> str:
    """写入一次性结果文件；存在同名文件时绝不覆盖。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"结果文件已存在，拒绝覆盖：{path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.part")
    temporary.write_bytes(payload)
    os.link(temporary, path)
    temporary.unlink()
    return sha256(path)


def _write_csv_unique(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> str:
    return _write_unique_bytes(path, _csv_bytes(rows, fields))


def _numeric_group_mean(rows: list[dict[str, Any]], *, group_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(str(row[field]) for field in group_fields)
        groups.setdefault(key, []).append(row)
    reserved = set(group_fields) | {"anchor_count", "geographic_group_count"}
    numeric_fields = [
        key for key, value in rows[0].items()
        if key not in reserved and isinstance(value, (int, float)) and value is not None
    ]
    output = []
    for key, items in sorted(groups.items()):
        item: dict[str, Any] = dict(zip(group_fields, key, strict=True))
        item["anchor_count"] = len(items)
        for field in numeric_fields:
            present = [float(row[field]) for row in items if row.get(field) is not None]
            item[field] = float(np.mean(present)) if present else None
        output.append(item)
    return output


def _method_summary(group_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in group_rows:
        groups.setdefault((str(row["band"]), str(row["method_id"])), []).append(row)
    reserved = {"band", "method_id", "candidate_id", "anchor_count", "geographic_group_count"}
    metric_fields = [
        key for key, value in group_rows[0].items()
        if key not in reserved and isinstance(value, (int, float)) and value is not None
    ]
    output = []
    for (band, method), items in sorted(groups.items()):
        row: dict[str, Any] = {
            "band": band,
            "method_id": method,
            "geographic_group_count": len({item["candidate_id"] for item in items}),
        }
        for field in metric_fields:
            values = [float(item[field]) for item in items if item.get(field) is not None]
            row[f"equal_group_mean_{field}"] = float(np.mean(values)) if values else None
            row[f"group_median_{field}"] = float(np.median(values)) if values else None
        output.append(row)
    return output


def _new_evaluation_dir(root: Path) -> Path:
    parent = root / "evaluation"
    parent.mkdir(exist_ok=True)
    attempt = 1
    while True:
        candidate = parent / f"attempt_{attempt:02d}"
        if not candidate.exists():
            candidate.mkdir()
            return candidate
        attempt += 1


def _generate_figures(evaluation_dir: Path, images: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, str]]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = evaluation_dir / "figures"
    figure_dir.mkdir(exist_ok=False)
    panel_keys = (
        ("anchor", "Anchor RTC（10 m）"),
        ("target", "M3 含噪 pseudo-target"),
        ("bicubic", "Bicubic"),
        ("lee_bicubic", "Lee + Bicubic"),
        ("edsr_m1", "EDSR M1"),
        ("edsr_m3_equal", "EDSR M3 equal"),
        ("edsr_rrns", "EDSR RRNS"),
        ("dn_sr_m1", "DN→SR M1"),
    )
    display_vmax = float(np.arcsinh(50.0))
    figure_records = []
    for (band, group_id), item in sorted(images.items()):
        fig, axes = plt.subplots(2, 4, figsize=(13, 6.8), constrained_layout=True)
        for axis, (key, title) in zip(axes.flat, panel_keys, strict=True):
            values = np.asarray(item[key], dtype=np.float32)
            display = np.arcsinh(np.maximum(values, 0.0) / 0.1)
            axis.imshow(display, cmap="gray", vmin=0.0, vmax=display_vmax, interpolation="nearest")
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        fig.suptitle(
            f"{group_id} · {band.upper()} · {item['date_utc']}\n"
            "固定 asinh 显示映射；面板目标为多时相含噪伪参考，不代表 clean SAR",
            fontsize=11,
        )
        path = figure_dir / f"{group_id}_{band.upper()}_{item['date_utc']}.png"
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)
        figure_records.append({"path": path.relative_to(evaluation_dir).as_posix(), "sha256": sha256(path)})
    return figure_records


def _evaluate_development(
    *,
    protocol: dict[str, Any],
    acquisition: dict[str, Any],
    audit: dict[str, Any],
    role_manifest: dict[str, Any],
    calibration: dict[str, Any],
    device: torch.device,
    evaluation_dir: Path,
) -> dict[str, Any]:
    per_anchor_rows: list[dict[str, Any]] = []
    image_cache: dict[tuple[str, str], dict[str, Any]] = {}
    evaluation_assets: list[dict[str, str]] = []
    methods = ("bicubic", "lee_bicubic", *METHOD_ORDER)
    for band in BANDS:
        band_scale = float(calibration["calibration_by_polarization"][band]["p99_9_linear_intensity_divisor"])
        quantiles = calibration["calibration_by_polarization"][band]["pooled_training_quantiles"]
        thresholds = {
            "bright_p99": float(quantiles["p99"]) / band_scale,
            "bright_p99_9": float(quantiles["p99.9"]) / band_scale,
        }
        rows = _load_role_assets(protocol, role_manifest, acquisition, audit, band, "exploratory_development")
        evaluation_assets.extend({"asset_id": item["asset_id"], "sample_sha256": item["sample_sha256"]} for item in rows)
        anchors = _make_anchors(rows, scale=band_scale)
        models = {
            "edsr_m1": _load_frozen_stage(f"{band}_edsr_m1", "edsr", device),
            "edsr_m3_equal": _load_frozen_stage(f"{band}_edsr_m3_equal", "edsr", device),
            "edsr_rrns": _load_frozen_stage(f"{band}_edsr_rrns", "edsr", device),
            "dn_sr_stage1": _load_frozen_stage(f"{band}_dn_sr_stage1", "dn_stage1", device),
            "dn_sr_stage2": _load_frozen_stage(f"{band}_dn_sr_stage2", "dn_stage2", device),
        }
        seen_figure_groups: set[str] = set()
        for anchor in anchors:
            lr = anchor["input_lr"]
            predictions: dict[str, np.ndarray] = {
                "bicubic": bicubic_2x(lr),
                "lee_bicubic": bicubic_2x(lee_filter_2d(lr)),
            }
            x = torch.from_numpy(lr.copy())[None, None].to(device)
            with torch.inference_mode():
                for method_id in METHOD_ORDER[:3]:
                    output = models[method_id](x)
                    pred = getattr(output, "prediction", output)
                    predictions[method_id] = pred[0, 0].float().cpu().numpy()
                low = models["dn_sr_stage1"](x)
                high = models["dn_sr_stage2"](low)
                predictions["dn_sr_m1"] = high[0, 0].float().cpu().numpy()
            target = anchor["target_m3_hr"]
            if any(pred.shape != (256, 256) or not np.isfinite(pred).all() for pred in predictions.values()):
                raise FloatingPointError(f"{band}/{anchor['asset_id']}存在输出尺寸错误或非有限值")
            for method_id in methods:
                metrics = evaluate_noisy_target(
                    predictions[method_id], target, bright_thresholds_scaled=thresholds
                )
                per_anchor_rows.append({
                    "candidate_id": anchor["candidate_id"],
                    "date_utc": anchor["date_utc"],
                    "band": band,
                    "method_id": method_id,
                    "target_role": "m3_mean_of_other_three_noisy_dates",
                    "target_reference_count": 3,
                    "training_p99_threshold_scaled": thresholds["bright_p99"],
                    "training_p99_9_threshold_scaled": thresholds["bright_p99_9"],
                    **metrics,
                })
            if anchor["candidate_id"] not in seen_figure_groups:
                image_cache[(band, anchor["candidate_id"])] = {
                    "date_utc": anchor["date_utc"],
                    "anchor": anchor["input_hr"],
                    "target": target,
                    **predictions,
                }
                seen_figure_groups.add(anchor["candidate_id"])
        for model in models.values():
            del model
        del anchors, rows, models
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if len(evaluation_assets) != 32 or len(per_anchor_rows) != 4 * 4 * 2 * len(methods):
        raise ValueError("L5 development应为4组×4日期×2极化×8方法的完整集合")
    fields = list(per_anchor_rows[0])
    per_anchor_hash = _write_csv_unique(
        evaluation_dir / "development_per_anchor_metrics.csv", per_anchor_rows, fields
    )
    group_rows: list[dict[str, Any]] = []
    for band in BANDS:
        band_rows = [row for row in per_anchor_rows if row["band"] == band]
        for method_id in methods:
            method_rows = [row for row in band_rows if row["method_id"] == method_id]
            group_rows.extend(_numeric_group_mean(method_rows, group_fields=("band", "method_id", "candidate_id")))
    group_fields = list(group_rows[0])
    group_hash = _write_csv_unique(
        evaluation_dir / "development_group_summary.csv", group_rows, group_fields
    )
    method_rows = _method_summary(group_rows)
    method_hash = _write_csv_unique(
        evaluation_dir / "development_method_summary.csv", method_rows, list(method_rows[0])
    )
    figure_records = _generate_figures(evaluation_dir, image_cache)
    evaluation_manifest = {
        "status": "complete_exploratory_noisy_target_consistency",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "development_asset_count": len(evaluation_assets),
        "development_assets": evaluation_assets,
        "anchor_count": len(per_anchor_rows) // len(methods),
        "method_ids": list(methods),
        "per_anchor_metrics_sha256": per_anchor_hash,
        "group_summary_sha256": group_hash,
        "method_summary_sha256": method_hash,
        "figures": figure_records,
        "metrics_are_clean_reference_recovery": False,
        "untouched_confirmation_or_test": False,
        "scope_flags": {
            "project_test_accessed": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
    }
    _write_json(evaluation_dir / "evaluation_manifest.json", evaluation_manifest)
    evaluation_manifest["evaluation_manifest_sha256"] = sha256(evaluation_dir / "evaluation_manifest.json")
    return evaluation_manifest


def _validate_calibration(
    protocol: dict[str, Any],
    scale_protocol: dict[str, Any],
    calibration: dict[str, Any],
) -> dict[str, float]:
    if scale_protocol.get("status") != "FROZEN_BEFORE_TRAIN_ROLE_SCALE_CALIBRATION":
        raise ValueError("尺度协议不是在训练像元尺度统计前冻结")
    if calibration.get("status") != "complete_train_role_only_global_linear_scale":
        raise ValueError("L5训练组尺度校准manifest未完成")
    if calibration.get("read_boundary", {}).get("development_pixel_arrays_read") is not False:
        raise ValueError("尺度校准越界读取开发像元")
    if calibration.get("read_boundary", {}).get("pixel_value_roles_read") != ["exploratory_train"]:
        raise ValueError("尺度校准不是仅从train角色读取像元")
    if calibration.get("read_boundary", {}).get("train_asset_count") != 64:
        raise ValueError("尺度校准训练资产计数应为64")
    if calibration.get("read_boundary", {}).get("development_asset_count_declared_only") != 32:
        raise ValueError("尺度校准开发资产元数据计数应为32")
    if calibration.get("protocol_sha256") != protocol["evidence_inputs"]["scale_protocol_sha256"]:
        raise ValueError("尺度校准结果未绑定v1y冻结协议")
    calibration_code = Path("scripts/phase_l_l5_train_scale_calibration_v1y.py")
    if calibration.get("source_code_sha256") != sha256(calibration_code):
        raise ValueError("尺度校准代码hash与产物manifest不符")
    scales: dict[str, float] = {}
    for band in BANDS:
        result = calibration["calibration_by_polarization"][band]
        scale = float(result["p99_9_linear_intensity_divisor"])
        expected = float(protocol["data_and_preprocessing"]["global_scales"][band])
        if not math.isfinite(scale) or scale <= 0 or scale != expected:
            raise ValueError(f"{band.upper()}校准尺度与v1z冻结值不符")
        if result.get("training_asset_count") != 32 or result.get("training_valid_pixel_count") != 32 * 256 * 256:
            raise ValueError(f"{band.upper()}校准样本数不符")
        scales[band] = scale
    return scales


def _prepare_new_run(
    protocol: dict[str, Any],
    protocol_hash: str,
    sources: dict[str, str],
    input_hashes: dict[str, str],
    l2_hash: str,
    device: torch.device,
    gpu_preflight: dict[str, Any],
    *,
    resume: bool,
) -> tuple[dict[str, Any], str]:
    root = OUTPUT_DIR
    config = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_hash,
        "source_sha256": sources,
        "input_sha256": input_hashes,
        "l2_matrix_status_sha256": l2_hash,
        "device": str(device),
        "gpu": gpu_preflight["gpu"],
        "gpu_total_memory_bytes": gpu_preflight["gpu_total_memory_bytes"],
        "seed": SEED,
        "updates_per_stage": UPDATES,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "checkpoint_every": CHECKPOINT_EVERY,
    }
    config_hash = _canonical_hash(config)
    if root.exists():
        if not resume:
            raise FileExistsError(f"L5输出目录已存在，拒绝覆盖；仅能用--resume恢复匹配run：{root}")
        manifest_path = root / "run_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("现有L5目录缺少run_manifest，拒绝接管")
        run_manifest = _read_json(manifest_path)
        frozen = _read_json(root / "frozen_config.json")
        if frozen.get("config_sha256") != config_hash or run_manifest.get("protocol_sha256") != protocol_hash:
            raise ValueError("resume时协议、源码、输入或L2完成态hash不匹配")
        if run_manifest.get("status") == "complete":
            raise RuntimeError("L5 run已完整完成，无需resume")
        return run_manifest, config_hash

    root.mkdir(parents=True, exist_ok=False)
    (root / "checkpoints").mkdir(exist_ok=False)
    frozen_config = {
        "protocol": protocol,
        "config": config,
        "config_sha256": config_hash,
        "protocol_sha256": protocol_hash,
        "source_sha256": sources,
        "input_sha256": input_hashes,
        "l2_matrix_status_sha256": l2_hash,
    }
    _write_json(root / "frozen_config.json", frozen_config)
    environment = _environment(device)
    environment["gpu_preflight"] = gpu_preflight
    environment["disk_preflight"] = {
        "free_bytes": int(shutil.disk_usage(Path.cwd()).free),
        "total_bytes": int(shutil.disk_usage(Path.cwd()).total),
    }
    _write_json(root / "environment.json", environment)
    git_root = Path(__file__).resolve().parents[1]
    (root / "git_state.txt").write_text(_git_state(git_root), encoding="utf-8")
    (root / "command.txt").write_text(
        "python scripts/phase_l_l5_real_rtc_screen_v1z.py\n", encoding="utf-8"
    )
    run_manifest = {
        "run_id": "phase_l_l5_real_rtc_screen_20261218_v1z",
        "status": "prepared",
        "protocol_path": PROTOCOL_PATH.as_posix(),
        "protocol_sha256": protocol_hash,
        "config_sha256": config_hash,
        "source_sha256": sources,
        "input_sha256": input_hashes,
        "l2_matrix_status_sha256": l2_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_role_pixel_read_started": False,
        "development_pixel_read_started": False,
        "development_pixels_read": False,
        "model_checkpoints_frozen": False,
        "stages": {},
        "scope_flags": {
            "training_started": False,
            "model_evaluation_started": False,
            "project_test_accessed": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
    }
    _write_json(root / "run_manifest.json", run_manifest)
    return run_manifest, config_hash


def _verify_completed_stage(run_manifest: dict[str, Any], stage_id: str) -> None:
    record = run_manifest.get("stages", {}).get(stage_id)
    if not record or record.get("status") != "complete":
        return
    path = OUTPUT_DIR / record["final_checkpoint"]
    if not path.is_file() or sha256(path) != record.get("final_checkpoint_sha256"):
        raise ValueError(f"已完成stage的final checkpoint缺失或hash不符：{stage_id}")


def _train_band(
    *,
    band: str,
    anchors: list[dict[str, Any]],
    device: torch.device,
    run_manifest: dict[str, Any],
    manifest_path: Path,
    config_hash: str,
    resume: bool,
) -> None:
    specifications = (
        (f"{band}_edsr_m1", "edsr_m1", "m1", "edsr"),
        (f"{band}_edsr_m3_equal", "edsr_m3_equal", "m3", "edsr"),
        (f"{band}_edsr_rrns", "edsr_rrns", "rrns", "edsr"),
        (f"{band}_dn_sr_stage1", "dn_sr_m1", "m1", "dn_stage1"),
        (f"{band}_dn_sr_stage2", "dn_sr_m1", "m1", "dn_stage2"),
    )
    for stage_id, method_id, target_kind, stage_kind in specifications:
        _verify_completed_stage(run_manifest, stage_id)
        existing = run_manifest.get("stages", {}).get(stage_id, {})
        if existing.get("status") == "complete":
            print(f"[{band.upper()} {stage_id}] 已有完整checkpoint并通过hash核对，跳过。", flush=True)
            continue
        denoiser = None
        if stage_kind == "dn_stage2":
            _verify_completed_stage(run_manifest, f"{band}_dn_sr_stage1")
            denoiser = _load_frozen_stage(f"{band}_dn_sr_stage1", "dn_stage1", device)
        run_manifest["status"] = "training"
        run_manifest["scope_flags"]["training_started"] = True
        _write_json(manifest_path, run_manifest)
        _train_stage(
            stage_id=stage_id,
            method_id=method_id,
            band=band,
            target_kind=target_kind,
            stage_kind=stage_kind,
            anchors=anchors,
            device=device,
            run_manifest=run_manifest,
            manifest_path=manifest_path,
            config_hash=config_hash,
            denoiser=denoiser,
            resume=resume,
        )
        if denoiser is not None:
            del denoiser
            if device.type == "cuda":
                torch.cuda.empty_cache()


def _start_run(args: argparse.Namespace) -> int:
    protocol = _read_json(PROTOCOL_PATH)
    if protocol.get("status") != "FROZEN_BEFORE_L5_MODEL_TRAINING; PRIOR_EXPLORATORY_READS_DISCLOSED":
        raise ValueError("L5模型screen协议未处于冻结状态")
    acquisition, audit, role_manifest, calibration, acquisition_protocol = _verify_frozen_inputs(protocol)
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY" or audit.get("asset_count") != 96:
        raise ValueError("v1t 12组RTC独立资产审计未通过")
    if acquisition.get("status") != "complete" or acquisition.get("protocol_sha256") != protocol["evidence_inputs"]["acquisition_protocol_sha256"]:
        raise ValueError("v1t RTC采集manifest未完成或协议hash不符")
    if acquisition_protocol.get("scope_flags", {}).get("training_started") is not False:
        raise ValueError("v1t获取阶段训练范围标记异常")
    scale_protocol = _read_json(SCALE_PROTOCOL_PATH)
    training_metadata = select_training_assets(scale_protocol, role_manifest, acquisition, audit)
    if len(training_metadata) != 64:
        raise ValueError("v1x训练资产清单应为64项")
    scales = _validate_calibration(protocol, scale_protocol, calibration)
    _l2_matrix_complete(protocol)
    device, gpu_preflight = _gpu_preflight()
    l2_status_path = Path(protocol["start_condition"]["l2_matrix_status"])
    l2_status_hash = sha256(l2_status_path)
    input_hashes = {
        key: protocol["evidence_inputs"][f"{key}_sha256"]
        for key in (
            "acquisition_protocol", "acquisition_manifest", "independent_asset_audit",
            "role_protocol", "role_manifest", "scale_protocol", "scale_calibration_manifest",
        )
    }
    sources = _source_hashes()
    protocol_hash = sha256(PROTOCOL_PATH)
    run_manifest, config_hash = _prepare_new_run(
        protocol,
        protocol_hash,
        sources,
        input_hashes,
        l2_status_hash,
        device,
        gpu_preflight,
        resume=args.resume,
    )
    manifest_path = OUTPUT_DIR / "run_manifest.json"
    if run_manifest.get("status") in {"prepared", "training", "failed", "interrupted"}:
        start_clock = time.monotonic()
        run_manifest["status"] = "training"
        run_manifest["train_role_pixel_read_started"] = True
        _write_json(manifest_path, run_manifest)
        try:
            for band in BANDS:
                rows = _load_role_assets(protocol, role_manifest, acquisition, audit, band, "exploratory_train")
                anchors = _make_anchors(rows, scale=scales[band])
                if len(anchors) != 32:
                    raise ValueError(f"{band.upper()}训练组应构建32个group/date anchor")
                _train_band(
                    band=band,
                    anchors=anchors,
                    device=device,
                    run_manifest=run_manifest,
                    manifest_path=manifest_path,
                    config_hash=config_hash,
                    resume=args.resume,
                )
                del rows, anchors
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            expected_stages = 10
            if len(run_manifest.get("stages", {})) != expected_stages or any(
                item.get("status") != "complete" for item in run_manifest["stages"].values()
            ):
                raise RuntimeError("L5十个训练stage未全部完成")
            for stage_id in run_manifest["stages"]:
                _verify_completed_stage(run_manifest, stage_id)
            run_manifest["model_checkpoints_frozen"] = True
            run_manifest["final_checkpoint_hashes"] = {
                stage_id: item["final_checkpoint_sha256"]
                for stage_id, item in sorted(run_manifest["stages"].items())
            }
            run_manifest["training_elapsed_s"] = float(run_manifest.get("training_elapsed_s", 0.0)) + time.monotonic() - start_clock
            run_manifest["status"] = "checkpoints_frozen"
            _write_json(manifest_path, run_manifest)
        except Exception as error:
            run_manifest["status"] = "failed"
            run_manifest["failure"] = {
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "exception_type": type(error).__name__,
                "message": str(error),
            }
            _write_json(manifest_path, run_manifest)
            raise
    else:
        start_clock = time.monotonic()

    for stage_id in run_manifest.get("stages", {}):
        _verify_completed_stage(run_manifest, stage_id)
    if not run_manifest.get("model_checkpoints_frozen"):
        raise RuntimeError("开发角色读取前，必须先冻结全部最终checkpoint")
    run_manifest["status"] = "evaluating_development"
    run_manifest["development_pixel_read_started"] = True
    run_manifest["scope_flags"]["model_evaluation_started"] = True
    _write_json(manifest_path, run_manifest)
    evaluation_dir = _new_evaluation_dir(OUTPUT_DIR)
    try:
        run_manifest["development_pixels_read"] = True
        _write_json(manifest_path, run_manifest)
        evaluation_manifest = _evaluate_development(
            protocol=protocol,
            acquisition=acquisition,
            audit=audit,
            role_manifest=role_manifest,
            calibration=calibration,
            device=device,
            evaluation_dir=evaluation_dir,
        )
    except Exception as error:
        run_manifest["status"] = "failed_evaluation"
        run_manifest["failure"] = {
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "exception_type": type(error).__name__,
            "message": str(error),
            "evaluation_directory": evaluation_dir.relative_to(OUTPUT_DIR).as_posix(),
        }
        _write_json(manifest_path, run_manifest)
        raise
    run_manifest["evaluation_directory"] = evaluation_dir.relative_to(OUTPUT_DIR).as_posix()
    run_manifest["evaluation_manifest_sha256"] = evaluation_manifest["evaluation_manifest_sha256"]
    run_manifest["evaluation_metrics_are_clean_reference_recovery"] = False
    run_manifest["status"] = "complete"
    run_manifest["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_manifest["total_elapsed_after_resume_s"] = time.monotonic() - start_clock
    _write_json(manifest_path, run_manifest)
    runtime = {
        "status": "complete",
        "elapsed_after_resume_s": run_manifest["total_elapsed_after_resume_s"],
        "training_elapsed_s": run_manifest["training_elapsed_s"],
        "stage_elapsed_s": {key: value.get("elapsed_s") for key, value in run_manifest["stages"].items()},
        "stage_peak_memory_bytes": {
            key: {
                "allocated": value.get("peak_memory_allocated_bytes"),
                "reserved": value.get("peak_memory_reserved_bytes"),
            }
            for key, value in run_manifest["stages"].items()
        },
    }
    _write_json(OUTPUT_DIR / "runtime.json", runtime)
    print(
        "L5 RTC探索screen完成：10个训练stage均为5,000步，VV/VH分别建模；"
        "开发结果仅表示对同组M3含噪pseudo-target的一致性。",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="仅从本协议、源码和输入hash完全匹配的未完成run恢复")
    args = parser.parse_args()
    try:
        return _start_run(args)
    except KeyboardInterrupt:
        if (OUTPUT_DIR / "run_manifest.json").is_file():
            manifest = _read_json(OUTPUT_DIR / "run_manifest.json")
            manifest["status"] = "interrupted"
            manifest["updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(OUTPUT_DIR / "run_manifest.json", manifest)
        raise
    except Exception as error:
        if (OUTPUT_DIR / "run_manifest.json").is_file():
            manifest = _read_json(OUTPUT_DIR / "run_manifest.json")
            if manifest.get("status") not in {"failed", "failed_evaluation"}:
                manifest["status"] = "failed"
                manifest["failure"] = {
                    "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "exception_type": type(error).__name__,
                    "message": str(error),
                }
                _write_json(OUTPUT_DIR / "run_manifest.json", manifest)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
