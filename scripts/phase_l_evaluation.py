"""Phase L 冻结 checkpoint 的合成评价、强基线与成本记录。"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.nn import functional as F

from scripts.phase_k_models import estimate_convolution_macs, parameter_counts
from scripts.phase_l_data import PHASE_L_GROUP_RANGES, phase_l_role
from scripts.phase_l_metrics import evaluate_restoration_metrics, make_homogeneous_mask
from scripts.phase_l_screen_writer import PhaseLScreenWriter
from scripts.phase_l_training import load_phase_l_checkpoint


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(values: Any) -> str:
    contiguous = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    view = memoryview(contiguous).cast("B")
    for start in range(0, len(view), 8 * 1024 * 1024):
        digest.update(view[start : start + 8 * 1024 * 1024])
    return digest.hexdigest()


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"评价清单含不可序列化类型：{type(value).__name__}")


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def verify_frozen_run(run_dir: str | Path, model: torch.nn.Module) -> dict[str, Any]:
    run_path = Path(run_dir)
    freeze_path = run_path / "checkpoint_freeze.json"
    manifest_path = run_path / "manifest.json"
    if not freeze_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("评价前必须存在 checkpoint_freeze.json 与 manifest.json")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("只能评价 complete run")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError("run 的 test flags 必须为 false")
    if _sha256(manifest_path) != freeze.get("manifest_sha256"):
        raise ValueError("manifest 在 checkpoint freeze 后发生变化")
    checkpoint_path = run_path / freeze["checkpoint"]
    if _sha256(checkpoint_path) != freeze.get("checkpoint_sha256"):
        raise ValueError("checkpoint SHA256 与 freeze 记录不符")
    load_phase_l_checkpoint(
        checkpoint_path,
        model,
        strict=True,
        expected_config_sha256=freeze.get("config_sha256"),
    )
    return freeze


def _lee_filter(inputs: torch.Tensor, *, looks: Any, window_size: int = 7) -> torch.Tensor:
    looks_tensor = torch.as_tensor(looks, dtype=torch.float32, device=inputs.device)
    if looks_tensor.ndim == 0:
        looks_tensor = looks_tensor.repeat(len(inputs))
    if looks_tensor.shape != (len(inputs),) or not torch.isfinite(looks_tensor).all().item() or (
        looks_tensor < 1
    ).any().item():
        raise ValueError("Lee 基线 looks 必须是正整数或每组正值列表")
    looks_tensor = looks_tensor[:, None, None, None]
    mean = F.avg_pool2d(inputs, kernel_size=window_size, stride=1, padding=window_size // 2)
    mean_square = F.avg_pool2d(inputs.square(), kernel_size=window_size, stride=1, padding=window_size // 2)
    local_variance = (mean_square - mean.square()).clamp_min(0.0)
    noise_variance = mean.square() / looks_tensor
    gain = ((local_variance - noise_variance) / (local_variance + 1e-8)).clamp(0.0, 1.0)
    return mean + gain * (inputs - mean)


def _prediction(output: Any) -> torch.Tensor:
    value = getattr(output, "prediction", output)
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[1] != 1:
        raise ValueError("预测必须为 [B,1,H,W] Tensor")
    if not torch.isfinite(value).all().item():
        raise FloatingPointError("预测含 NaN/Inf")
    return value.float()


def evaluate_frozen_model(
    *,
    run_dir: str | Path,
    model: torch.nn.Module,
    data: Mapping[str, Any],
    output_dir: str | Path,
    method_id: str,
    seed: int,
    cohort: str,
    batch_size: int,
    device: str = "cuda",
    looks: int | None = None,
) -> dict[str, Any]:
    """对冻结模型评价完整指定 role，并与 bicubic/Lee+bicubic 配对比较。"""
    if batch_size < 1 or isinstance(batch_size, bool):
        raise ValueError("batch_size 必须为正整数")
    if not isinstance(method_id, str) or not method_id or not isinstance(cohort, str) or not cohort:
        raise ValueError("method_id 与 cohort 必须非空")
    required = {"group_ids", "input_lr", "clean_hr"}
    if not required.issubset(data):
        raise ValueError(f"评价数据缺少字段：{sorted(required - set(data))}")
    group_ids = np.asarray(data["group_ids"])
    inputs_array = np.asarray(data["input_lr"], dtype=np.float32)
    targets_array = np.asarray(data["clean_hr"], dtype=np.float32)
    if len(group_ids) < 1:
        raise ValueError("评价数据必须至少包含一个 group")
    if len(group_ids) != len(inputs_array) or len(group_ids) != len(targets_array):
        raise ValueError("评价输入、真值與 group_ids 数量必须一致")
    if len(set(int(value) for value in group_ids)) != len(group_ids):
        raise ValueError("评价 group_ids 不得重复")
    data_role = data.get("role")
    registered_evaluation_roles = set(PHASE_L_GROUP_RANGES) - {"train"}
    if data_role not in registered_evaluation_roles:
        raise ValueError("评价数据必须显式来自已登记的development、evaluation或stress角色")
    if not cohort.casefold().startswith(data_role):
        raise ValueError(f"cohort 必须与数据角色 {data_role} 一致")
    for group_id in group_ids:
        if isinstance(group_id, (bool, np.bool_)) or int(group_id) != group_id:
            raise ValueError("评价 group_ids 必须是整数")
        if phase_l_role(int(group_id)) != data_role:
            raise ValueError(f"评价 group_ids 不属于声明的数据角色 {data_role}")
    if (
        inputs_array.ndim != 4
        or inputs_array.shape[1] != 1
        or targets_array.ndim != 4
        or targets_array.shape[1] != 1
        or targets_array.shape[-2] != inputs_array.shape[-2] * 2
        or targets_array.shape[-1] != inputs_array.shape[-1] * 2
    ):
        raise ValueError("评价输入/目标必须是单通道且满足固定 ×2 尺寸关系")
    if not np.isfinite(inputs_array).all() or not np.isfinite(targets_array).all():
        raise ValueError("评价输入/目标必须全部有限")
    if float(targets_array.min()) < 0.0 or float(targets_array.max()) > 1.0:
        raise ValueError("evaluation clean reference 必须位于固定 [0,1] 表示域")
    array_hashes = data.get("array_sha256")
    if not isinstance(array_hashes, Mapping):
        raise ValueError("评价数据必须提供由固定数据构建器生成的 array_sha256")
    verified_array_hashes = {
        "input_lr": _array_sha256(inputs_array),
        "clean_hr": _array_sha256(targets_array),
    }
    for name, actual_hash in verified_array_hashes.items():
        if array_hashes.get(name) != actual_hash:
            raise ValueError(f"评价 {name} 数据与 array_sha256 不匹配")
    conditions_per_group = data.get("conditions_per_group")
    if conditions_per_group is not None and len(conditions_per_group) != len(group_ids):
        raise ValueError("conditions_per_group 数量必须与 group_ids 一致")
    condition_dim = getattr(model, "condition_dim", None)
    if condition_dim is not None:
        if "condition_vectors" not in data:
            raise ValueError("条件模型评价数据必须提供 condition_vectors")
        conditions = np.asarray(data["condition_vectors"], dtype=np.float32)
        if conditions.shape != (len(data["group_ids"]), int(condition_dim)) or not np.isfinite(conditions).all():
            raise ValueError("evaluation condition_vectors shape/finite 检查失败")
        if array_hashes.get("condition_vectors") != _array_sha256(conditions):
            raise ValueError("evaluation condition_vectors 与 array_sha256 不匹配")
    freeze = verify_frozen_run(run_dir, model)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    model_device = torch.device(device)
    if model_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA 评价，但当前 CUDA 不可见")
    destination.mkdir(parents=True, exist_ok=False)
    resolved_looks = looks if looks is not None else data.get("conditions", {}).get("looks", 4)
    rows_expected = [(method_id, seed, cohort, int(group_id)) for group_id in group_ids]
    fieldnames = (
        "method_id", "seed", "cohort", "group_id",
        "model_psnr_db", "baseline_psnr_db", "psnr_delta_db", "lee_bicubic_psnr_db",
        "lee_bicubic_psnr_delta_db", "rmse", "mae", "ssim", "radiometric_bias",
        "homogeneous_residual_std", "homogeneous_pixel_count", "peak_region_mae",
        "peak_max_abs_error", "bright_integral_abs_error", "bright_integral_relative_error",
        "false_bright_fraction", "edge_status", "edge_position_error_px", "edge_amplitude_mae",
        "edge_width_abs_error_px", "edge_direction_alignment", "edge_missing_fraction",
        "spurious_edge_fraction", "inference_latency_ms",
    )
    results_path = destination / "per_group_metrics.csv"
    source_root = Path(__file__).resolve().parents[1]
    evaluation_sources = {
        relative: _sha256(source_root / relative)
        for relative in (
            "scripts/phase_l_evaluation.py",
            "scripts/phase_l_metrics.py",
            "scripts/phase_l_screen_writer.py",
        )
    }
    group_ids_sha256 = _array_sha256(np.asarray(group_ids, dtype=np.int64))
    input_manifest = {
        "data_role": data_role,
        "cohort": cohort,
        "group_ids_sha256": group_ids_sha256,
        "array_sha256": dict(array_hashes),
        "conditions": _json_safe(data.get("conditions", {})),
        "conditions_per_group": _json_safe(conditions_per_group) if conditions_per_group is not None else None,
    }
    input_manifest_sha256 = hashlib.sha256(
        json.dumps(input_manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()
    evaluation_manifest = {
        "status": "running",
        "method_id": method_id,
        "seed": int(seed),
        "cohort": cohort,
        "data_role": data_role,
        "group_count_expected": int(len(group_ids)),
        "batch_size": int(batch_size),
        "looks": _json_safe(resolved_looks),
        "group_ids_sha256": group_ids_sha256,
        "input_manifest_sha256": input_manifest_sha256,
        "input_manifest": input_manifest,
        "source_sha256": evaluation_sources,
        "checkpoint_freeze": freeze,
        "device": str(model_device),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(destination / "evaluation_manifest.json", evaluation_manifest)
    try:
        model = model.to(model_device).eval()
    except Exception as exc:
        evaluation_manifest.update(
            {"status": "failed", "exception_type": type(exc).__name__, "exception": str(exc)}
        )
        _write_json(destination / "evaluation_manifest.json", evaluation_manifest)
        raise
    writer = PhaseLScreenWriter(results_path, fieldnames, rows_expected)
    if model_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(model_device)
    started = time.perf_counter()
    per_group_seconds: dict[int, float] = {}
    rows_written = 0
    try:
        for start in range(0, len(data["group_ids"]), batch_size):
            stop = min(start + batch_size, len(group_ids))
            ids = [int(value) for value in group_ids[start:stop]]
            x_np = inputs_array[start:stop]
            target_np = targets_array[start:stop]
            per_group_conditions = data.get("conditions_per_group")
            if looks is not None:
                looks_batch: Any = looks
            elif per_group_conditions is not None:
                looks_batch = [int(item.get("looks", 4)) for item in per_group_conditions[start:stop]]
            elif isinstance(resolved_looks, (list, tuple, np.ndarray)):
                looks_batch = resolved_looks[start:stop]
            else:
                looks_batch = resolved_looks
            x = torch.from_numpy(x_np).to(model_device)
            target = torch.from_numpy(target_np).to(model_device)
            condition_batch = (
                torch.from_numpy(conditions[start:stop]).to(model_device)
                if condition_dim is not None
                else None
            )
            if model_device.type == "cuda":
                torch.cuda.synchronize(model_device)
            batch_started = time.perf_counter()
            with torch.inference_mode():
                prediction = _prediction(model(x, condition_batch) if condition_batch is not None else model(x))
            if model_device.type == "cuda":
                torch.cuda.synchronize(model_device)
            batch_seconds = time.perf_counter() - batch_started
            with torch.inference_mode():
                bicubic = F.interpolate(x, size=target.shape[-2:], mode="bicubic", align_corners=False)
                lee_lr = _lee_filter(x, looks=looks_batch)
                lee_bicubic = F.interpolate(lee_lr, size=target.shape[-2:], mode="bicubic", align_corners=False)
            latency = batch_seconds * 1000.0 / max(1, len(ids))
            per_image_model = prediction.detach().cpu().numpy()[:, 0]
            per_image_bicubic = bicubic.detach().cpu().numpy()[:, 0]
            per_image_lee = lee_bicubic.detach().cpu().numpy()[:, 0]
            per_image_target = target_np[:, 0]
            rows = []
            for offset, group_id in enumerate(ids):
                reference = per_image_target[offset]
                homogeneous = make_homogeneous_mask(reference)
                model_metrics = evaluate_restoration_metrics(
                    per_image_model[offset], reference, homogeneous_mask=homogeneous
                )
                bicubic_metrics = evaluate_restoration_metrics(
                    per_image_bicubic[offset], reference, homogeneous_mask=homogeneous
                )
                lee_metrics = evaluate_restoration_metrics(
                    per_image_lee[offset], reference, homogeneous_mask=homogeneous
                )
                row = {
                    "method_id": method_id,
                    "seed": int(seed),
                    "cohort": cohort,
                    "group_id": group_id,
                    "model_psnr_db": model_metrics["psnr_db"],
                    "baseline_psnr_db": bicubic_metrics["psnr_db"],
                    "psnr_delta_db": model_metrics["psnr_db"] - bicubic_metrics["psnr_db"],
                    "lee_bicubic_psnr_db": lee_metrics["psnr_db"],
                    "lee_bicubic_psnr_delta_db": lee_metrics["psnr_db"] - bicubic_metrics["psnr_db"],
                    "rmse": model_metrics["rmse"],
                    "mae": model_metrics["mae"],
                    "ssim": model_metrics["ssim"],
                    "radiometric_bias": model_metrics["radiometric_bias"],
                    "homogeneous_residual_std": model_metrics["homogeneous_residual_std"],
                    "homogeneous_pixel_count": model_metrics["homogeneous_pixel_count"],
                    "peak_region_mae": model_metrics["peak_region_mae"],
                    "peak_max_abs_error": model_metrics["peak_max_abs_error"],
                    "bright_integral_abs_error": model_metrics["bright_integral_abs_error"],
                    "bright_integral_relative_error": model_metrics["bright_integral_relative_error"],
                    "false_bright_fraction": model_metrics["false_bright_fraction"],
                    "edge_status": model_metrics["edge_status"],
                    "edge_position_error_px": model_metrics["edge_position_error_px"],
                    "edge_amplitude_mae": model_metrics["edge_amplitude_mae"],
                    "edge_width_abs_error_px": model_metrics["edge_width_abs_error_px"],
                    "edge_direction_alignment": model_metrics["edge_direction_alignment"],
                    "edge_missing_fraction": model_metrics["edge_missing_fraction"],
                    "spurious_edge_fraction": model_metrics["spurious_edge_fraction"],
                    "inference_latency_ms": latency,
                }
                if set(row) != set(fieldnames):
                    raise RuntimeError("评价结果字段与冻结表头不一致")
                rows.append(row)
                per_group_seconds[group_id] = latency / 1000.0
            writer.append_batch(rows)
            rows_written += len(rows)
        row_count = writer.finalize()
    except Exception as exc:
        writer.abort()
        evaluation_manifest.update(
            {
                "status": "failed",
                "rows_written": rows_written,
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            }
        )
        _write_json(destination / "evaluation_manifest.json", evaluation_manifest)
        raise

    total_seconds = time.perf_counter() - started
    try:
        macs = estimate_convolution_macs(model, input_shape=(1, 1, 64, 64))
    except (ValueError, RuntimeError) as exc:
        macs = {"available": False, "reason": str(exc)}
    total_parameters, trainable_parameters = parameter_counts(model)
    runtime = {
        "method_id": method_id,
        "seed": int(seed),
        "cohort": cohort,
        "group_count": row_count,
        "wall_time_s": total_seconds,
        "mean_latency_ms_per_image": float(np.mean(list(per_group_seconds.values()), dtype=np.float64)),
        "device": str(model_device),
        "gpu": torch.cuda.get_device_name(model_device) if model_device.type == "cuda" else None,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(model_device)) if model_device.type == "cuda" else None,
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(model_device)) if model_device.type == "cuda" else None,
        "parameters_total": total_parameters,
        "parameters_trainable": trainable_parameters,
        "convolution_macs": macs,
        "checkpoint_freeze": freeze,
        "data_role": data_role,
        "data_conditions": _json_safe(dict(data.get("conditions", {}))),
        "group_ids_sha256": group_ids_sha256,
        "input_manifest_sha256": input_manifest_sha256,
        "input_array_sha256": dict(array_hashes),
        "evaluator_source_sha256": evaluation_sources,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(destination / "runtime.json", runtime)
    evaluation_manifest.update(
        {
            "status": "complete",
            "group_count_written": row_count,
            "per_group_metrics_sha256": _sha256(results_path),
            "runtime_sha256": _sha256(destination / "runtime.json"),
        }
    )
    _write_json(destination / "evaluation_manifest.json", evaluation_manifest)
    return runtime
