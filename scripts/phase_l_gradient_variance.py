"""固定输入批次下的 Phase L reference-draw 梯度方差诊断。"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_models import build_phase_l_model
from scripts.phase_l_runner import array_sha256, build_phase_l_role_arrays
from scripts.phase_l_training import load_phase_l_checkpoint, select_reference_targets


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期 JSON object：{path}")
    return value


def measure_gradient_draw_variance(
    model: nn.Module,
    inputs: torch.Tensor,
    reference_bank: torch.Tensor,
    *,
    reference_count: int,
    target_strategy: str,
    repeats: int,
    seed: int,
    device: str | torch.device,
) -> dict[str, float | int | str]:
    """固定输入样本，在不同 reference draw 下估计 MSE 梯度协方差迹。"""
    if repeats < 2:
        raise ValueError("repeats 必须至少为 2")
    if inputs.ndim != 4 or reference_bank.ndim != 5 or len(inputs) != len(reference_bank):
        raise ValueError("inputs/reference_bank 必须分别为 [B,1,H,W]/[B,R,1,H,W] 且批次一致")
    if target_strategy not in {"single_reference", "fixed_reference_mean", "dynamic_reference_mean"}:
        raise ValueError("target_strategy 无效")
    if not 1 <= reference_count <= reference_bank.shape[1]:
        raise ValueError("reference_count 超出 reference_bank")
    target_device = torch.device(device)
    model = model.to(target_device)
    model.eval()
    x = inputs.to(target_device, dtype=torch.float32)
    parameter_list = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameter_list:
        raise ValueError("model 没有可训练参数")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    mean_gradient: torch.Tensor | None = None
    squared_deviations: torch.Tensor | None = None
    gradient_norms: list[float] = []
    for draw_index in range(repeats):
        indices = torch.arange(len(x), dtype=torch.int64)
        if target_strategy == "dynamic_reference_mean":
            draw_strategy = target_strategy
        else:
            draw_strategy = target_strategy
        targets = select_reference_targets(
            reference_bank,
            indices,
            reference_count=reference_count,
            target_strategy=draw_strategy,
            generator=generator,
        ).to(target_device, dtype=torch.float32)
        model.zero_grad(set_to_none=True)
        model_output = model(x)
        prediction = getattr(model_output, "prediction", model_output)
        if not isinstance(prediction, torch.Tensor) or prediction.shape != targets.shape:
            raise ValueError("模型预测 shape 必须与本次监督目标一致")
        loss = torch.nn.functional.mse_loss(prediction.float(), targets)
        gradients = torch.autograd.grad(loss, parameter_list, allow_unused=False)
        gradient = torch.cat([value.detach().float().reshape(-1) for value in gradients])
        if not torch.isfinite(gradient).all().item():
            raise FloatingPointError("reference draw 梯度含 NaN/Inf")
        gradient_norms.append(float(torch.linalg.vector_norm(gradient).item()))
        if mean_gradient is None:
            mean_gradient = torch.zeros_like(gradient)
            squared_deviations = torch.zeros_like(gradient)
        assert squared_deviations is not None
        delta = gradient - mean_gradient
        mean_gradient.add_(delta / float(draw_index + 1))
        squared_deviations.add_(delta * (gradient - mean_gradient))
    assert mean_gradient is not None and squared_deviations is not None
    variance_per_parameter = squared_deviations / float(repeats - 1)
    norm_variance = float(np.var(gradient_norms, ddof=1))
    covariance_trace = float(variance_per_parameter.sum().item())
    return {
        "gradient_parameter_count": int(mean_gradient.numel()),
        "reference_draws": int(repeats),
        "gradient_covariance_trace": covariance_trace,
        "mean_parameter_variance": float(variance_per_parameter.mean().item()),
        "gradient_norm_mean": float(np.mean(gradient_norms)),
        "gradient_norm_sample_variance": norm_variance,
        "gradient_norm_sample_std": float(np.sqrt(norm_variance)),
    }


def analyze_l2_gradient_variance(
    matrix_dir: str | Path,
    output_json: str | Path,
    *,
    repeats: int = 64,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    root = Path(matrix_dir)
    destination = Path(output_json)
    if destination.exists():
        raise FileExistsError(destination)
    config_path = root / "matrix_config.json"
    dataset_path = root / "dataset_manifest.json"
    status_path = root / "matrix_status.json"
    results_path = root / "matrix_results.json"
    config = _read_json(config_path)
    dataset = _read_json(dataset_path)
    status = _read_json(status_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if config.get("protocol") != "L2 reference count v1" or status.get("status") != "complete":
        raise ValueError("梯度方差分析只接受 complete 的 L2 reference matrix")
    for item in (config, dataset, status):
        if item.get("test_set_accessed") is not False or item.get("test_set_used") is not False:
            raise ValueError("L2 test flags 必须为 false")
    if not isinstance(results, list) or len(results) != len(status.get("completed_runs", [])):
        raise ValueError("matrix_results 与 completed_runs 不匹配")
    train_manifest = dataset.get("roles", {}).get("train", {})
    group_ids = train_manifest.get("group_ids", [])
    if not group_ids or group_ids != list(phase_l_group_ids("train")):
        raise ValueError("当前诊断要求使用冻结的完整 L2 train cohort")
    train = build_phase_l_role_arrays(
        "train",
        reference_count=8,
        group_ids=group_ids,
        conditions=config.get("training_conditions", {}),
    )
    if array_sha256(train["input_lr"]) != train_manifest.get("array_sha256", {}).get("input_lr"):
        raise ValueError("重建的 L2 input_lr hash 与 dataset manifest 不匹配")
    if array_sha256(train["noisy_reference_hr"]) != train_manifest.get("array_sha256", {}).get("noisy_reference_hr"):
        raise ValueError("重建的 L2 reference-bank hash 与 dataset manifest 不匹配")
    if array_sha256(train["clean_hr"]) != train_manifest.get("array_sha256", {}).get("clean_hr"):
        raise ValueError("重建的 L2 clean-HR hash 与 dataset manifest 不匹配")
    if batch_size < 1 or batch_size > len(group_ids):
        raise ValueError("batch_size 超出 L2 train cohort")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，不能执行预登记的 GPU 梯度方差诊断")

    x = torch.from_numpy(train["input_lr"][:batch_size])
    noisy_bank = torch.from_numpy(train["noisy_reference_hr"][:batch_size])
    clean_bank = torch.from_numpy(train["clean_hr"][:batch_size, None])
    run_reports = []
    input_hashes = {
        path.name: _sha256(path)
        for path in (config_path, dataset_path, status_path, results_path)
    }
    for result in results:
        run_id = result.get("run_id")
        run_dir = root / "runs" / str(run_id)
        run_config_path = run_dir / "config.json"
        manifest_path = run_dir / "manifest.json"
        freeze_path = run_dir / "checkpoint_freeze.json"
        checkpoint_path = run_dir / "checkpoints" / "best.pt"
        for path in (run_config_path, manifest_path, freeze_path, checkpoint_path):
            if not path.is_file():
                raise FileNotFoundError(f"L2 梯度诊断缺少冻结文件：{path}")
            input_hashes[str(path.relative_to(root))] = _sha256(path)
        run_config = _read_json(run_config_path)
        manifest = _read_json(manifest_path)
        freeze = _read_json(freeze_path)
        if manifest.get("status") != "complete" or manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
            raise ValueError(f"L2 arm 状态或 test flags 无效：{run_dir}")
        if freeze.get("checkpoint_sha256") != manifest.get("checkpoint_sha256", {}).get("best.pt"):
            raise ValueError(f"L2 checkpoint freeze 与 manifest 不匹配：{run_dir}")
        model = build_phase_l_model(
            config["architecture"], features=int(config["features"]), blocks=int(config["blocks"])
        )
        load_phase_l_checkpoint(
            checkpoint_path,
            model,
            strict=True,
            expected_config_sha256=manifest.get("config_sha256"),
        )
        training_strategy = run_config["target_strategy"]
        if result.get("condition_id") == "clean_reference":
            bank = clean_bank
            strategy = "single_reference"
            count = 1
        else:
            bank = noisy_bank
            # 用同一训练 batch 与 M 随机抽取参考，测量参考抽样本身引入的梯度方差；
            # 这与该 arm 训练时使用固定还是动态目标分开记录。
            strategy = "dynamic_reference_mean"
            count = int(run_config["reference_count"])
        diagnostic = measure_gradient_draw_variance(
            model,
            x,
            bank,
            reference_count=count,
            target_strategy=strategy,
            repeats=repeats,
            seed=int(config["seed"]) + len(run_reports),
            device=device,
        )
        if strategy == "dynamic_reference_mean":
            diagnostic["variance_scope"] = "固定输入 batch 下，从该场景的 8 个独立参考随机抽取 M 个所致梯度方差"
        else:
            diagnostic["variance_scope"] = "固定输入 batch 与固定 target；数值重复性对照，不是 batch/epoch 梯度方差"
        run_reports.append({
            "run_id": run_id,
            "condition_id": result.get("condition_id"),
            "training_target_strategy": training_strategy,
            "diagnostic_target_strategy": strategy,
            "reference_count": count,
            **diagnostic,
        })

    report = {
        "status": "complete",
        "matrix_dir": str(root),
        "architecture": config.get("architecture"),
        "training_seed": config.get("seed"),
        "fixed_train_group_ids": group_ids[:batch_size],
        "fixed_batch_size": batch_size,
        "repeats": repeats,
        "precision": "FP32 gradient diagnostic, AMP disabled",
        "runs": run_reports,
        "inputs_sha256": input_hashes,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_set_accessed": False,
        "stress_set_accessed": False,
        "command": " ".join(sys.argv),
        "notes_zh": [
            "该统计只隔离固定 train 输入 batch 下随机抽样参考目标引入的梯度协方差，不等同于完整训练过程中 minibatch、模型状态或优化器噪声的总方差。",
            "固定参考目标组的重复梯度仅作为数值稳定性对照。",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="计算 L2 固定输入 batch 下的 reference-draw 梯度方差")
    parser.add_argument("--matrix-dir", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    report = analyze_l2_gradient_variance(
        args.matrix_dir,
        args.output_json,
        repeats=args.repeats,
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"完成 L2 梯度方差诊断：{len(report['runs'])} 个 arm，test flags 均为 false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
