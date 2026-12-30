"""Phase L L1 GPU batch 显存与训练步吞吐预检。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from scripts.phase_l_models import build_dn_sr_stages, build_phase_l_model
from scripts.phase_l_training import PHASE_L_AMP_GROWTH_INTERVAL, PHASE_L_AMP_INIT_SCALE


_TRIALS = (
    ("Direct-HR", "direct_hr", (1, 64, 64), (1, 128, 128)),
    ("EDSR-Joint", "edsr_joint", (1, 64, 64), (1, 128, 128)),
    ("DN→SR-stage1", "dn_sr_stage1", (1, 64, 64), (1, 64, 64)),
    ("DN→SR-stage2", "dn_sr_stage2", (1, 64, 64), (1, 128, 128)),
)

# These two GNOME UI processes reserve a small C+G context on this workstation.
# They are recorded in the profile manifest but do not represent a competing
# model-training job. Unknown process names remain blocking by default.
_DESKTOP_GRAPHICS_PROCESS_NAMES = frozenset({"nautilus", "resources"})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _nvidia_smi_rows(query: str) -> list[str]:
    result = subprocess.run(
        ["nvidia-smi", query, "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def _classify_compute_process_rows(
    rows: list[str], *, current_pid: int
) -> dict[str, list[str]]:
    desktop_graphics: list[str] = []
    foreign_compute: list[str] = []
    for row in rows:
        fields = next(csv.reader([row], skipinitialspace=True))
        if len(fields) < 3 or not fields[0].strip().isdigit():
            raise RuntimeError(f"无法识别 nvidia-smi 计算进程记录：{row!r}")
        pid = int(fields[0].strip())
        process_name = Path(fields[1].strip()).name.lower()
        if pid == current_pid:
            continue
        if process_name in _DESKTOP_GRAPHICS_PROCESS_NAMES:
            desktop_graphics.append(row)
        else:
            foreign_compute.append(row)
    return {
        "desktop_graphics_process_rows": desktop_graphics,
        "foreign_compute_process_rows": foreign_compute,
    }


def _process_command(pid: int) -> str:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "args="],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    return result.stdout.strip() if result.returncode == 0 else ""


def _preflight_gpu(*, allow_foreign_pids: tuple[int, ...] = ()) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，拒绝运行 GPU profile")
    rows = _nvidia_smi_rows("--query-compute-apps=pid,process_name,used_memory")
    process_classes = _classify_compute_process_rows(rows, current_pid=os.getpid())
    foreign_rows = process_classes["foreign_compute_process_rows"]
    allowed_foreign: list[dict[str, Any]] = []
    blocked_foreign: list[str] = []
    allowed = set(allow_foreign_pids)
    for row in foreign_rows:
        fields = next(csv.reader([row], skipinitialspace=True))
        pid = int(fields[0].strip())
        if pid not in allowed:
            blocked_foreign.append(row)
            continue
        command = _process_command(pid)
        if "scripts/score_d2a_r10.py" not in command:
            blocked_foreign.append(row)
            continue
        allowed_foreign.append({"nvidia_smi_row": row, "command": command})
    if blocked_foreign:
        raise RuntimeError(f"GPU 上仍有未授权计算进程，拒绝并发 profile：{blocked_foreign}")
    utilization_rows = _nvidia_smi_rows(
        "--query-gpu=name,utilization.gpu,memory.total,memory.used,memory.free"
    )
    if len(utilization_rows) != 1:
        raise RuntimeError(f"预期单卡 GPU，实际 nvidia-smi 返回 {len(utilization_rows)} 行")
    torch.cuda.set_device(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    return {
        "nvidia_smi_gpu_row": utilization_rows[0],
        "nvidia_smi_compute_process_rows": rows,
        "desktop_graphics_process_rows_ignored": process_classes[
            "desktop_graphics_process_rows"
        ],
        "foreign_compute_process_rows": foreign_rows,
        "allowed_foreign_compute_processes": allowed_foreign,
        "contention_detected": bool(foreign_rows),
        "torch_device_name": torch.cuda.get_device_name(0),
        "torch_device_total_memory_bytes": int(total_bytes),
        "torch_device_free_memory_bytes_before": int(free_bytes),
        "foreign_compute_process_count": len(foreign_rows),
    }


def _model_for_trial(name: str, *, features: int, blocks: int) -> nn.Module:
    if name in {"Direct-HR", "EDSR-Joint"}:
        return build_phase_l_model(name, features=features, blocks=blocks)
    if name == "DN→SR-stage1":
        denoiser, _ = build_dn_sr_stages(features=features, blocks=blocks)
        return denoiser
    if name == "DN→SR-stage2":
        _, super_resolver = build_dn_sr_stages(features=features, blocks=blocks)
        return super_resolver
    raise ValueError(f"未知 profile trial：{name}")


def _prediction(model: nn.Module, values: torch.Tensor) -> torch.Tensor:
    output = model(values)
    prediction = getattr(output, "prediction", output)
    if not isinstance(prediction, torch.Tensor) or prediction.ndim != 4 or prediction.shape[1] != 1:
        raise ValueError("profile prediction 必须是 [B,1,H,W] Tensor")
    return prediction.float()


def _one_trial(
    *,
    name: str,
    batch_size: int,
    features: int,
    blocks: int,
    warmup_steps: int,
    measured_steps: int,
    seed: int,
    learning_rate: float,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    trial_seed = int(seed + batch_size * 101 + sum(name.encode("utf-8")))
    torch.manual_seed(trial_seed)
    torch.cuda.manual_seed_all(trial_seed)
    shape_record = next(item for item in _TRIALS if item[0] == name)
    _, _, input_chw, target_chw = shape_record
    bank_size = batch_size * 2
    cpu_generator = torch.Generator(device="cpu").manual_seed(trial_seed + 1)
    x_bank = torch.rand((bank_size, *input_chw), generator=cpu_generator, dtype=torch.float32)
    y_bank = torch.rand((bank_size, *target_chw), generator=cpu_generator, dtype=torch.float32)
    x_sha = hashlib.sha256(x_bank.numpy().tobytes(order="C")).hexdigest()
    y_sha = hashlib.sha256(y_bank.numpy().tobytes(order="C")).hexdigest()
    model = _model_for_trial(name, features=features, blocks=blocks).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, warmup_steps + measured_steps)
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=PHASE_L_AMP_INIT_SCALE,
        growth_interval=PHASE_L_AMP_GROWTH_INTERVAL,
        enabled=True,
    )
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    initial_free, _ = torch.cuda.mem_get_info(device)

    def update() -> float:
        indices = torch.randint(bank_size, (batch_size,), generator=cpu_generator)
        inputs = x_bank[indices].to(device, non_blocking=True)
        targets = y_bank[indices].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            prediction = _prediction(model, inputs)
            if prediction.shape != targets.shape:
                raise ValueError(
                    f"{name} 输出形状 {tuple(prediction.shape)} 与目标 {tuple(targets.shape)} 不一致"
                )
            loss = (prediction - targets).square().mean()
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{name} profile loss 非有限")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_square = sum(
            float(parameter.grad.detach().float().square().sum().item())
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        if not np.isfinite(grad_square):
            raise FloatingPointError(f"{name} profile gradient 非有限")
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        return float(loss.detach().cpu())

    try:
        for _ in range(warmup_steps):
            update()
        latencies: list[float] = []
        losses: list[float] = []
        for _ in range(measured_steps):
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            losses.append(update())
            torch.cuda.synchronize(device)
            latencies.append(time.perf_counter() - started)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        final_free, _ = torch.cuda.mem_get_info(device)
        mean_latency = statistics.mean(latencies)
        return {
            "status": "complete",
            "trial": name,
            "batch_size": int(batch_size),
            "input_chw": list(input_chw),
            "target_chw": list(target_chw),
            "features": int(features),
            "blocks": int(blocks),
            "warmup_steps": int(warmup_steps),
            "measured_steps": int(measured_steps),
            "seed": trial_seed,
            "synthetic_input_bank_sha256": x_sha,
            "synthetic_target_bank_sha256": y_sha,
            "mean_step_time_s": float(mean_latency),
            "median_step_time_s": float(statistics.median(latencies)),
            "updates_per_second": float(1.0 / mean_latency),
            "images_per_second": float(batch_size / mean_latency),
            "loss_last": losses[-1],
            "peak_allocated_bytes": peak_allocated,
            "peak_reserved_bytes": peak_reserved,
            "free_memory_bytes_before_trial": int(initial_free),
            "free_memory_bytes_after_trial": int(final_free),
            "optimizer": "Adam",
            "amp": "CUDA FP16 autocast + GradScaler",
            "grad_scaler_init_scale": PHASE_L_AMP_INIT_SCALE,
            "grad_scaler_growth_interval": PHASE_L_AMP_GROWTH_INTERVAL,
            "data_transfer": "CPU mini-bank batch selection and H2D copy included; degradation generation excluded",
        }
    finally:
        del scaler, scheduler, optimizer, model, x_bank, y_bank
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def run_cuda_profile(
    *,
    output_dir: str | Path,
    batch_sizes: tuple[int, ...] = (8, 16, 32, 64),
    warmup_steps: int = 2,
    measured_steps: int = 8,
    seed: int = 20261216,
    features: int = 32,
    blocks: int = 8,
    learning_rate: float = 3e-4,
    allow_foreign_pids: tuple[int, ...] = (),
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    if not batch_sizes or any(isinstance(value, bool) or value < 1 for value in batch_sizes):
        raise ValueError("batch_sizes 必须是正整数序列")
    if len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch_sizes 不得重复")
    if warmup_steps < 1 or measured_steps < 2:
        raise ValueError("至少需要 1 个 warmup 与 2 个计时更新")

    preflight = _preflight_gpu(allow_foreign_pids=allow_foreign_pids)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    config = {
        "protocol": "Phase L CUDA batch capacity profile v1",
        "batch_sizes": list(batch_sizes),
        "trials": [row[0] for row in _TRIALS],
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "seed": seed,
        "features": features,
        "blocks": blocks,
        "learning_rate": learning_rate,
        "allow_foreign_compute_pids": list(allow_foreign_pids),
        "optimizer": "Adam",
        "amp": "CUDA FP16 autocast + GradScaler",
        "grad_scaler_init_scale": PHASE_L_AMP_INIT_SCALE,
        "grad_scaler_growth_interval": PHASE_L_AMP_GROWTH_INTERVAL,
        "data_transfer_included": True,
        "degradation_generation_included": False,
        "profile_only_no_evaluation_or_gate": True,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(output / "config.json", config)
    command_parts = [
        sys.executable,
        "-m",
        "scripts.phase_l_cuda_profile",
        "--output-dir",
        str(output),
        "--batch-sizes",
        *[str(value) for value in batch_sizes],
        "--warmup-steps",
        str(warmup_steps),
        "--measured-steps",
        str(measured_steps),
        "--seed",
        str(seed),
        "--features",
        str(features),
        "--blocks",
        str(blocks),
        "--learning-rate",
        str(learning_rate),
    ]
    for pid in allow_foreign_pids:
        command_parts.extend(["--allow-foreign-pid", str(pid)])
    (output / "command.txt").write_text(shlex.join(command_parts) + "\n", encoding="utf-8")
    _write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            **preflight,
        },
    )
    source_root = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/phase_l_cuda_profile.py",
        "scripts/phase_l_models.py",
        "scripts/phase_l_training.py",
        "scripts/phase_l_runner.py",
        "scripts/phase_k_models.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py",
    )
    _write_json(
        output / "source_hashes.json",
        {name: _sha256_file(source_root / name) for name in sources if (source_root / name).is_file()},
    )
    results: list[dict[str, Any]] = []
    _write_json(output / "status.json", {"status": "running", "completed_trials": 0})
    for batch_size in batch_sizes:
        for (name, _, _, _) in _TRIALS:
            try:
                trial_result = _one_trial(
                    name=name,
                    batch_size=int(batch_size),
                    features=features,
                    blocks=blocks,
                    warmup_steps=warmup_steps,
                    measured_steps=measured_steps,
                    seed=seed,
                    learning_rate=learning_rate,
                )
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                trial_result = {
                    "status": "cuda_oom",
                    "trial": name,
                    "batch_size": int(batch_size),
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
            except Exception as exc:
                failure = {
                    "status": "failed",
                    "completed_trials": len(results),
                    "failed_trial": name,
                    "batch_size": int(batch_size),
                    "exception_type": type(exc).__name__,
                    "exception": str(exc),
                    "test_set_accessed": False,
                    "test_set_used": False,
                }
                _write_json(output / "status.json", failure)
                _write_json(output / "results.json", results)
                raise
            results.append(trial_result)
            _write_json(output / "results.json", results)
            _write_json(
                output / "status.json",
                {"status": "running", "completed_trials": len(results), "total_trials": len(batch_sizes) * len(_TRIALS)},
            )
    result = {
        "status": "complete",
        "results_count": len(results),
        "results": results,
        "preflight": preflight,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(output / "results.json", result)
    _write_json(output / "status.json", {"status": "complete", "results_count": len(results)})
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase L CUDA batch 吞吐和峰值显存预检")
    parser.add_argument("--output-dir", required=True, help="新的唯一结果目录")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=(8, 16, 32, 64))
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measured-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument(
        "--allow-foreign-pid",
        action="append",
        type=int,
        default=[],
        help="仅放行命令行含 scripts/score_d2a_r10.py 的指定 PID；负载会完整记入 manifest，步时仅代表争用环境",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_cuda_profile(
        output_dir=args.output_dir,
        batch_sizes=tuple(args.batch_sizes),
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
        seed=args.seed,
        features=args.features,
        blocks=args.blocks,
        learning_rate=args.learning_rate,
        allow_foreign_pids=tuple(args.allow_foreign_pid),
    )
    completed = sum(item["status"] == "complete" for item in result["results"])
    oom = sum(item["status"] == "cuda_oom" for item in result["results"])
    contention = bool(result.get("preflight", {}).get("contention_detected"))
    mode = "争用环境" if contention else "空闲环境"
    print(f"CUDA 容量预检完成（{mode}）：成功 {completed} 项，CUDA OOM {oom} 项；未访问 evaluation/test 数据。")


if __name__ == "__main__":
    main()
