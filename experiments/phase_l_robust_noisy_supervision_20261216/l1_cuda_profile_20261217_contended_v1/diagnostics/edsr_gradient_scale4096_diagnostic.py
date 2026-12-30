from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shlex
import sys
from pathlib import Path

import numpy as np
import torch

from scripts.phase_l_cuda_profile import _model_for_trial, _preflight_gpu, _prediction


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def main() -> None:
    output = Path(__file__).resolve().parent / "edsr_gradient_scale4096_v1"
    if output.exists():
        raise FileExistsError(output)
    preflight = _preflight_gpu(allow_foreign_pids=(26469,))
    output.mkdir(parents=True, exist_ok=False)

    seed = 20261217
    batch_size = 8
    name = "EDSR-Joint"
    trial_seed = seed + batch_size * 101 + sum(name.encode("utf-8"))
    features = 32
    blocks = 8
    learning_rate = 3e-4
    warmup_steps = 2
    measured_steps = 8
    total_steps = warmup_steps + measured_steps

    (output / "command.txt").write_text(shlex.join([sys.executable, str(Path(__file__))]) + "\n", encoding="utf-8")
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda_build": torch.version.cuda,
            **preflight,
        },
    )

    torch.manual_seed(trial_seed)
    torch.cuda.manual_seed_all(trial_seed)
    shape = (1, 64, 64)
    bank_size = batch_size * 2
    cpu_generator = torch.Generator(device="cpu").manual_seed(trial_seed + 1)
    x_bank = torch.rand((bank_size, *shape), generator=cpu_generator, dtype=torch.float32)
    y_bank = torch.rand((bank_size, 1, 128, 128), generator=cpu_generator, dtype=torch.float32)
    device = torch.device("cuda:0")
    model = _model_for_trial(name, features=features, blocks=blocks).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, growth_interval=1_000_000, enabled=True)
    records: list[dict[str, object]] = []
    status = "complete"
    summary = {
        "trial": name,
        "trial_seed": trial_seed,
        "batch_size": batch_size,
        "features": features,
        "blocks": blocks,
        "learning_rate": learning_rate,
        "amp": "CUDA FP16 autocast + GradScaler init_scale=4096, growth_interval=1000000",
        "input_bank_sha256": hashlib.sha256(x_bank.numpy().tobytes(order="C")).hexdigest(),
        "target_bank_sha256": hashlib.sha256(y_bank.numpy().tobytes(order="C")).hexdigest(),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    write_json(output / "result.json", {**summary, "status": "running", "steps": records})

    for step in range(1, total_steps + 1):
        indices = torch.randint(bank_size, (batch_size,), generator=cpu_generator)
        inputs = x_bank[indices].to(device, non_blocking=True)
        targets = y_bank[indices].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            prediction = _prediction(model, inputs)
            loss = (prediction - targets).square().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        named_grads = [(key, value.grad.detach()) for key, value in model.named_parameters() if value.grad is not None]
        nonfinite_parameters = [key for key, grad in named_grads if not torch.isfinite(grad).all().item()]
        grad_square_f32 = sum(float(grad.float().square().sum().item()) for _, grad in named_grads)
        grad_square_f64 = sum(float(grad.double().square().sum().item()) for _, grad in named_grads)
        max_abs_grad = max(float(grad.abs().max().item()) for _, grad in named_grads)
        max_abs_is_finite = math.isfinite(max_abs_grad)
        record: dict[str, object] = {
            "step": step,
            "loss": finite_or_none(float(loss.detach().cpu())),
            "loss_is_finite": bool(torch.isfinite(loss).item()),
            "grad_scaler_scale_before_step": float(scaler.get_scale()),
            "nonfinite_gradient_parameters": nonfinite_parameters,
            "max_abs_gradient": finite_or_none(max_abs_grad),
            "max_abs_gradient_is_finite": max_abs_is_finite,
            "gradient_l2_from_float32_square_sum": math.sqrt(grad_square_f32) if np.isfinite(grad_square_f32) else None,
            "gradient_l2_from_float64_square_sum": math.sqrt(grad_square_f64) if np.isfinite(grad_square_f64) else None,
            "float32_square_sum_finite": bool(np.isfinite(grad_square_f32)),
            "float64_square_sum_finite": bool(np.isfinite(grad_square_f64)),
        }
        records.append(record)
        if nonfinite_parameters:
            status = "nonfinite_parameter_gradients"
            write_json(output / "result.json", {**summary, "status": status, "steps": records})
            break
        if not np.isfinite(grad_square_f32):
            status = "original_profile_float32_gradient_sum_nonfinite"
            write_json(output / "result.json", {**summary, "status": status, "steps": records})
            break
        if not np.isfinite(grad_square_f64):
            status = "float64_gradient_sum_nonfinite"
            write_json(output / "result.json", {**summary, "status": status, "steps": records})
            break
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        record["grad_scaler_scale_after_step"] = float(scaler.get_scale())
        write_json(output / "result.json", {**summary, "status": "running", "steps": records})
    write_json(
        output / "result.json",
        {
            **summary,
            "status": status,
            "steps": records,
        },
    )
    print(json.dumps({"status": status, "steps": records}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
