"""JR6 首次梯度溢出复核与 batch32 显存预检。"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.phase_i_structure_speckle_20261202_code import phase_i_data
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import (
    _torch_gamma,
    compute_loss_components,
    make_model,
)
from scripts.phase_jr6_te1 import (
    DEFAULT_OUTPUT_ROOT,
    PROTOCOL_PATH,
    _environment_record,
    _sha256_file,
    group_ids_for_role,
    load_jr6_protocol,
    verify_data_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
FAILURE_RUN = DEFAULT_OUTPUT_ROOT / "runs/M0_seed_202612041"
OUTPUT_PATH = DEFAULT_OUTPUT_ROOT / "amp_preflight_v1r1.json"


def _m0_loss(model: Any, target: Any, observation: Any) -> Any:
    import torch

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        prediction = model(observation)
        return compute_loss_components(prediction.float(), target.float())["pixel"]


def _failure_batch(train_bank: np.ndarray, *, seed: int, step: int, batch_size: int, looks: list[int], device: Any):
    import torch

    rng = np.random.default_rng(phase_i_data.derive_seed(f"phase-i-train-selection:{seed}:{len(train_bank)}"))
    rows = None
    for _ in range(step):
        rows = rng.integers(0, len(train_bank), size=batch_size, endpoint=False)
    assert rows is not None
    batch_looks = np.asarray(
        [looks[(step * batch_size + index) % len(looks)] for index in range(batch_size)],
        dtype=np.int64,
    )
    target = torch.from_numpy(np.asarray(train_bank[rows], dtype=np.float32)).to(device)
    clean_lr = phase_i_data.torch_forward_operator(target)
    seed_key = (
        f"phase-i-online-noise:{seed}:{step}:"
        + ",".join(map(str, rows.tolist()))
        + ":"
        + ",".join(map(str, batch_looks.tolist()))
    )
    look_tensor = torch.as_tensor(batch_looks, device=device, dtype=torch.float32).view(-1, 1, 1, 1)
    noise = _torch_gamma(look_tensor.expand_as(clean_lr), phase_i_data.derive_seed(seed_key), device) / look_tensor
    return rows.tolist(), batch_looks.tolist(), target, clean_lr * noise


def run_preflight(output_path: Path = OUTPUT_PATH) -> dict[str, Any]:
    import torch

    protocol = load_jr6_protocol()
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(output_path)
    if not torch.cuda.is_available():
        raise RuntimeError("JR6 AMP 预检要求已授权的 CUDA 设备")
    data_manifest = verify_data_manifest(DEFAULT_OUTPUT_ROOT, payload_roles={"train"})
    train_cohort = protocol["data_contract"]["cohorts"]["train"]
    train_bank = np.load(
        DEFAULT_OUTPUT_ROOT / "data" / data_manifest["cohorts"]["train"]["scene_bank"],
        mmap_mode="r",
        allow_pickle=False,
    )
    checkpoint_path = FAILURE_RUN / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("step") != 9000:
        raise ValueError("失败 run 的 best checkpoint 不符合已观察到的 step 9000")
    model_kwargs = {
        "model_name": "edsr",
        "conditioned": False,
        "channels": int(protocol["training"]["channels"]),
        "blocks": int(protocol["training"]["blocks"]),
        "multiscale": bool(protocol["training"]["multiscale"]),
        "dual_branch": bool(protocol["training"]["dual_branch"]),
        "embed_dim": int(protocol["training"]["embed_dim"]),
    }
    model = make_model(**model_kwargs).to("cuda")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.train()
    rows, batch_looks, target, observation = _failure_batch(
        train_bank,
        seed=202612041,
        step=10260,
        batch_size=8,
        looks=protocol["data_contract"]["looks"],
        device=torch.device("cuda"),
    )
    failure_scale_probe = []
    for scale in (32768.0, 65536.0, 131072.0):
        model.zero_grad(set_to_none=True)
        loss = _m0_loss(model, target, observation)
        (loss * scale).backward()
        grad = dict(model.named_parameters())["network.conv_last.bias"].grad
        failure_scale_probe.append({
            "scale": scale,
            "loss": float(loss.detach().cpu()),
            "gradient_finite": bool(torch.isfinite(grad).all()),
            "gradient_nonfinite_elements": int((~torch.isfinite(grad)).sum().item()),
            "gradient_abs_max": float(torch.nan_to_num(grad.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).abs().max().cpu()),
        })

    free_before = int(torch.cuda.mem_get_info(0)[0])
    batch_memory = []
    for batch_size in (8, 16, int(protocol["training"]["batch_size"])):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        rng = np.random.default_rng(2026120400 + batch_size)
        row_ids = rng.integers(0, len(train_bank), size=batch_size, endpoint=False)
        current_target = torch.from_numpy(np.asarray(train_bank[row_ids], dtype=np.float32)).to("cuda")
        current_looks = [protocol["data_contract"]["looks"][index % 4] for index in range(batch_size)]
        clean_lr = phase_i_data.torch_forward_operator(current_target)
        look_tensor = torch.as_tensor(current_looks, device="cuda", dtype=torch.float32).view(-1, 1, 1, 1)
        noise = _torch_gamma(look_tensor.expand_as(clean_lr), 2026120400 + batch_size, torch.device("cuda")) / look_tensor
        current_observation = clean_lr * noise
        current_model = make_model(**model_kwargs).to("cuda")
        current_model.train()
        optimizer = torch.optim.Adam(current_model.parameters(), lr=float(protocol["training"]["learning_rate"]))
        current_loss = _m0_loss(current_model, current_target, current_observation)
        scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=float(protocol["training"]["amp_initial_scale"]),
            growth_interval=int(protocol["training"]["amp_growth_interval"]),
        )
        scaler.scale(current_loss).backward()
        scaler.unscale_(optimizer)
        finite = all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
            for parameter in current_model.parameters()
        )
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        batch_memory.append({
            "batch_size": batch_size,
            "finite_gradients": finite,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        })
        del current_model, current_target, current_observation, clean_lr, noise, optimizer, scaler, current_loss
        torch.cuda.empty_cache()

    diagnostic = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256_file(PROTOCOL_PATH),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "failure_attempt": str(FAILURE_RUN.relative_to(ROOT)),
        "failure_checkpoint_sha256": _sha256_file(checkpoint_path),
        "failure_checkpoint_step": int(checkpoint["step"]),
        "failure_batch": {
            "seed": 202612041,
            "update": 10260,
            "batch_size": 8,
            "train_group_ids": [group_ids_for_role(train_cohort["group_role"])[row] for row in rows],
            "look_values": batch_looks,
            "same_train_rng_rows_reconstructed": rows,
            "model_state_is_best_selection_checkpoint_not_exact_failure_step": True,
        },
        "failure_scale_probe": failure_scale_probe,
        "gpu_free_memory_before_batch_probe_bytes": free_before,
        "batch_memory_probe": batch_memory,
        "environment": _environment_record(torch),
        "data_manifest_sha256": _sha256_file(DEFAULT_OUTPUT_ROOT / "data_manifest.json"),
        "screen_data_used": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    diagnostic["scale_hypothesis_reproduced"] = bool(
        next(row for row in failure_scale_probe if row["scale"] == 32768.0)["gradient_finite"]
        and not next(row for row in failure_scale_probe if row["scale"] == 131072.0)["gradient_finite"]
    )
    diagnostic["batch32_memory_preflight_pass"] = bool(
        batch_memory[-1]["finite_gradients"]
        and batch_memory[-1]["peak_cuda_allocated_bytes"] < int(free_before * 0.7)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(diagnostic, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return diagnostic


if __name__ == "__main__":
    result = run_preflight()
    print(json.dumps({
        "scale_hypothesis_reproduced": result["scale_hypothesis_reproduced"],
        "batch32_memory_preflight_pass": result["batch32_memory_preflight_pass"],
        "batch_memory_probe": result["batch_memory_probe"],
    }, ensure_ascii=False))
