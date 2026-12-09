"""用原始 M0 seed 重放首次梯度失败，并记录反向梯度尺度。"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.phase_i_structure_speckle_20261202_code import phase_i_data, phase_i_training
from scripts.phase_jr6_te1 import (
    DEFAULT_OUTPUT_ROOT,
    SOURCE_FILES,
    SOURCE_ROOT,
    _environment_record,
    _sha256_file,
    group_ids_for_role,
)


ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = DEFAULT_OUTPUT_ROOT / "runs"
RUN_DIR = RUNS_ROOT / "M0_seed_202612041_attempt_03"
TRACE_PATH = DEFAULT_OUTPUT_ROOT / "gradient_trace_failure_replay_v2.jsonl"
TARGET_FAILURE_STEP = 10260


def run_replay() -> dict[str, Any]:
    import torch

    if RUN_DIR.exists():
        raise FileExistsError(RUN_DIR)
    protocol_path = ROOT / "protocols/mmcanet_phase_j/jr6_te1_independent_replication_v1.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output_data = json.loads((DEFAULT_OUTPUT_ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    train_cohort = protocol["data_contract"]["cohorts"]["train"]
    selection_cohort = protocol["data_contract"]["cohorts"]["selection"]
    data_root = DEFAULT_OUTPUT_ROOT / "data"
    train_bank = np.load(data_root / output_data["cohorts"]["train"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection_bank = np.load(data_root / output_data["cohorts"]["selection"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection_noise = np.load(data_root / output_data["cohorts"]["selection"]["fixed_noise_bank"], mmap_mode="r", allow_pickle=False)
    original_make_model = phase_i_training.make_model
    original_backward = torch.Tensor.backward
    counter = {"step": 0}
    model_holder: dict[str, Any] = {}
    trace_stream: Any | None = None

    def instrumented_make_model(*args: Any, **kwargs: Any):
        nonlocal trace_stream
        if trace_stream is None:
            trace_stream = TRACE_PATH.open("x", encoding="utf-8")
        model = original_make_model(*args, **kwargs)
        model_holder["model"] = model
        return model

    def instrumented_backward(tensor: Any, *args: Any, **kwargs: Any):
        result = original_backward(tensor, *args, **kwargs)
        counter["step"] += 1
        step = counter["step"]
        if step < TARGET_FAILURE_STEP - 4 or step > TARGET_FAILURE_STEP:
            return result
        parameter = dict(model_holder["model"].named_parameters())["network.conv_last.bias"]
        gradient = parameter.grad
        import torch

        if gradient is None:
            record = {"parameter": "network.conv_last.bias", "missing": True}
        else:
            finite = torch.isfinite(gradient)
            record = {
                "parameter": "network.conv_last.bias",
                "dtype": str(gradient.dtype),
                "finite": bool(finite.all()),
                "nonfinite_elements": int((~finite).sum().item()),
                "max_abs_scaled_gradient": float(
                    torch.nan_to_num(gradient.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
                    .abs().max().item()
                ),
            }
        trace_stream.write(json.dumps({"step": step, "parameters": [record]}, ensure_ascii=False, sort_keys=True) + "\n")
        trace_stream.flush()
        return result

    phase_i_training.make_model = instrumented_make_model
    torch.Tensor.backward = instrumented_backward
    failure: dict[str, Any] | None = None
    try:
        phase_i_training.train_model(
            run_dir=RUN_DIR,
            train_bank=train_bank,
            train_group_ids=group_ids_for_role(train_cohort["group_role"]),
            selection_bank=selection_bank,
            selection_fixed_noise=selection_noise,
            seed=202612041,
            updates=TARGET_FAILURE_STEP,
            batch_size=8,
            learning_rate=float(protocol["training"]["learning_rate"]),
            model_name=str(protocol["training"]["model"]),
            loss_name="pixel",
            loss_weights={},
            look_levels=protocol["data_contract"]["looks"],
            online_noise=True,
            conditioned=False,
            channels=int(protocol["training"]["channels"]),
            blocks=int(protocol["training"]["blocks"]),
            multiscale=bool(protocol["training"]["multiscale"]),
            dual_branch=bool(protocol["training"]["dual_branch"]),
            embed_dim=int(protocol["training"]["embed_dim"]),
            selection_every=1000,
            device="cuda",
            use_amp=True,
            amp_initial_scale=32768.0,
            amp_growth_interval=5000,
            warmup_updates=500,
            schedule_horizon_updates=40000,
        )
    except Exception as error:
        failure_path = RUN_DIR / "failure.json"
        if failure_path.is_file():
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
        else:
            failure = {"error_type": type(error).__name__, "error": str(error)}
    finally:
        phase_i_training.make_model = original_make_model
        torch.Tensor.backward = original_backward
        if trace_stream is not None:
            trace_stream.close()

    trace_rows = (
        [json.loads(line) for line in TRACE_PATH.read_text(encoding="utf-8").splitlines() if line]
        if TRACE_PATH.is_file()
        else []
    )
    summary = {
        "schema_version": "1.0",
        "protocol_id": "PHASE-JR6-AMP-FAILURE-REPLAY-DEBUG",
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_protocol_id": protocol["protocol_id"],
        "source_protocol_sha256": _sha256_file(protocol_path),
        "source_code_sha256": {name: _sha256_file(SOURCE_ROOT / name) for name in SOURCE_FILES},
        "replay_run_dir": str(RUN_DIR.relative_to(ROOT)),
        "gradient_trace_path": str(TRACE_PATH.relative_to(ROOT)),
        "replay_update_target": TARGET_FAILURE_STEP,
        "replayed_update_count": counter["step"],
        "failure": failure,
        "gradient_trace": trace_rows,
        "training_batch_size": 8,
        "amp_initial_scale": 32768,
        "amp_growth_interval": 5000,
        "selection_accessed_through_update": min(TARGET_FAILURE_STEP, (TARGET_FAILURE_STEP // 1000) * 1000),
        "screen_data_used": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "environment": _environment_record(torch),
    }
    with (RUN_DIR / "replay_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return summary


if __name__ == "__main__":
    result = run_replay()
    print(json.dumps({
        "replayed_update_count": result["replayed_update_count"],
        "failure_type": result["failure"].get("failure_type", result["failure"].get("error_type")),
        "failure_scale": result["failure"].get("amp_scale_at_failure"),
        "nonfinite_gradient_names": result["failure"].get("nonfinite_gradient_parameter_names", []),
        "trace_steps": [row["step"] for row in result["gradient_trace"]],
    }, ensure_ascii=False))
