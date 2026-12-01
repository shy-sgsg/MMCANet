"""在 train/selection 组上校准 M2/M3 CPU 更新速度，不访问 diagnostic/screen。"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import torch

from experiments.phase_g_sar_jdsr_20261201.runner import (
    create_unique_run_dir,
    fit_supervised,
    materialize_group_tensors,
    seed_everything,
    write_json_new,
)
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    build_m2_single_path,
    build_m3_multiscale,
    parameter_counts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="校准 M2/M3 CPU 更新速度")
    parser.add_argument("--output", required=True, help="尚不存在的唯一输出目录")
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.updates < 1 or args.batch_size < 1:
        raise SystemExit("updates 和 batch-size 必须为正整数")
    run_dir = create_unique_run_dir(args.output)
    torch.set_num_threads(6)
    train = materialize_group_tensors(tuple(range(64)), looks=4)
    selection = materialize_group_tensors(tuple(range(512, 528)), looks=4)
    records = []
    factories = (
        ("M2_single_path", lambda: build_m2_single_path(num_feat=24, num_blocks=8)),
        ("M3_multiscale", lambda: build_m3_multiscale(num_feat=24, num_blocks=7)),
    )
    for index, (name, factory) in enumerate(factories):
        seed_everything(20261201 + index)
        model = factory()
        params, _ = parameter_counts(model)
        result = fit_supervised(
            model,
            train["y"],
            train["x"],
            selection_inputs=selection["y"],
            selection_targets=selection["x"],
            config={
                "updates": args.updates,
                "batch_size": args.batch_size,
                "learning_rate": 0.0003,
                "eval_every": args.updates,
                "seed": 20261201 + index,
                "config_hash": f"phase-g-task-a-preflight-{name}-v1",
            },
        )
        records.append(
            {
                "method": name,
                "updates": args.updates,
                "batch_size": args.batch_size,
                "parameters": params,
                "elapsed_seconds": result["elapsed_seconds"],
                "updates_per_second": result["updates_per_second"],
                "estimated_5000_updates_seconds": 5000 / result["updates_per_second"],
                "selection_groups_used": 16,
            }
        )
    write_json_new(
        run_dir / "candidate_timing_preflight.json",
        {
            "protocol_id": "phase_g_task_a_candidates_v1",
            "training_group_id_range_exclusive": [0, 64],
            "selection_group_id_range_exclusive": [512, 528],
            "diagnostic_and_screen_accessed": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "confirmation_payload_accessed": False,
            "confirmation_payload_used": False,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(),
                "cuda_available": torch.cuda.is_available(),
            },
            "results": records,
        },
    )
    print(f"候选 CPU 计时预检已写入：{run_dir / 'candidate_timing_preflight.json'}")
    for record in records:
        print(
            f"{record['method']}：{record['updates_per_second']:.3f} 次/秒，"
            f"预计 5000 次更新 {record['estimated_5000_updates_seconds']:.1f} 秒"
        )


if __name__ == "__main__":
    main()
