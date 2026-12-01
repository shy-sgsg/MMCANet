"""在不读取诊断/筛选组的条件下估计 Task A CPU 更新速度。"""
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
from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_edsr, build_swinir


def main() -> None:
    parser = argparse.ArgumentParser(description="在训练组与选择组上校准 Task A CPU 训练时间")
    parser.add_argument("--output", required=True, help="尚不存在的校准输出目录")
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
        ("EDSR", lambda: build_edsr(scale=2, num_feat=16, num_blocks=4)),
        (
            "SwinIR",
            lambda: build_swinir(
                scale=2,
                img_size=32,
                embed_dim=16,
                depths=(2, 2),
                num_heads=(2, 2),
                window_size=4,
            ),
        ),
    )
    for index, (name, factory) in enumerate(factories):
        seed_everything(20261201 + index)
        model = factory()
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
                "config_hash": f"phase-g-task-a-calibration-{name.lower()}-v1",
            },
        )
        records.append(
            {
                "method": name,
                "updates": result["updates"],
                "batch_size": args.batch_size,
                "elapsed_seconds": result["elapsed_seconds"],
                "updates_per_second": result["updates_per_second"],
                "parameter_count": result["parameter_count"],
                "selection_groups_used": 16,
            }
        )
    write_json_new(
        run_dir / "timing_preflight.json",
        {
            "protocol": "phase_g_task_a_v1",
            "calibration_groups": list(range(64)),
            "selection_groups": list(range(512, 528)),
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
    print(f"CPU 计时预检已写入：{run_dir / 'timing_preflight.json'}")
    for record in records:
        print(
            f"{record['method']}：{record['updates']} 次更新，"
            f"{record['elapsed_seconds']:.2f} 秒，"
            f"{record['updates_per_second']:.3f} 次/秒"
        )


if __name__ == "__main__":
    main()
