"""对已完成基线的 64 个 diagnostic 组追加空间频率误差分解。"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_g_sar_jdsr_20261201.diagnostic_analysis import diagnostic_frequency_rows
from experiments.phase_g_sar_jdsr_20261201.run_baselines import _sha256
from experiments.phase_g_sar_jdsr_20261201.runner import (
    materialize_group_tensors,
    predict_tensor,
    write_csv_new,
    write_json_new,
    bicubic_predictor,
    lee_bicubic_predictor,
)
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    DenoiseThenSR,
    SRThenDenoise,
    build_edsr,
    build_swinir,
)


def _load_stage(run_dir: Path, name: str, model: torch.nn.Module) -> torch.nn.Module:
    path = run_dir / "checkpoints" / name / "selected_best.pt"
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model


def analyze(run_dir: str | Path) -> Path:
    run_path = Path(run_dir)
    manifest = json.loads((run_path / "baseline_run_manifest.json").read_text(encoding="utf-8"))
    if manifest["screen_predictions_generated"] or manifest["screen_metrics_accessed"]:
        raise ValueError("baseline manifest reports screen access; diagnostic-only analysis is refused")
    torch.set_num_threads(6)
    edsr_joint = _load_stage(run_path, "EDSR_joint", build_edsr(scale=2, num_feat=16, num_blocks=4))
    swin_joint = _load_stage(
        run_path,
        "SwinIR_joint",
        build_swinir(scale=2, img_size=32, embed_dim=16, depths=(2, 2), num_heads=(2, 2), window_size=4),
    )
    dn = _load_stage(run_path, "DN_then_SR_denoiser", build_edsr(scale=1, num_feat=16, num_blocks=4))
    dn_sr = _load_stage(run_path, "DN_then_SR_super_resolver", build_edsr(scale=2, num_feat=16, num_blocks=4))
    sr_dn_sr = _load_stage(run_path, "SR_then_DN_reconstructor", build_edsr(scale=2, num_feat=16, num_blocks=4))
    sr_dn_dn = _load_stage(run_path, "SR_then_DN_denoiser", build_edsr(scale=1, num_feat=16, num_blocks=4))
    models = {
        "EDSR_joint": edsr_joint,
        "SwinIR_joint": swin_joint,
        "DN_then_SR": DenoiseThenSR(dn, dn_sr).eval(),
        "SR_then_DN": SRThenDenoise(sr_dn_sr, sr_dn_dn).eval(),
    }
    data = materialize_group_tensors(tuple(range(576, 640)), looks=4)
    predictors = {
        "bicubic": bicubic_predictor,
        "lee_bicubic": lambda y: lee_bicubic_predictor(y, looks=4),
        **{name: (lambda y, model=model: predict_tensor(model, y)) for name, model in models.items()},
    }
    rows = diagnostic_frequency_rows(data, predictors)
    write_csv_new(run_path / "diagnostic_frequency_per_group.csv", rows)

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["scene_type"])].append(row)
    summary = []
    for (method, scene_type), records in sorted(grouped.items()):
        summary.append(
            {
                "method": method,
                "scene_type": scene_type,
                "groups": len(records),
                "mean_low_frequency_mae": float(np.mean([row["low_frequency_mae"] for row in records])),
                "mean_high_frequency_mae": float(np.mean([row["high_frequency_mae"] for row in records])),
                "mean_reference_high_frequency_abs": float(
                    np.mean([row["reference_high_frequency_mean_abs"] for row in records])
                ),
            }
        )
    write_csv_new(run_path / "diagnostic_frequency_by_scene.csv", summary)
    result_path = run_path / "diagnostic_frequency_manifest.json"
    write_json_new(
        result_path,
        {
            "schema_version": 1,
            "baseline_run_id": manifest["run_id"],
            "role": "diagnostic",
            "group_ids": list(range(576, 640)),
            "looks": 4,
            "operator": "Gaussian low-pass sigma 2.0 HR pixels; high-pass is residual",
            "purpose": "candidate design only; not a promotion/screen gate",
            "input_manifest_sha256": manifest["input_manifest_sha256"],
            "per_group_csv_sha256": _sha256(run_path / "diagnostic_frequency_per_group.csv"),
            "by_scene_csv_sha256": _sha256(run_path / "diagnostic_frequency_by_scene.csv"),
            "screen_predictions_generated": False,
            "screen_metrics_accessed": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "confirmation_payload_accessed": False,
            "confirmation_payload_used": False,
        },
    )
    print(f"diagnostic 高频/低频误差分解已写入：{run_path}")
    for row in summary:
        if row["scene_type"] == "sparse_bright_points":
            print(
                f"{row['method']} 稀疏亮点：低频 MAE={row['mean_low_frequency_mae']:.4f}，"
                f"高频 MAE={row['mean_high_frequency_mae']:.4f}"
            )
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description="追加 Task A diagnostic 频率误差分析")
    parser.add_argument("--run-dir", required=True, help="已经完成的 Task A baseline run")
    args = parser.parse_args()
    analyze(args.run_dir)


if __name__ == "__main__":
    main()
