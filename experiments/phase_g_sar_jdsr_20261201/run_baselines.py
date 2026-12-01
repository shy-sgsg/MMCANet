"""运行 Phase G Task A 基线、选择集比较和一次 diagnostic 瓶颈观察。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_g_sar_jdsr_20261201.runner import (
    create_unique_run_dir,
    evaluate_group_set,
    fit_supervised,
    lee_bicubic_predictor,
    materialize_group_tensors,
    predict_tensor,
    save_checkpoint_new,
    seed_everything,
    write_csv_new,
    write_json_new,
    bicubic_predictor,
)
from experiments.phase_g_sar_jdsr_20261201.task_a_data import write_input_manifest
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    DenoiseThenSR,
    SRThenDenoise,
    build_edsr,
    build_swinir,
    parameter_counts,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "protocols/mmcanet_phase_g/task_a_v1.json"
CALIBRATION_PATH = Path("/tmp/JDSR_phase_g_runs/task_a_cpu_preflight_20261201/timing_preflight.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_text_new(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, text=True, capture_output=True, check=True
    )
    return result.stdout.strip()


def _group_manifest() -> dict[str, Any]:
    return {
        "protocol_id": "phase_g_task_a_v1",
        "groups": {
            "train": list(range(0, 512)),
            "selection": list(range(512, 576)),
            "diagnostic": list(range(576, 640)),
            "screen": list(range(640, 768)),
        },
        "roles_disjoint": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }


def _training_stage(
    run_dir: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    name: str,
    model: torch.nn.Module,
    train_inputs: torch.Tensor,
    train_targets: torch.Tensor,
    selection_inputs: torch.Tensor,
    selection_targets: torch.Tensor,
    updates: int,
) -> dict[str, Any]:
    settings = protocol["training"]
    stage_dir = run_dir / "checkpoints" / name
    stage_dir.mkdir(parents=True, exist_ok=False)
    stage_config = {
        "protocol_sha256": protocol_sha256,
        "stage": name,
        "updates": updates,
        "batch_size": settings["batch_size"],
        "learning_rate": settings["learning_rate"],
        "loss": settings["loss"],
        "seed": settings["seed"],
    }
    config_hash = hashlib.sha256(
        json.dumps(stage_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    print(f"开始训练 {name}：{updates} 次更新。", flush=True)
    seed_everything(settings["seed"])
    result = fit_supervised(
        model,
        train_inputs,
        train_targets,
        selection_inputs=selection_inputs,
        selection_targets=selection_targets,
        config={
            "updates": updates,
            "batch_size": settings["batch_size"],
            "learning_rate": settings["learning_rate"],
            "eval_every": settings["selection_evaluation_every_updates"],
            "seed": settings["seed"],
            "config_hash": config_hash,
        },
        checkpoint_dir=stage_dir,
        run_key=name,
    )
    training_log = result.pop("training_log")
    selection_log = result.pop("selection_log")
    write_csv_new(stage_dir / "train_log.csv", [{"stage": name, **row} for row in training_log])
    write_csv_new(stage_dir / "validation_metrics.csv", [{"stage": name, **row} for row in selection_log])
    selected_path = save_checkpoint_new(
        stage_dir / "selected_best.pt",
        {
            "schema_version": 1,
            "stage": name,
            "config_hash": config_hash,
            "selected_update": result["best_step"],
            "selection_psnr_db": result["best_selection_psnr_db"],
            "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
    )
    total_params, trainable_params = parameter_counts(model)
    print(
        f"训练完成 {name}：最佳 step={result['best_step']}，"
        f"selection PSNR={result['best_selection_psnr_db']:.4f} dB，"
        f"用时={result['elapsed_seconds']:.1f} 秒。",
        flush=True,
    )
    return {
        **{key: value for key, value in result.items() if key != "latest_checkpoint"},
        "stage": name,
        "config_hash": config_hash,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "selected_checkpoint": str(selected_path),
        "selected_checkpoint_sha256": _sha256(selected_path),
        "latest_resume_checkpoint": str(result["latest_checkpoint"]),
    }


def _predictors(models: dict[str, torch.nn.Module], looks: int):
    predictors = {
        "bicubic": bicubic_predictor,
        "lee_bicubic": lambda y: lee_bicubic_predictor(y, looks=looks),
    }
    predictors.update({
        name: (lambda y, model=model: predict_tensor(model, y))
        for name, model in models.items()
    })
    return predictors


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("psnr_db", "ssim", "rmse", "mae", "edge_correlation", "edge_strength_ratio",
            "flat_region_mae", "bright_point_mean_absolute_error", "background_mae")
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["role"], row["method"], row["looks"]), []).append(row)
    summaries = []
    for (role, method, looks), records in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "role": role,
            "method": method,
            "looks": looks,
            "groups": len(records),
        }
        for key in keys:
            values = [record[key] for record in records if record[key] is not None and np.isfinite(record[key])]
            summary[f"mean_{key}"] = float(np.mean(values)) if values else None
            summary[f"median_{key}"] = float(np.median(values)) if values else None
        summaries.append(summary)
    return summaries


def _write_provenance(run_dir: Path, protocol: dict[str, Any], protocol_sha256: str) -> None:
    _write_text_new(
        run_dir / "command.txt",
        "conda run -n AISAR python -m experiments.phase_g_sar_jdsr_20261201.run_baselines "
        + " ".join(sys.argv[1:])
        + "\n",
    )
    state = {
        "commit": _git_value("rev-parse", "HEAD"),
        "branch": _git_value("branch", "--show-current"),
        "dirty": bool(_git_value("status", "--short", "--untracked-files=all")),
        "status_short": _git_value("status", "--short", "--untracked-files=all"),
    }
    write_json_new(run_dir / "git_state.json", state)
    write_json_new(run_dir / "protocol.json", protocol)
    write_json_new(run_dir / "group_manifest.json", _group_manifest())
    write_json_new(
        run_dir / "environment.json",
        {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "device": "cpu",
            "protocol_sha256": protocol_sha256,
            "protocol_path": str(PROTOCOL_PATH),
            "calibration_path": str(CALIBRATION_PATH),
            "calibration_sha256": _sha256(CALIBRATION_PATH),
        },
    )


def run(output: str | Path) -> Path:
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    if protocol["protection"]["test_set_accessed"] or protocol["protection"]["test_set_used"]:
        raise ValueError("Task A protocol must keep protected test flags false")
    run_dir = create_unique_run_dir(output)
    torch.set_num_threads(6)
    started = time.perf_counter()
    _write_provenance(run_dir, protocol, protocol_sha256)
    input_manifest = write_input_manifest(run_dir / "input_manifest.csv")
    write_json_new(run_dir / "input_manifest_summary.json", input_manifest)

    train_ids = tuple(range(0, 512))
    selection_ids = tuple(range(512, 576))
    train = materialize_group_tensors(train_ids, looks=4)
    selection = materialize_group_tensors(selection_ids, looks=4)
    settings = protocol["training"]
    edsr = settings["architecture"]["EDSR"]
    swin = settings["architecture"]["SwinIR"]
    stages: list[dict[str, Any]] = []

    seed_everything(settings["seed"])
    edsr_joint = build_edsr(scale=2, num_feat=edsr["num_feat"], num_blocks=edsr["num_blocks"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "EDSR_joint", edsr_joint,
                                  train["y"], train["x"], selection["y"], selection["x"],
                                  settings["updates"]["EDSR_joint"]))

    seed_everything(settings["seed"])
    swin_joint = build_swinir(scale=2, img_size=swin["img_size"], embed_dim=swin["embed_dim"],
                              depths=tuple(swin["depths"]), num_heads=tuple(swin["num_heads"]),
                              window_size=swin["window_size"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "SwinIR_joint", swin_joint,
                                  train["y"], train["x"], selection["y"], selection["x"],
                                  settings["updates"]["SwinIR_joint"]))

    seed_everything(settings["seed"])
    dn_for_dn_sr = build_edsr(scale=1, num_feat=edsr["num_feat"], num_blocks=edsr["num_blocks"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "DN_then_SR_denoiser", dn_for_dn_sr,
                                  train["y"], train["z"], selection["y"], selection["z"],
                                  settings["updates"]["DN_then_SR_stages"][0]))
    seed_everything(settings["seed"])
    sr_after_dn = build_edsr(scale=2, num_feat=edsr["num_feat"], num_blocks=edsr["num_blocks"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "DN_then_SR_super_resolver", sr_after_dn,
                                  train["z"], train["x"], selection["z"], selection["x"],
                                  settings["updates"]["DN_then_SR_stages"][1]))
    dn_then_sr = DenoiseThenSR(dn_for_dn_sr, sr_after_dn).eval()

    seed_everything(settings["seed"])
    sr_before_dn = build_edsr(scale=2, num_feat=edsr["num_feat"], num_blocks=edsr["num_blocks"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "SR_then_DN_reconstructor", sr_before_dn,
                                  train["y"], train["x"], selection["y"], selection["x"],
                                  settings["updates"]["SR_then_DN_stages"][0]))
    train_hr = torch.from_numpy(predict_tensor(sr_before_dn, train["y"])[:, None])
    selection_hr = torch.from_numpy(predict_tensor(sr_before_dn, selection["y"])[:, None])
    seed_everything(settings["seed"])
    dn_after_sr = build_edsr(scale=1, num_feat=edsr["num_feat"], num_blocks=edsr["num_blocks"])
    stages.append(_training_stage(run_dir, protocol, protocol_sha256, "SR_then_DN_denoiser", dn_after_sr,
                                  train_hr, train["x"], selection_hr, selection["x"],
                                  settings["updates"]["SR_then_DN_stages"][1]))
    sr_then_dn = SRThenDenoise(sr_before_dn, dn_after_sr).eval()
    models = {
        "EDSR_joint": edsr_joint.eval(),
        "SwinIR_joint": swin_joint.eval(),
        "DN_then_SR": dn_then_sr,
        "SR_then_DN": sr_then_dn,
    }

    selection_rows = evaluate_group_set(selection, looks=4, predictors=_predictors(models, looks=4))
    write_csv_new(run_dir / "selection_per_group_metrics.csv", selection_rows)
    selection_summary = _summary(selection_rows)
    write_csv_new(run_dir / "selection_summary.csv", selection_summary)
    baseline_candidates = [row for row in selection_summary if row["role"] == "selection" and row["looks"] == 4]
    best_baseline = max(baseline_candidates, key=lambda row: row["mean_psnr_db"])

    diagnostic_rows: list[dict[str, Any]] = []
    for looks in (4, 1):
        diagnostic = materialize_group_tensors(tuple(range(576, 640)), looks=looks)
        diagnostic_rows.extend(evaluate_group_set(diagnostic, looks=looks, predictors=_predictors(models, looks)))
    write_csv_new(run_dir / "diagnostic_per_group_metrics.csv", diagnostic_rows)
    diagnostic_summary = _summary(diagnostic_rows)
    write_csv_new(run_dir / "diagnostic_summary.csv", diagnostic_summary)

    manifest = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "input_manifest_sha256": input_manifest["sha256"],
        "code_sha256": {
            "run_baselines.py": _sha256(Path(__file__).resolve()),
            "runner.py": _sha256(Path(__file__).with_name("runner.py")),
            "task_a_data.py": _sha256(Path(__file__).with_name("task_a_data.py")),
            "task_a_metrics.py": _sha256(Path(__file__).with_name("task_a_metrics.py")),
            "task_a_models.py": _sha256(Path(__file__).with_name("task_a_models.py")),
        },
        "stages": stages,
        "selection_best_baseline": best_baseline,
        "selection_metrics_accessed": True,
        "diagnostic_metrics_accessed": True,
        "screen_predictions_generated": False,
        "screen_metrics_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
        "total_wall_seconds": time.perf_counter() - started,
    }
    write_json_new(run_dir / "baseline_run_manifest.json", manifest)
    write_json_new(
        run_dir / "baseline_run_summary.json",
        {
            "run_id": run_dir.name,
            "best_baseline_on_selection": best_baseline["method"],
            "best_selection_psnr_db": best_baseline["mean_psnr_db"],
            "diagnostic_summary": diagnostic_summary,
            "interpretation_scope": "Task A synthetic normalized intensity; single-seed exploratory evidence",
            "screen_status": "NOT_OPENED",
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    print(f"Task A 基线运行完成：{run_dir}")
    print(f"selection 最佳基线：{best_baseline['method']}，PSNR={best_baseline['mean_psnr_db']:.4f} dB")
    print(f"diagnostic 已评估 64 组，L=4/1；screen 尚未打开。")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Phase G Task A 公开基线")
    parser.add_argument("--output", required=True, help="尚不存在的唯一 run 目录")
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
