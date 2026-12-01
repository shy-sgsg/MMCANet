"""训练冻结的 M2/M3 候选，并在最后一次性打开 Task A screen。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

from experiments.phase_g_sar_jdsr_20261201.gates import assess_candidate_screen
from experiments.phase_g_sar_jdsr_20261201.run_baselines import _predictors, _sha256, _summary
from experiments.phase_g_sar_jdsr_20261201.runner import (
    create_unique_run_dir,
    evaluate_group_set,
    fit_supervised,
    materialize_group_tensors,
    save_checkpoint_new,
    seed_everything,
    write_csv_new,
    write_json_new,
)
from experiments.phase_g_sar_jdsr_20261201.statistics import paired_group_bootstrap
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    DenoiseThenSR,
    SRThenDenoise,
    build_edsr,
    build_m2_single_path,
    build_m3_multiscale,
    build_swinir,
    parameter_counts,
)


def _load_stage(run_dir: Path, name: str, model: torch.nn.Module) -> torch.nn.Module:
    state = torch.load(
        run_dir / "checkpoints" / name / "selected_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return model


def _train_candidate(
    run_dir: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    name: str,
    model: torch.nn.Module,
    train: dict[str, Any],
    selection: dict[str, Any],
    updates: int,
) -> dict[str, Any]:
    settings = protocol["shared_training"]
    stage_dir = run_dir / "checkpoints" / name
    stage_dir.mkdir(parents=True, exist_ok=False)
    stage_spec = {
        "protocol_sha256": protocol_sha256,
        "stage": name,
        "updates": updates,
        "batch_size": settings["batch_size"],
        "learning_rate": settings["learning_rate"],
        "loss": settings["loss"],
        "seed": settings["seed"],
    }
    config_hash = hashlib.sha256(
        json.dumps(stage_spec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    params, trainable = parameter_counts(model)
    print(f"开始训练 {name}：{updates} 次更新，参数={params}。", flush=True)
    seed_everything(settings["seed"])
    result = fit_supervised(
        model,
        train["y"],
        train["x"],
        selection_inputs=selection["y"],
        selection_targets=selection["x"],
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
        "total_parameters": params,
        "trainable_parameters": trainable,
        "selected_checkpoint": str(selected_path),
        "selected_checkpoint_sha256": _sha256(selected_path),
        "latest_resume_checkpoint": str(result["latest_checkpoint"]),
    }


def _paired_difference_rows(rows: list[dict[str, Any]], groups: tuple[int, ...]) -> list[dict[str, Any]]:
    metrics = (
        "psnr_db",
        "ssim",
        "edge_correlation",
        "flat_region_mae",
        "bright_point_mean_absolute_error",
        "background_mae",
    )
    index = {(row["looks"], row["method"], row["group_id"]): row for row in rows}
    output = []
    for looks in (4, 1):
        for group_id in groups:
            for comparator in ("EDSR_joint", "M2_single_path"):
                candidate = index[(looks, "M3_multiscale", group_id)]
                baseline = index[(looks, comparator, group_id)]
                record: dict[str, Any] = {
                    "group_id": group_id,
                    "looks": looks,
                    "method_a": "M3_multiscale",
                    "method_b": comparator,
                }
                for metric in metrics:
                    a, b = candidate[metric], baseline[metric]
                    record[f"delta_{metric}"] = None if a is None or b is None else float(a - b)
                edge_a, edge_b = candidate["edge_strength_ratio"], baseline["edge_strength_ratio"]
                record["delta_edge_strength_absolute_ratio_deviation"] = (
                    None if edge_a is None or edge_b is None else float(abs(edge_a - 1.0) - abs(edge_b - 1.0))
                )
                output.append(record)
    return output


def _preflight_training_seconds(path: Path) -> float:
    content = json.loads(path.read_text(encoding="utf-8"))
    return float(sum(row["elapsed_seconds"] for row in content["results"]))


def run(baseline_run: str | Path, candidate_protocol_path: str | Path) -> Path:
    baseline_dir = Path(baseline_run)
    baseline_manifest_path = baseline_dir / "baseline_run_manifest.json"
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    candidate_protocol_path = Path(candidate_protocol_path)
    candidate_bytes = candidate_protocol_path.read_bytes()
    candidate_protocol = json.loads(candidate_bytes)
    candidate_sha256 = hashlib.sha256(candidate_bytes).hexdigest()
    baseline_protocol_bytes = (baseline_dir / "protocol.json").read_bytes()
    baseline_protocol = json.loads(baseline_protocol_bytes)
    if baseline_manifest["screen_predictions_generated"] or baseline_manifest["screen_metrics_accessed"]:
        raise ValueError("screen was already opened in the baseline run")
    if baseline_manifest["input_manifest_sha256"] != candidate_protocol["baseline_input_manifest_sha256"]:
        raise ValueError("candidate protocol input manifest hash does not match the baseline run")
    if baseline_manifest["protocol_sha256"] != candidate_protocol["baseline_protocol_sha256"]:
        raise ValueError("candidate protocol base hash does not match the frozen baseline protocol")
    if candidate_protocol["baseline_run_id"] != baseline_manifest["run_id"]:
        raise ValueError("candidate protocol points to a different baseline run")

    candidate_run_dir = create_unique_run_dir(baseline_dir / "candidate_run")
    torch.set_num_threads(6)
    started = time.perf_counter()
    write_json_new(candidate_run_dir / "candidate_protocol.json", candidate_protocol)
    write_json_new(
        candidate_run_dir / "group_manifest.json",
        {
            "protocol_id": candidate_protocol["protocol_id"],
            "train_group_id_range_exclusive": [0, 512],
            "selection_group_id_range_exclusive": [512, 576],
            "diagnostic_group_id_range_inclusive": [576, 639],
            "screen_group_id_range_inclusive": [640, 767],
            "screen_evaluated_by_this_run": True,
            "test_set_accessed": False,
            "test_set_used": False,
            "confirmation_payload_accessed": False,
            "confirmation_payload_used": False,
        },
    )
    stage_records: list[dict[str, Any]] = []
    settings = candidate_protocol["shared_training"]
    train = materialize_group_tensors(tuple(range(0, 512)), looks=4)
    selection = materialize_group_tensors(tuple(range(512, 576)), looks=4)

    candidate_specs = candidate_protocol["candidates"]
    m2_spec = candidate_specs["M2_single_path"]
    m3_spec = candidate_specs["M3_multiscale"]
    seed_everything(settings["seed"])
    m2 = build_m2_single_path(num_feat=m2_spec["num_feat"], num_blocks=m2_spec["residual_units"])
    seed_everything(settings["seed"])
    m3 = build_m3_multiscale(num_feat=m3_spec["num_feat"], num_blocks=m3_spec["shared_residual_units"])
    if parameter_counts(m2)[0] != m2_spec["parameter_count_expected"]:
        raise ValueError("M2 parameter count differs from the frozen candidate protocol")
    if parameter_counts(m3)[0] != m3_spec["parameter_count_expected"]:
        raise ValueError("M3 parameter count differs from the frozen candidate protocol")
    stage_records.append(
        _train_candidate(candidate_run_dir, candidate_protocol, candidate_sha256, "M2_single_path", m2,
                         train, selection, settings["updates_per_candidate"])
    )
    stage_records.append(
        _train_candidate(candidate_run_dir, candidate_protocol, candidate_sha256, "M3_multiscale", m3,
                         train, selection, settings["updates_per_candidate"])
    )

    frozen_payload = {
        "candidate_protocol_sha256": candidate_sha256,
        "candidates_frozen_before_screen": True,
        "screen_predictions_generated": False,
        "models": [
            {"name": row["stage"], "checkpoint_sha256": row["selected_checkpoint_sha256"],
             "selected_update": row["best_step"], "parameters": row["total_parameters"]}
            for row in stage_records
        ],
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    write_json_new(candidate_run_dir / "candidate_frozen.json", frozen_payload)

    baseline_training = baseline_protocol["training"]
    arch = baseline_training["architecture"]
    edsr_spec = arch["EDSR"]
    swin_spec = arch["SwinIR"]
    edsr = _load_stage(baseline_dir, "EDSR_joint", build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]))
    swin = _load_stage(
        baseline_dir,
        "SwinIR_joint",
        build_swinir(scale=2, img_size=swin_spec["img_size"], embed_dim=swin_spec["embed_dim"],
                     depths=tuple(swin_spec["depths"]), num_heads=tuple(swin_spec["num_heads"]),
                     window_size=swin_spec["window_size"]),
    )
    dn = _load_stage(baseline_dir, "DN_then_SR_denoiser", build_edsr(scale=1, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]))
    dn_sr = _load_stage(baseline_dir, "DN_then_SR_super_resolver", build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]))
    sr_dn_sr = _load_stage(baseline_dir, "SR_then_DN_reconstructor", build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]))
    sr_dn_dn = _load_stage(baseline_dir, "SR_then_DN_denoiser", build_edsr(scale=1, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]))
    baseline_models = {
        "EDSR_joint": edsr,
        "SwinIR_joint": swin,
        "DN_then_SR": DenoiseThenSR(dn, dn_sr).eval(),
        "SR_then_DN": SRThenDenoise(sr_dn_sr, sr_dn_dn).eval(),
    }
    all_models = {**baseline_models, "M2_single_path": m2.eval(), "M3_multiscale": m3.eval()}

    screen_groups = tuple(range(640, 768))
    lock_time = time.time()
    write_json_new(
        candidate_run_dir / "screen_open_lock.json",
        {
            "screen_open_started_unix_seconds": lock_time,
            "screen_open_count": 1,
            "candidates_frozen_sha256": _sha256(candidate_run_dir / "candidate_frozen.json"),
            "group_ids": list(screen_groups),
            "methods": ["bicubic", "lee_bicubic", *all_models.keys()],
            "looks": [4, 1],
            "screen_evaluation_must_not_be_repeated": True,
        },
    )
    screen_rows: list[dict[str, Any]] = []
    for looks in (4, 1):
        screen_data = materialize_group_tensors(screen_groups, looks=looks)
        predictors = _predictors(all_models, looks=looks)
        screen_rows.extend(evaluate_group_set(screen_data, looks=looks, predictors=predictors))
    write_csv_new(candidate_run_dir / "screen_per_group_metrics.csv", screen_rows)
    screen_summary = _summary(screen_rows)
    write_csv_new(candidate_run_dir / "screen_summary.csv", screen_summary)
    difference_rows = _paired_difference_rows(screen_rows, screen_groups)
    write_csv_new(candidate_run_dir / "screen_paired_differences.csv", difference_rows)

    primary_gate = candidate_protocol["screen"]["primary_gate"]
    assessment = assess_candidate_screen(
        screen_rows,
        candidate_protocol,
        expected_group_ids=screen_groups,
        seed=primary_gate["seed"],
        resamples=primary_gate["resamples"],
    )
    write_json_new(candidate_run_dir / "candidate_screen_decision.json", assessment)
    calibration_path = Path(candidate_protocol["cpu_timing_preflight"]["path"])
    base_calibration_path = Path(baseline_protocol["training"]["calibration"]["output"])
    calibration_seconds = _preflight_training_seconds(calibration_path) + _preflight_training_seconds(base_calibration_path)
    candidate_elapsed = time.perf_counter() - started
    combined_seconds = float(baseline_manifest["total_wall_seconds"]) + candidate_elapsed + calibration_seconds
    candidate_manifest = {
        "schema_version": 1,
        "run_id": candidate_run_dir.name,
        "baseline_run_id": baseline_manifest["run_id"],
        "baseline_manifest_sha256": _sha256(baseline_manifest_path),
        "candidate_protocol_sha256": candidate_sha256,
        "input_manifest_sha256": baseline_manifest["input_manifest_sha256"],
        "code_sha256": {
            "run_candidates.py": _sha256(Path(__file__).resolve()),
            "runner.py": _sha256(Path(__file__).with_name("runner.py")),
            "task_a_models.py": _sha256(Path(__file__).with_name("task_a_models.py")),
            "statistics.py": _sha256(Path(__file__).with_name("statistics.py")),
            "gates.py": _sha256(Path(__file__).with_name("gates.py")),
        },
        "stages": stage_records,
        "screen_open_count": 1,
        "screen_started_unix_seconds": lock_time,
        "screen_per_group_csv_sha256": _sha256(candidate_run_dir / "screen_per_group_metrics.csv"),
        "screen_summary_csv_sha256": _sha256(candidate_run_dir / "screen_summary.csv"),
        "screen_paired_differences_csv_sha256": _sha256(candidate_run_dir / "screen_paired_differences.csv"),
        "candidate_screen_decision_sha256": _sha256(candidate_run_dir / "candidate_screen_decision.json"),
        "screen_predictions_generated": True,
        "screen_metrics_accessed": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
        "candidate_run_wall_seconds": candidate_elapsed,
        "measured_preflight_training_seconds": calibration_seconds,
        "baseline_run_wall_seconds": float(baseline_manifest["total_wall_seconds"]),
        "combined_observed_wall_seconds": combined_seconds,
        "total_cpu_budget_seconds": 14400,
        "within_total_cpu_budget": combined_seconds <= 14400,
        "cuda_available": torch.cuda.is_available(),
        "device": "cpu",
    }
    write_json_new(candidate_run_dir / "candidate_run_manifest.json", candidate_manifest)
    print(f"M2/M3 与一次 screen 完成：{candidate_run_dir}")
    print(f"M3 promotion_pass={assessment['main']['promotion_pass']}；L=1 guardrails_pass={assessment['pressure']['all_guardrails_pass']}")
    print(f"Task A 计入预检的累计墙钟约 {combined_seconds / 60:.1f} 分钟（上限 240 分钟）。")
    return candidate_run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 Task A 候选并一次性评价 screen")
    parser.add_argument("--baseline-run", required=True, help="已完成的 Task A baseline run")
    parser.add_argument("--candidate-protocol", required=True, help="冻结的候选协议 JSON")
    args = parser.parse_args()
    run(args.baseline_run, args.candidate_protocol)


if __name__ == "__main__":
    main()
