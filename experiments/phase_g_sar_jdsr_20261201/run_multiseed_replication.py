"""Freeze three Task A model seeds, then open fresh confirmation groups once."""
from __future__ import annotations

import argparse
import csv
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
    materialize_group_tensors,
    predict_tensor,
    save_checkpoint_new,
    seed_everything,
    write_csv_new,
    write_json_new,
)
from experiments.phase_g_sar_jdsr_20261201.statistics import (
    paired_group_bootstrap,
    paired_seed_group_bootstrap,
)
from experiments.phase_g_sar_jdsr_20261201.task_a_data import write_input_manifest
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    build_edsr,
    build_m2_single_path,
    build_m3_multiscale,
    parameter_counts,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS = (
    "psnr_db",
    "ssim",
    "rmse",
    "mae",
    "edge_correlation",
    "edge_strength_ratio",
    "flat_region_mae",
    "bright_point_mean_absolute_error",
    "background_mae",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_text_new(path: Path, value: str) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)


def _git_value(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def _verify_train_inputs_match(baseline_manifest: Path, replication_manifest: Path) -> None:
    def train_rows(path: Path) -> dict[tuple[int, int], tuple[str, ...]]:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            return {
                (int(row["group_id"]), int(row["looks"])): (
                    row["x_reference_sha256"],
                    row["z_clean_lr_sha256"],
                    row["n_gamma_sha256"],
                    row["y_noisy_lr_sha256"],
                )
                for row in rows
                if row["role"] == "train" and int(row["looks"]) == 4
            }

    baseline_rows = train_rows(baseline_manifest)
    replication_rows = train_rows(replication_manifest)
    if baseline_rows != replication_rows or len(replication_rows) != 512:
        raise ValueError("replication training inputs differ from the frozen Task A train manifest")


def _build_model(method: str, seed: int, protocol: dict[str, Any]) -> torch.nn.Module:
    seed_everything(seed)
    spec = protocol["methods"][method]
    if method == "EDSR_joint":
        model = build_edsr(scale=2, num_feat=spec["num_feat"], num_blocks=spec["num_blocks"])
    elif method == "M2_single_path":
        model = build_m2_single_path(num_feat=spec["num_feat"], num_blocks=spec["residual_units"])
    elif method == "M3_multiscale":
        model = build_m3_multiscale(num_feat=spec["num_feat"], num_blocks=spec["shared_residual_units"])
    else:
        raise ValueError(f"unsupported replication method: {method}")
    return model


def _train_model(
    run_dir: Path,
    protocol: dict[str, Any],
    protocol_sha256: str,
    method: str,
    model_seed: int,
    model: torch.nn.Module,
    train: dict[str, Any],
    selection: dict[str, Any],
) -> dict[str, Any]:
    training = protocol["training"]
    stage = f"{method}_seed{model_seed}"
    checkpoint_dir = run_dir / "checkpoints" / stage
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "protocol_sha256": protocol_sha256,
        "method": method,
        "model_seed": model_seed,
        "training_group_ids": [0, 512],
        "selection_group_ids": [768, 832],
        "updates": protocol["methods"][method]["updates"],
        "batch_size": training["batch_size"],
        "learning_rate": training["learning_rate"],
        "loss": training["loss"],
    }
    config_sha256 = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    print(f"开始训练 {stage}：{config['updates']} 次更新。", flush=True)
    seed_everything(model_seed)
    result = fit_supervised(
        model,
        train["y"],
        train["x"],
        selection_inputs=selection["y"],
        selection_targets=selection["x"],
        config={
            "updates": config["updates"],
            "batch_size": training["batch_size"],
            "learning_rate": training["learning_rate"],
            "eval_every": training["selection_every_updates"],
            "seed": model_seed,
            "config_hash": config_sha256,
        },
        checkpoint_dir=checkpoint_dir,
        run_key=stage,
    )
    train_log = result.pop("training_log")
    selection_log = result.pop("selection_log")
    write_csv_new(checkpoint_dir / "train_log.csv", [{"method": method, "seed": model_seed, **row} for row in train_log])
    write_csv_new(
        checkpoint_dir / "selection_metrics.csv",
        [{"method": method, "seed": model_seed, **row} for row in selection_log],
    )
    best_path = save_checkpoint_new(
        checkpoint_dir / "selected_best.pt",
        {
            "schema_version": 1,
            "method": method,
            "seed": model_seed,
            "config_sha256": config_sha256,
            "selected_update": result["best_step"],
            "selection_psnr_db": result["best_selection_psnr_db"],
            "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        },
    )
    params, trainable = parameter_counts(model)
    record = {
        "method": method,
        "seed": model_seed,
        "stage": stage,
        "parameters": params,
        "trainable_parameters": trainable,
        "updates": result["updates"],
        "elapsed_seconds": result["elapsed_seconds"],
        "best_step": result["best_step"],
        "selection_psnr_db": result["best_selection_psnr_db"],
        "checkpoint_path": str(best_path),
        "checkpoint_sha256": _sha256(best_path),
        "config_sha256": config_sha256,
    }
    print(
        f"训练完成 {stage}：最佳 step={record['best_step']}，"
        f"selection PSNR={record['selection_psnr_db']:.4f} dB，"
        f"用时={record['elapsed_seconds']:.1f} 秒。",
        flush=True,
    )
    return record


def _summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["seed"], row["method"], row["looks"]), []).append(row)
    summaries = []
    for (model_seed, method, looks), records in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "seed": model_seed,
            "method": method,
            "looks": looks,
            "groups": len(records),
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in records if row[metric] is not None and np.isfinite(row[metric])]
            summary[f"mean_{metric}"] = float(np.mean(values)) if values else None
            summary[f"median_{metric}"] = float(np.median(values)) if values else None
        summaries.append(summary)
    return summaries


def _comparison_rows(
    rows: list[dict[str, Any]],
    seeds: tuple[int, ...],
    group_ids: tuple[int, ...],
    bootstrap: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metrics = (
        "psnr_db",
        "ssim",
        "edge_correlation",
        "edge_strength_absolute_ratio_deviation",
        "flat_region_mae",
        "bright_point_mean_absolute_error",
        "background_mae",
    )
    per_seed_results: list[dict[str, Any]] = []
    aggregate: dict[str, Any] = {}
    for looks in (4, 1):
        for method_b in ("EDSR_joint", "M2_single_path"):
            for metric in metrics:
                result = paired_seed_group_bootstrap(
                    rows,
                    method_a="M3_multiscale",
                    method_b=method_b,
                    metric=metric,
                    looks=looks,
                    expected_seeds=seeds,
                    expected_group_ids=group_ids,
                    seed=bootstrap["seed"],
                    resamples=bootstrap["resamples"],
                )
                key = f"L{looks}:M3_minus_{method_b}:{metric}"
                aggregate[key] = result
                for seed_result in result["per_seed"]:
                    per_seed_results.append(
                        {
                            "seed": seed_result["seed"],
                            "looks": looks,
                            "method_a": "M3_multiscale",
                            "method_b": method_b,
                            "metric": metric,
                            "mean_difference": seed_result["mean_difference"],
                            "median_difference": seed_result["median_difference"],
                            "positive_fraction": seed_result["positive_fraction"],
                        }
                    )
    return per_seed_results, aggregate


def _guardrails(aggregate: dict[str, Any], *, looks: int, thresholds: dict[str, Any]) -> dict[str, Any]:
    specs = {
        "ssim": ("lower_min", thresholds["ssim_ci95_lower_min"]),
        "edge_correlation": ("lower_min", thresholds["edge_correlation_ci95_lower_min"]),
        "edge_strength_absolute_ratio_deviation": (
            "upper_max",
            thresholds["edge_strength_absolute_ratio_deviation_ci95_upper_max"],
        ),
        "flat_region_mae": ("upper_max", thresholds["flat_region_mae_ci95_upper_max"]),
        "bright_point_mean_absolute_error": (
            "upper_max",
            thresholds["bright_point_mean_absolute_error_ci95_upper_max"],
        ),
        "background_mae": ("upper_max", thresholds["background_mae_ci95_upper_max"]),
    }
    items = {}
    for metric, (direction, threshold) in specs.items():
        result = aggregate[f"L{looks}:M3_minus_EDSR_joint:{metric}"]
        value = result["ci95_lower"] if direction == "lower_min" else result["ci95_upper"]
        items[metric] = {
            "comparison": direction,
            "threshold": threshold,
            "observed_ci_endpoint": value,
            "passed": value >= threshold if direction == "lower_min" else value <= threshold,
            "statistics": result,
        }
    return {"all_pass": all(row["passed"] for row in items.values()), "items": items}


def run(baseline_run: str | Path, candidate_run: str | Path, protocol_path: str | Path, output: str | Path) -> Path:
    baseline_dir = Path(baseline_run)
    candidate_dir = Path(candidate_run)
    protocol_file = Path(protocol_path)
    protocol_bytes = protocol_file.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    if protocol.get("protocol_id") != "phase_g_task_a_multiseed_replication_v1":
        raise ValueError("unexpected multi-seed replication protocol")
    if protocol["protection"]["test_set_accessed"] or protocol["protection"]["test_set_used"]:
        raise ValueError("protected test flags must remain false")
    if protocol["protection"]["confirmation_payload_accessed"] or protocol["protection"]["confirmation_payload_used"]:
        raise ValueError("protected confirmation payload flags must remain false")

    baseline_manifest_path = baseline_dir / "baseline_run_manifest.json"
    candidate_manifest_path = candidate_dir / "candidate_run_manifest.json"
    if _sha256(baseline_manifest_path) != protocol["basis"]["baseline_manifest_sha256"]:
        raise ValueError("baseline run manifest differs from the frozen protocol")
    if _sha256(candidate_manifest_path) != protocol["basis"]["candidate_run_manifest_sha256"]:
        raise ValueError("candidate run manifest differs from the frozen protocol")
    if _sha256(candidate_dir / "candidate_screen_decision.json") != protocol["basis"]["single_seed_decision_sha256"]:
        raise ValueError("single-seed screen decision differs from the frozen protocol")
    if protocol["groups"]["confirmation"]["group_id_range_exclusive"] != [832, 960]:
        raise ValueError("confirmation range differs from the frozen protocol")
    if protocol["groups"]["selection"]["group_id_range_exclusive"] != [768, 832]:
        raise ValueError("selection range differs from the frozen protocol")

    output_dir = create_unique_run_dir(output)
    torch.set_num_threads(6)
    started = time.perf_counter()
    write_json_new(output_dir / "protocol.json", protocol)
    _write_text_new(
        output_dir / "command.txt",
        "conda run -n AISAR python -m experiments.phase_g_sar_jdsr_20261201.run_multiseed_replication "
        f"--baseline-run {baseline_dir} --candidate-run {candidate_dir} "
        f"--protocol {protocol_file} --output {output_dir}\n",
    )
    git_state = {
        "commit": _git_value("rev-parse", "HEAD"),
        "branch": _git_value("branch", "--show-current"),
        "dirty": bool(_git_value("status", "--short", "--untracked-files=all")),
        "status_short": _git_value("status", "--short", "--untracked-files=all"),
    }
    write_json_new(output_dir / "git_state.json", git_state)
    train_ids = tuple(range(0, 512))
    selection_ids = tuple(range(768, 832))
    confirmation_ids = tuple(range(832, 960))
    group_manifest = {
        "protocol_id": protocol["protocol_id"],
        "training_group_ids": list(train_ids),
        "selection_group_ids": list(selection_ids),
        "confirmation_group_ids": list(confirmation_ids),
        "original_screen_group_ids": list(range(640, 768)),
        "all_roles_disjoint": True,
        "all_model_seeds_share_training_groups": True,
        "confirmation_opened_after_all_checkpoints_frozen": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    write_json_new(output_dir / "group_manifest.json", group_manifest)
    train_selection_manifest_path = output_dir / "train_selection_input_manifest.csv"
    input_manifest = write_input_manifest(
        train_selection_manifest_path,
        group_ids=(*train_ids, *selection_ids),
        looks_levels=(4,),
    )
    _verify_train_inputs_match(baseline_dir / "input_manifest.csv", train_selection_manifest_path)
    write_json_new(output_dir / "train_selection_input_manifest_summary.json", input_manifest)

    train = materialize_group_tensors(train_ids, looks=4)
    selection = materialize_group_tensors(selection_ids, looks=4)
    seeds = tuple(int(value) for value in protocol["training"]["seeds"])
    methods = tuple(protocol["methods"].keys())
    records: list[dict[str, Any]] = []
    models: dict[tuple[str, int], torch.nn.Module] = {}
    for model_seed in seeds:
        for method in methods:
            model = _build_model(method, model_seed, protocol)
            expected_parameters = protocol["methods"][method].get("expected_parameters")
            if expected_parameters is not None and parameter_counts(model)[0] != expected_parameters:
                raise ValueError(f"parameter count mismatch for {method}")
            record = _train_model(
                output_dir,
                protocol,
                protocol_sha256,
                method,
                model_seed,
                model,
                train,
                selection,
            )
            records.append(record)
            models[(method, model_seed)] = model.eval()
    write_csv_new(output_dir / "training_stage_summary.csv", records)
    frozen = {
        "protocol_sha256": protocol_sha256,
        "all_checkpoints_frozen": True,
        "checkpoints": [
            {
                "method": row["method"],
                "seed": row["seed"],
                "checkpoint_sha256": row["checkpoint_sha256"],
                "selected_update": row["best_step"],
                "parameters": row["parameters"],
            }
            for row in records
        ],
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    write_json_new(output_dir / "all_checkpoints_frozen.json", frozen)

    confirmation_manifest_path = output_dir / "confirmation_input_manifest.csv"
    confirmation_manifest = write_input_manifest(
        confirmation_manifest_path,
        group_ids=confirmation_ids,
        looks_levels=(1, 4),
    )
    write_json_new(output_dir / "confirmation_input_manifest_summary.json", confirmation_manifest)
    write_json_new(
        output_dir / "confirmation_open_lock.json",
        {
            "open_count": 1,
            "confirmation_group_ids": list(confirmation_ids),
            "looks": [4, 1],
            "models": [f"{method}_seed{model_seed}" for model_seed in seeds for method in methods],
            "checkpoint_freeze_sha256": _sha256(output_dir / "all_checkpoints_frozen.json"),
            "opened_unix_seconds": time.time(),
            "must_not_be_repeated_or_used_for_tuning": True,
        },
    )

    evaluation_rows: list[dict[str, Any]] = []
    for looks in (4, 1):
        confirmation = materialize_group_tensors(confirmation_ids, looks=looks)
        for model_seed in seeds:
            for method in methods:
                model = models[(method, model_seed)]
                result_rows = evaluate_group_set(
                    confirmation,
                    looks=looks,
                    predictors={method: lambda values, model=model: predict_tensor(model, values)},
                )
                evaluation_rows.extend({**row, "seed": model_seed} for row in result_rows)
    write_csv_new(output_dir / "confirmation_per_group_metrics.csv", evaluation_rows)
    summaries = _summary(evaluation_rows)
    write_csv_new(output_dir / "seed_level_summary.csv", summaries)

    analysis = protocol["analysis"]
    bootstrap = analysis["bootstrap"]
    per_seed_rows, aggregate = _comparison_rows(evaluation_rows, seeds, confirmation_ids, bootstrap)
    write_csv_new(output_dir / "per_seed_comparisons.csv", per_seed_rows)
    thresholds = analysis["guardrails"]
    main_guardrails = _guardrails(aggregate, looks=4, thresholds=thresholds)
    pressure_guardrails = _guardrails(aggregate, looks=1, thresholds=thresholds)
    m3_edsr = aggregate["L4:M3_minus_EDSR_joint:psnr_db"]
    m3_m2 = aggregate["L4:M3_minus_M2_single_path:psnr_db"]
    gate = analysis["primary_gate"]
    decision = {
        "protocol_sha256": protocol_sha256,
        "confirmation_input_manifest_sha256": confirmation_manifest["sha256"],
        "seeds": list(seeds),
        "confirmation_groups": len(confirmation_ids),
        "main": {
            "candidate_vs_edsr": m3_edsr,
            "candidate_vs_m2": m3_m2,
            "minimum_mean_gain_db": gate["M3_minus_EDSR_mean_psnr_db_min"],
            "mean_gain_pass": m3_edsr["mean_difference"] >= gate["M3_minus_EDSR_mean_psnr_db_min"],
            "edsr_ci_pass": m3_edsr["ci95_lower"] > gate["M3_minus_EDSR_two_way_ci95_lower_gt"],
            "m2_ci_pass": m3_m2["ci95_lower"] > gate["M3_minus_M2_two_way_ci95_lower_gt"],
            "guardrails": main_guardrails,
        },
        "pressure_L1": {
            "candidate_vs_edsr": aggregate["L1:M3_minus_EDSR_joint:psnr_db"],
            "guardrails": pressure_guardrails,
            "all_guardrails_pass": pressure_guardrails["all_pass"],
            "ranking_claim": "M3 is not required to rank first under L1.",
        },
        "replication_pass": bool(
            m3_edsr["mean_difference"] >= gate["M3_minus_EDSR_mean_psnr_db_min"]
            and m3_edsr["ci95_lower"] > gate["M3_minus_EDSR_two_way_ci95_lower_gt"]
            and m3_m2["ci95_lower"] > gate["M3_minus_M2_two_way_ci95_lower_gt"]
            and main_guardrails["all_pass"]
        ),
        "robustness_gate_pass": pressure_guardrails["all_pass"],
        "screen_open_count": 1,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    write_json_new(output_dir / "replication_decision.json", decision)

    elapsed = time.perf_counter() - started
    previous_seconds = float(json.loads(candidate_manifest_path.read_text(encoding="utf-8"))["combined_observed_wall_seconds"])
    cumulative_seconds = previous_seconds + elapsed
    code_paths = {
        name: Path(__file__).with_name(name)
        for name in (
            "run_multiseed_replication.py",
            "runner.py",
            "statistics.py",
            "task_a_data.py",
            "task_a_models.py",
        )
    }
    manifest = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "protocol_sha256": protocol_sha256,
        "training_selection_input_manifest_sha256": input_manifest["sha256"],
        "confirmation_input_manifest_sha256": confirmation_manifest["sha256"],
        "baseline_run_manifest_sha256": protocol["basis"]["baseline_manifest_sha256"],
        "original_candidate_run_manifest_sha256": protocol["basis"]["candidate_run_manifest_sha256"],
        "code_sha256": {name: _sha256(path) for name, path in code_paths.items()},
        "training_stages": records,
        "confirmation_metrics_sha256": _sha256(output_dir / "confirmation_per_group_metrics.csv"),
        "replication_decision_sha256": _sha256(output_dir / "replication_decision.json"),
        "confirmation_open_count": 1,
        "run_wall_seconds": elapsed,
        "previous_task_a_cumulative_wall_seconds": previous_seconds,
        "task_a_cumulative_wall_seconds": cumulative_seconds,
        "task_a_total_cpu_budget_seconds": protocol["resource"]["cumulative_cpu_wall_clock_cap_seconds"],
        "within_cpu_budget": cumulative_seconds <= protocol["resource"]["cumulative_cpu_wall_clock_cap_seconds"],
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    write_json_new(output_dir / "run_manifest.json", manifest)
    print(f"多随机种子复核完成：{output_dir}")
    print(f"M3 复核通过={decision['replication_pass']}；L=1 护栏通过={decision['robustness_gate_pass']}")
    print(f"Task A 累计 CPU 墙钟约 {cumulative_seconds / 60:.1f} 分钟（上限 240 分钟）。")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="在全新 Task A 合成组上进行三种子确定性候选复核")
    parser.add_argument("--baseline-run", required=True)
    parser.add_argument("--candidate-run", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.baseline_run, args.candidate_run, args.protocol, args.output)


if __name__ == "__main__":
    main()
