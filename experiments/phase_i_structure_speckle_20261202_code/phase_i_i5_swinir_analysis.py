"""按训练 seed、噪声重复和基础场景组审计 I5 SwinIR Screen。"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
OUTPUT_DIR = RUN_ROOT / "i5_swinir_screen_analysis_v2"
BASELINE_DIR = RUN_ROOT / "i5_screen_addendum_analysis_v4"
SEEDS = (202612101, 202612102, 202612103)
REPLICATES = (1, 2, 3)
LOOKS = (1, 2, 3, 4, 6, 8)
METRICS = (
    "psnr_db", "ssim", "rmse", "mae", "edge_correlation", "edge_amplitude_mae",
    "edge_position_error_px", "edge_width_abs_error_px", "edge_direction_alignment",
    "flat_region_mae", "flat_residual_noise_energy", "bright_point_signed_mean_bias",
    "bright_point_mean_absolute_error", "bright_point_pixel_mae", "bright_peak_abs_error",
    "false_bright_structure_rate", "residual_high_frequency_energy", "high_frequency_structure_correlation",
)
BOOTSTRAP_METRICS = (
    "psnr_db", "edge_amplitude_mae", "bright_point_pixel_mae", "flat_residual_noise_energy",
)
COMPARATORS = ("D3_EDSR_40K", "C0", "C1", "C2", "C3", "Lee_Bicubic_X2", "Bicubic_X2")
COMPARATOR_INFERENCE_AVAILABLE = {model: model != "C3" for model in COMPARATORS}
_CJK_FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _CJK_FONT.is_file():
    font_manager.fontManager.addfont(str(_CJK_FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(_CJK_FONT)).get_name()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空表：{path}")
    columns = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("I5 SwinIR 指标含 NaN 或 Inf")
    return number


def aggregate_swinir_noise_replicates(
    rows_by_replicate: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    expected_group_ids: Iterable[int],
    seed: int,
    looks: Sequence[int] = LOOKS,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, Any]]:
    """先在同一 seed/group/look 内平均三份噪声 realization。"""
    if set(rows_by_replicate) != set(REPLICATES):
        raise ValueError("SwinIR noise replicate coverage 必须恰为 1..3")
    groups = [int(value) for value in expected_group_ids]
    look_values = [int(value) for value in looks]
    if not groups or len(groups) != len(set(groups)) or not look_values or len(look_values) != len(set(look_values)):
        raise ValueError("group/look 必须非空且唯一")
    expected_keys = {(group_id, look) for group_id in groups for look in look_values}
    model_id = f"SwinIR_seed{int(seed)}"
    indexed: dict[int, dict[tuple[int, int], dict[str, Any]]] = {}
    metadata = ("model_id", "condition_mode", "condition_looks", "seed", "scene_type", "generator_mode")
    for replicate in REPLICATES:
        current: dict[tuple[int, int], dict[str, Any]] = {}
        for raw in rows_by_replicate[replicate]:
            row = dict(raw)
            if str(row.get("model_id")) != model_id or int(row.get("seed", -1)) != int(seed):
                raise ValueError("SwinIR model/seed 与预先冻结的训练 seed 不一致")
            if row.get("test_set_accessed") not in (None, False, "False") or row.get("test_set_used") not in (None, False, "False"):
                raise ValueError("SwinIR 结果不得访问 test")
            key = (int(row["group_id"]), int(row["look"]))
            if key in current:
                raise ValueError(f"重复的 SwinIR group/look 行：{replicate}/{key}")
            current[key] = row
        if set(current) != expected_keys:
            raise ValueError(f"SwinIR replicate {replicate} group/look coverage 不完整")
        indexed[replicate] = current

    output: list[dict[str, Any]] = []
    for key in sorted(expected_keys):
        source_rows = [indexed[replicate][key] for replicate in REPLICATES]
        record: dict[str, Any] = {
            "model_id": model_id,
            "seed": int(seed),
            "group_id": key[0],
            "look": key[1],
            "noise_replicates_averaged": len(REPLICATES),
            "selection_or_model_choice": True,
            "test_set_accessed": False,
            "test_set_used": False,
        }
        for name in metadata:
            observed = [row.get(name, "") for row in source_rows]
            if any(value != observed[0] for value in observed[1:]):
                raise ValueError(f"SwinIR noise replicates metadata mismatch {name} at {key}")
            if name not in {"model_id", "seed"}:
                record[name] = observed[0]
        for metric in metrics:
            values = [_number(row.get(metric)) for row in source_rows]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"SwinIR metric applicability differs across noise replicates at {key}: {metric}")
            else:
                record[metric] = float(statistics.fmean(value for value in values if value is not None))
        output.append(record)
    return output


def summarize_by_seed(rows: Iterable[Mapping[str, Any]], *, metrics: Sequence[str] = METRICS) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = defaultdict(list)
    groups_by_seed: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        seed = int(row["seed"])
        group = int(row["group_id"])
        look = int(row["look"])
        grouped[(seed, look)].append(row)
        groups_by_seed[seed].add(group)
    if not grouped:
        raise ValueError("SwinIR seed summary 输入为空")
    result: list[dict[str, Any]] = []
    for (seed, look), current in sorted(grouped.items()):
        if len(current) != len(groups_by_seed[seed]):
            raise ValueError(f"SwinIR seed {seed} look {look} group coverage mismatch")
        record: dict[str, Any] = {
            "seed": seed,
            "look": look,
            "n_groups": len(current),
            "noise_replicates_averaged_per_group": 3,
            "selection_or_model_choice": True,
            "test_set_accessed": False,
            "test_set_used": False,
        }
        for metric in metrics:
            values = [_number(row.get(metric)) for row in current]
            finite = [value for value in values if value is not None]
            if finite:
                record[f"{metric}_mean"] = float(statistics.fmean(finite))
                record[f"{metric}_group_sd"] = float(statistics.stdev(finite)) if len(finite) > 1 else 0.0
                record[f"{metric}_n_groups"] = len(finite)
            else:
                record[f"{metric}_mean"] = None
                record[f"{metric}_group_sd"] = None
                record[f"{metric}_n_groups"] = 0
        result.append(record)
    return result


def summarize_swinir_seeds(
    rows: Iterable[Mapping[str, Any]],
    *,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, Any]]:
    """汇总三个训练 seed 的 group 均值；seed SD 不等于置信区间。"""
    seed_rows = summarize_by_seed(rows, metrics=metrics)
    grouped: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        for metric in metrics:
            grouped[(int(row["look"]), metric)].append(row)
    result: list[dict[str, Any]] = []
    for (look, metric), current in sorted(grouped.items()):
        values = [float(row[f"{metric}_mean"]) for row in current if row[f"{metric}_mean"] is not None]
        if not values:
            mean_value = std_value = min_value = max_value = None
        else:
            mean_value = float(statistics.fmean(values))
            std_value = float(statistics.stdev(values)) if len(values) > 1 else 0.0
            min_value, max_value = min(values), max(values)
        result.append({
            "look": look,
            "metric": metric,
            "mean_of_seed_means": mean_value,
            "std_between_seed_means": std_value,
            "min_seed_mean": min_value,
            "max_seed_mean": max_value,
            "n_seeds": len(values),
            "n_groups_per_seed": min((int(row[f"{metric}_n_groups"]) for row in current), default=0),
            "uncertainty_scope": "between-seed SD is descriptive; no seed-level CI or independent confirmation",
        })
    return result


def _mean_across_seeds(rows: Sequence[Mapping[str, Any]], *, metrics: Sequence[str]) -> list[dict[str, Any]]:
    indexed: dict[int, dict[tuple[int, int], Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (int(row["group_id"]), int(row["look"]))
        seed = int(row["seed"])
        if key in indexed[seed]:
            raise ValueError(f"duplicate SwinIR seed group/look row: {seed}/{key}")
        indexed[seed][key] = row
    if set(indexed) != set(SEEDS):
        raise ValueError("SwinIR group mean must include all three frozen seeds")
    reference = set(indexed[SEEDS[0]])
    if any(set(indexed[seed]) != reference for seed in SEEDS[1:]):
        raise ValueError("SwinIR seeds do not share identical group/look coverage")
    output: list[dict[str, Any]] = []
    for key in sorted(reference):
        sources = [indexed[seed][key] for seed in SEEDS]
        record: dict[str, Any] = {
            "model_id": "SwinIR_mean_of_3_seeds",
            "group_id": key[0],
            "look": key[1],
            "n_training_seeds": 3,
            "noise_replicates_averaged_per_seed": 3,
            "selection_or_model_choice": True,
            "test_set_accessed": False,
            "test_set_used": False,
            "scene_type": sources[0].get("scene_type", ""),
            "generator_mode": sources[0].get("generator_mode", ""),
        }
        if any((row.get("scene_type"), row.get("generator_mode")) != (sources[0].get("scene_type"), sources[0].get("generator_mode")) for row in sources[1:]):
            raise ValueError(f"SwinIR scene metadata differs across seeds at {key}")
        for metric in metrics:
            values = [_number(row.get(metric)) for row in sources]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"SwinIR metric applicability differs across seeds at {key}: {metric}")
            else:
                record[metric] = float(statistics.fmean(value for value in values if value is not None))
        output.append(record)
    return output


def _paired_bootstrap_rows(
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    resamples: int = 10_000,
) -> list[dict[str, Any]]:
    candidate = {(int(row["group_id"]), int(row["look"])): row for row in candidate_rows}
    baseline_by_model: dict[str, dict[tuple[int, int], Mapping[str, Any]]] = defaultdict(dict)
    for row in baseline_rows:
        model = str(row["model_id"])
        key = (int(row["group_id"]), int(row["look"]))
        if key in baseline_by_model[model]:
            raise ValueError(f"duplicate I5 baseline group/look: {model}/{key}")
        baseline_by_model[model][key] = row
    result: list[dict[str, Any]] = []
    for comparator in COMPARATORS:
        if comparator not in baseline_by_model or set(baseline_by_model[comparator]) != set(candidate):
            raise ValueError(f"I5 comparator {comparator} does not match SwinIR Screen coverage")
        for look in LOOKS:
            keys = sorted(key for key in candidate if key[1] == look)
            for metric_index, metric in enumerate(BOOTSTRAP_METRICS):
                left: list[float] = []
                right: list[float] = []
                for key in keys:
                    c = _number(candidate[key].get(metric))
                    b = _number(baseline_by_model[comparator][key].get(metric))
                    if (c is None) != (b is None):
                        raise ValueError(f"I5 paired metric applicability differs for {comparator}/{key}/{metric}")
                    if c is not None and b is not None:
                        left.append(b)
                        right.append(c)
                if not left:
                    continue
                seed = 202612130 + (COMPARATORS.index(comparator) * 100) + (LOOKS.index(look) * 10) + metric_index
                interval = paired_group_bootstrap(left, right, seed=seed, resamples=resamples)
                result.append({
                    "candidate": "SwinIR_mean_of_3_seeds",
                    "comparator": comparator,
                    "comparator_inference_available": COMPARATOR_INFERENCE_AVAILABLE[comparator],
                    "look": look,
                    "metric": metric,
                    **interval,
                    "interval_scope": "bootstrap over paired Screen groups; conditional on the three trained seeds; not an independent gate",
                    "multiple_comparisons_adjustment": "none; exploratory Screen only",
                    "selection_or_model_choice": True,
                    "test_set_accessed": False,
                    "test_set_used": False,
                })
    return result


def _validate_and_load_evaluation(seed: int, replicate: int) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    protocol_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_swinir_screen_seed{seed}_rep{replicate:02d}_v3.json"
    protocol = verify_frozen_protocol(protocol_path)
    if protocol.get("phase") != "I5-SWINIR-SCREEN" or protocol.get("training_seed") != seed:
        raise ValueError(f"SwinIR protocol seed/phase mismatch: {protocol_path}")
    if protocol.get("dataset", {}).get("role") != "i1_screen_v2" or protocol.get("screen_noise_replicate") != replicate:
        raise ValueError(f"SwinIR protocol role/replicate mismatch: {protocol_path}")
    for flag in ("test_set_accessed", "test_set_used", "final_payload_accessed"):
        if protocol.get(flag) is not False:
            raise ValueError(f"SwinIR protocol must declare {flag}=false")
    output_root = REPO / protocol["output_root"]
    manifest = json.loads((output_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("SwinIR evaluation manifest protocol hash mismatch")
    dataset = protocol["dataset"]
    for manifest_key, dataset_key in (
        ("scene_bank", "scene_bank_sha256"),
        ("scene_manifest", "scene_manifest_sha256"),
        ("noise_bank", "noise_bank_sha256"),
        ("noise_manifest", "noise_manifest_sha256"),
    ):
        if manifest.get("data_sha256", {}).get(manifest_key) != dataset.get(dataset_key):
            raise ValueError(f"SwinIR evaluation data hash mismatch: {manifest_key}")
        if sha256_file(REPO / dataset[manifest_key]) != dataset.get(dataset_key):
            raise ValueError(f"SwinIR evaluation input file hash mismatch: {manifest_key}")
    for filename, expected_key in (("per_group_metrics.csv", "per_group_metrics.csv"), ("summary_by_model_look.csv", "summary_by_model_look.csv")):
        if sha256_file(output_root / filename) != manifest.get("result_sha256", {}).get(expected_key):
            raise ValueError(f"SwinIR result hash mismatch: {filename}")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False or manifest.get("selection_or_model_choice") is not True:
        raise ValueError("SwinIR Screen evaluation manifest access flags are invalid")
    if manifest.get("source_sha256") != protocol.get("source_sha256"):
        raise ValueError("SwinIR evaluation source hashes differ from frozen protocol")
    if len(protocol.get("models", [])) != 1 or len(manifest.get("models", [])) != 1:
        raise ValueError("SwinIR Screen protocol must evaluate exactly one seed model")
    protocol_model, manifest_model = protocol["models"][0], manifest["models"][0]
    if protocol_model.get("model_id") != manifest_model.get("model_id") or manifest_model.get("model_name") != "swinir":
        raise ValueError("SwinIR model identity differs between protocol and output manifest")
    model_hash_mapping = (
        ("training_manifest_sha256", "training_manifest_sha256"),
        ("effective_config_sha256", "config_sha256"),
        ("runtime_sha256", "runtime_sha256"),
        ("checkpoint_sha256", "checkpoint_sha256"),
        ("training_protocol_sha256", "training_protocol_sha256"),
    )
    for protocol_key, manifest_key in model_hash_mapping:
        if protocol_model.get(protocol_key) != manifest_model.get(manifest_key):
            raise ValueError(f"SwinIR model hash differs between protocol and manifest: {protocol_key}")
    rows = _read_csv(output_root / "per_group_metrics.csv")
    expected_groups = list(range(*PHASE_I_GROUP_RANGES["i1_screen_v2"]))
    expected_keys = {(group, look) for group in expected_groups for look in LOOKS}
    observed: set[tuple[int, int]] = set()
    model_id = f"SwinIR_seed{seed}"
    for row in rows:
        key = (int(row["group_id"]), int(row["look"]))
        if key in observed:
            raise ValueError(f"duplicate SwinIR evaluation row: {seed}/{replicate}/{key}")
        observed.add(key)
        if row.get("model_id") != model_id or int(row.get("seed", -1)) != seed:
            raise ValueError("SwinIR evaluation output model/seed mismatch")
        for metric in METRICS:
            _number(row.get(metric, ""))
    if observed != expected_keys or len(rows) != len(expected_keys):
        raise ValueError(f"SwinIR evaluation coverage mismatch: {seed}/{replicate}")
    return rows, protocol, manifest


def _plot_screen(seed_summary: Sequence[Mapping[str, Any]], path: Path) -> None:
    panels = (
        ("psnr_db_mean", "PSNR（dB）", "高于较好"),
        ("edge_amplitude_mae_mean", "边缘幅值 MAE", "低于较好"),
        ("bright_point_pixel_mae_mean", "亮结构 pixel MAE", "低于较好"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    colors = ("#2166ac", "#b2182b", "#4d9221")
    for axis, (metric, label, direction) in zip(axes, panels):
        all_seed_values: dict[int, list[float]] = {}
        for seed_index, seed in enumerate(SEEDS):
            current = [row for row in seed_summary if int(row["seed"]) == seed]
            current.sort(key=lambda row: LOOKS.index(int(row["look"])))
            values = [float(row[metric]) for row in current]
            all_seed_values[seed] = values
            axis.plot(LOOKS, values, marker="o", linewidth=1.1, alpha=0.68, color=colors[seed_index], label=f"seed {seed}")
        means = [statistics.fmean(all_seed_values[seed][i] for seed in SEEDS) for i in range(len(LOOKS))]
        axis.plot(LOOKS, means, marker="s", color="#222222", linewidth=2.2, label="3 seed 均值")
        axis.set_xscale("log", base=2)
        axis.set_xticks(LOOKS, labels=[str(value) for value in LOOKS])
        axis.set_xlabel("等效 looks L")
        axis.set_ylabel(label)
        axis.set_title(f"{label}（{direction}）")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("SwinIR 5,000 updates：已消费 Screen 描述性结果", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze(*, bootstrap_resamples: int = 10_000) -> dict[str, Any]:
    started = time.perf_counter()
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    baseline_path = BASELINE_DIR / "i5_group_metrics_d3_i4_screen.csv"
    baseline_manifest_path = BASELINE_DIR / "analysis_manifest.json"
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    baseline_sha = sha256_file(baseline_path)
    expected_baseline_sha = baseline_manifest.get("outputs_sha256", {}).get("i5_group_metrics_d3_i4_screen.csv")
    if expected_baseline_sha and baseline_sha != expected_baseline_sha:
        raise ValueError("I5 v4 group metrics hash mismatch")
    baseline_rows = _read_csv(baseline_path)
    all_seed_rows: list[dict[str, Any]] = []
    evaluation_protocol_hashes: dict[str, str] = {}
    evaluation_manifest_hashes: dict[str, str] = {}
    evaluation_result_hashes: dict[str, str] = {}
    training_assets: dict[str, dict[str, str]] = {}
    model_profile_by_seed: dict[str, dict[str, Any]] = {}
    try:
        for seed in SEEDS:
            by_replicate: dict[int, list[dict[str, str]]] = {}
            for replicate in REPLICATES:
                rows, protocol, manifest = _validate_and_load_evaluation(seed, replicate)
                by_replicate[replicate] = rows
                key = f"seed{seed}_rep{replicate:02d}"
                evaluation_protocol_hashes[key] = str(protocol["protocol_sha256"])
                output_root = REPO / protocol["output_root"]
                evaluation_manifest_hashes[key] = sha256_file(output_root / "manifest.json")
                evaluation_result_hashes[key] = str(manifest["result_sha256"]["per_group_metrics.csv"])
                entry = protocol["models"][0]
                training_assets[f"seed{seed}"] = {
                    field: str(entry[field]) for field in (
                        "training_manifest_sha256", "effective_config_sha256", "runtime_sha256",
                        "checkpoint_sha256", "training_protocol_sha256",
                    )
                }
                if replicate == 1:
                    model_summary = manifest["models"][0]
                    run_dir = REPO / entry["run_dir"]
                    runtime_path = run_dir / "runtime.json"
                    if sha256_file(runtime_path) != entry["runtime_sha256"]:
                        raise ValueError(f"SwinIR seed {seed} training runtime hash mismatch")
                    training_runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
                    model_profile_by_seed[f"seed{seed}"] = {
                        "parameters": model_summary["parameter_count"],
                        "macs_per_lr_image": model_summary["macs_per_lr_image"],
                        "training_updates": training_runtime["updates"],
                        "training_best_step": model_summary["training_best_step"],
                        "training_elapsed_s": training_runtime["elapsed_s"],
                        "training_peak_cuda_memory_bytes": training_runtime["peak_cuda_memory_bytes"],
                        "evaluation_elapsed_s_by_noise_replicate": {},
                    }
                model_profile_by_seed[f"seed{seed}"]["evaluation_elapsed_s_by_noise_replicate"][f"rep{replicate:02d}"] = manifest["models"][0]["elapsed_s"]
            groups = list(range(*PHASE_I_GROUP_RANGES["i1_screen_v2"]))
            all_seed_rows.extend(aggregate_swinir_noise_replicates(by_replicate, expected_group_ids=groups, seed=seed, looks=LOOKS, metrics=METRICS))
        seed_summary = summarize_by_seed(all_seed_rows, metrics=METRICS)
        across_seed_summary = summarize_swinir_seeds(all_seed_rows, metrics=METRICS)
        candidate_group_rows = _mean_across_seeds(all_seed_rows, metrics=METRICS)
        paired = _paired_bootstrap_rows(candidate_group_rows, baseline_rows, resamples=bootstrap_resamples)
        subgroup_groups: dict[tuple[int, str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
        for row in all_seed_rows:
            subgroup_groups[(int(row["seed"]), str(row["generator_mode"]), str(row["scene_type"]), int(row["look"]))].append(row)
        subgroup_summary: list[dict[str, Any]] = []
        for (seed, generator_mode, scene_type, look), subset in sorted(subgroup_groups.items()):
            record: dict[str, Any] = {
                "seed": seed,
                "generator_mode": generator_mode,
                "scene_type": scene_type,
                "look": look,
                "n_groups": len(subset),
                "noise_replicates_averaged": 3,
                "test_set_accessed": False,
                "test_set_used": False,
            }
            for metric in METRICS:
                values = [value for row in subset if (value := _number(row.get(metric))) is not None]
                record[metric] = float(statistics.fmean(values)) if values else None
                record[f"{metric}_n_groups"] = len(values)
            subgroup_summary.append(record)
        failure_cases: list[dict[str, Any]] = []
        for seed in SEEDS:
            for look in (1, 4):
                current = [row for row in all_seed_rows if int(row["seed"]) == seed and int(row["look"]) == look]
                current.sort(key=lambda row: (float(row["psnr_db"]), int(row["group_id"])))
                for rank, row in enumerate(current[:10], start=1):
                    failure_cases.append({
                        "seed": seed,
                        "look": look,
                        "worst_psnr_rank": rank,
                        "group_id": row["group_id"],
                        "scene_type": row["scene_type"],
                        "generator_mode": row["generator_mode"],
                        "psnr_db": row["psnr_db"],
                        "edge_amplitude_mae": row["edge_amplitude_mae"],
                        "bright_point_pixel_mae": row["bright_point_pixel_mae"],
                        "selection_or_model_choice": True,
                        "test_set_accessed": False,
                        "test_set_used": False,
                    })

        OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
        _write_csv(OUTPUT_DIR / "per_group_seed_metrics.csv", all_seed_rows)
        _write_csv(OUTPUT_DIR / "seed_summary.csv", seed_summary)
        _write_csv(OUTPUT_DIR / "across_seed_summary.csv", across_seed_summary)
        _write_csv(OUTPUT_DIR / "paired_group_bootstrap.csv", paired)
        _write_csv(OUTPUT_DIR / "subgroup_summary.csv", subgroup_summary)
        _write_csv(OUTPUT_DIR / "failure_cases_l1_l4.csv", failure_cases)
        figure_path = OUTPUT_DIR / "i5_swinir_screen_metrics.png"
        _plot_screen(seed_summary, figure_path)
        result_files = [
            "per_group_seed_metrics.csv", "seed_summary.csv", "across_seed_summary.csv",
            "paired_group_bootstrap.csv", "subgroup_summary.csv", "failure_cases_l1_l4.csv",
            "i5_swinir_screen_metrics.png",
        ]
        run_times: list[tuple[Path, float]] = []
        for runtime_path in sorted(RUN_ROOT.glob("**/runtime.json")):
            runtime_record = json.loads(runtime_path.read_text(encoding="utf-8"))
            elapsed = runtime_record.get("elapsed_s")
            if isinstance(elapsed, (int, float)) and math.isfinite(float(elapsed)) and elapsed >= 0:
                run_times.append((runtime_path, float(elapsed)))
        elapsed_total = sum(value for _, value in run_times)
        manifest = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "analysis_id": "i5_swinir_screen_analysis_v2",
            "status": "DESCRIPTIVE_SCREEN_COMPLETE_NOT_PROMOTED",
            "evaluation_protocol_sha256": evaluation_protocol_hashes,
            "evaluation_manifest_sha256": evaluation_manifest_hashes,
            "evaluation_result_sha256": evaluation_result_hashes,
            "training_assets_by_seed": training_assets,
            "baseline_source": str(baseline_path.relative_to(REPO)),
            "baseline_sha256": baseline_sha,
            "baseline_analysis_manifest_sha256": sha256_file(baseline_manifest_path),
            "baseline_protocol_sha256": [item["protocol_sha256"] for item in baseline_manifest.get("evaluation_protocols", [])],
            "baseline_classical_protocol_sha256": [item["protocol_sha256"] for item in baseline_manifest.get("classical_evaluation_protocols", [])],
            "source_sha256": sha256_file(Path(__file__)),
            "model_profile_by_seed": model_profile_by_seed,
            "recorded_phase_i_run_time_inventory": {
                "runtime_json_count": len(run_times),
                "elapsed_s_sum": elapsed_total,
                "elapsed_hours_sum": elapsed_total / 3600.0,
                "initial_budget_reference_hours": 8.0,
                "remaining_hours_to_reference": max(0.0, 8.0 - elapsed_total / 3600.0),
                "scope": "sum of elapsed_s in run runtime.json files; includes small model-training/preflight runs and is a budget ledger, not wall-clock session duration",
            },
            "rows": {
                "per_group_seed_metrics": len(all_seed_rows),
                "across_seed_group_metrics": len(candidate_group_rows),
                "paired_group_bootstrap": len(paired),
                "subgroup_summary": len(subgroup_summary),
                "failure_cases_l1_l4": len(failure_cases),
            },
            "statistics": {
                "noise_replicates_averaged_within_seed_group_look": 3,
                "training_seeds": list(SEEDS),
                "bootstrap_resamples": bootstrap_resamples,
                "bootstrap_scope": "paired Screen group resampling conditional on the three trained seeds",
                "seed_uncertainty": "reported as mean and sample SD across three training seeds; no seed-level CI",
                "multiple_comparisons_adjustment": "none; exploratory descriptive Screen",
            },
            "claims_boundary": "I5 Screen was previously consumed for method/model choice. SwinIR received only 5,000 updates; comparisons are not train-sufficient or independent-confirmation evidence. No success gate is adjudicated and Final remains sealed.",
            "selection_or_model_choice": True,
            "independent_validation": False,
            "final_payload_accessed": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False,
            "historical_phase_g_or_h_evaluation_payload_used": False,
            "result_sha256": {name: sha256_file(OUTPUT_DIR / name) for name in result_files},
            "elapsed_s": time.perf_counter() - started,
        }
        with (OUTPUT_DIR / "analysis_manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        return manifest
    except Exception as error:
        if OUTPUT_DIR.exists() and not (OUTPUT_DIR / "analysis_manifest.json").exists():
            with (OUTPUT_DIR / "failure.json").open("x", encoding="utf-8") as stream:
                json.dump({
                    "status": "FAILED",
                    "exception_type": type(error).__name__,
                    "exception_message": str(error),
                    "test_set_accessed": False,
                    "test_set_used": False,
                    "final_payload_accessed": False,
                }, stream, ensure_ascii=False, sort_keys=True, indent=2)
                stream.write("\n")
        raise


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    print(json.dumps(analyze(bootstrap_resamples=args.bootstrap_resamples), ensure_ascii=False, sort_keys=True, indent=2))
