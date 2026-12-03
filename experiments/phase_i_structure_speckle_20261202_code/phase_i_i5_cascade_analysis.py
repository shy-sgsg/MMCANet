"""校验并汇总 I5 两种学习级联的 Screen 结果。"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib import font_manager

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
OUTPUT_DIR = RUN_ROOT / "i5_cascade_screen_analysis_v3"
BASELINE_DIR = RUN_ROOT / "i5_screen_addendum_analysis_v4"
SWINIR_DIR = RUN_ROOT / "i5_swinir_screen_analysis_v2"
MODELS = ("cascade_dn_sr", "cascade_sr_dn")
SEEDS = (202612201, 202612202, 202612203)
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
    "psnr_db", "edge_amplitude_mae", "bright_point_pixel_mae",
    "flat_residual_noise_energy", "false_bright_structure_rate",
)
BASELINE_MODELS = (
    "D3_EDSR_40K", "C0", "C1", "C2", "C3", "Lee_Bicubic_X2", "Bicubic_X2",
    "SwinIR_mean_of_3_seeds",
)
COMPARATOR_INFERENCE_AVAILABLE = {name: name != "C3" for name in BASELINE_MODELS}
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
        raise ValueError("I5 cascade 指标含 NaN 或 Inf")
    return number


def aggregate_noise_replicates(
    rows_by_replicate: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    expected_group_ids: Iterable[int],
    model_name: str,
    seed: int,
    looks: Sequence[int] = LOOKS,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, Any]]:
    """在相同训练 seed/group/look 内平均三份固定噪声 realization。"""
    if set(rows_by_replicate) != set(REPLICATES):
        raise ValueError("级联 noise replicate 覆盖必须恰为 1..3")
    groups = [int(value) for value in expected_group_ids]
    look_values = [int(value) for value in looks]
    if not groups or len(groups) != len(set(groups)) or not look_values or len(look_values) != len(set(look_values)):
        raise ValueError("group/look 必须非空且唯一")
    expected = {(group, look) for group in groups for look in look_values}
    model_id = f"{model_name}_seed{int(seed)}"
    metadata_fields = ("scene_type", "generator_mode", "condition_mode", "condition_looks")
    indexed: dict[int, dict[tuple[int, int], dict[str, Any]]] = {}
    for replicate in REPLICATES:
        current: dict[tuple[int, int], dict[str, Any]] = {}
        for raw in rows_by_replicate[replicate]:
            row = dict(raw)
            if str(row.get("model_id")) != model_id or int(row.get("seed", -1)) != int(seed):
                raise ValueError("级联结果 model/seed 与冻结训练 seed 不一致")
            if row.get("test_set_accessed") not in (None, False, "False") or row.get("test_set_used") not in (None, False, "False"):
                raise ValueError("级联 Screen 结果不能访问 test")
            key = (int(row["group_id"]), int(row["look"]))
            if key in current:
                raise ValueError(f"重复的 cascade group/look 行：{replicate}/{key}")
            current[key] = row
        if set(current) != expected:
            raise ValueError(f"cascade replicate {replicate} group/look coverage 不完整")
        indexed[replicate] = current

    output: list[dict[str, Any]] = []
    for key in sorted(expected):
        source_rows = [indexed[replicate][key] for replicate in REPLICATES]
        record: dict[str, Any] = {
            "model_id": model_id,
            "model_name": model_name,
            "seed": int(seed),
            "group_id": key[0],
            "look": key[1],
            "noise_replicates_averaged": len(REPLICATES),
            "selection_or_model_choice": True,
            "test_set_accessed": False,
            "test_set_used": False,
        }
        for name in metadata_fields:
            values = [row.get(name, "") for row in source_rows]
            if any(value != values[0] for value in values[1:]):
                raise ValueError(f"cascade replicate metadata mismatch {name} at {key}")
            record[name] = values[0]
        for metric in metrics:
            values = [_number(row.get(metric)) for row in source_rows]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"cascade metric applicability differs across replicates at {key}: {metric}")
            else:
                record[metric] = float(statistics.fmean(value for value in values if value is not None))
        output.append(record)
    return output


def mean_across_seeds(
    rows: Iterable[Mapping[str, Any]],
    *,
    model_name: str,
    expected_seeds: Sequence[int] = SEEDS,
    expected_group_ids: Iterable[int],
    looks: Sequence[int] = LOOKS,
    metrics: Sequence[str] = METRICS,
) -> list[dict[str, Any]]:
    """逐基础组先对三个训练 seed 取均值，保留组为配对 bootstrap 单位。"""
    seeds = [int(value) for value in expected_seeds]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("级联 Screen 汇总必须显式包含三个不同 seed")
    groups = [int(value) for value in expected_group_ids]
    look_values = [int(value) for value in looks]
    expected = {(group, look) for group in groups for look in look_values}
    indexed: dict[int, dict[tuple[int, int], dict[str, Any]]] = defaultdict(dict)
    for raw in rows:
        row = dict(raw)
        seed = int(row["seed"])
        if seed not in seeds or row.get("model_name") != model_name:
            raise ValueError("cascade mean 包含非冻结 model/seed")
        key = (int(row["group_id"]), int(row["look"]))
        if key in indexed[seed]:
            raise ValueError(f"cascade seed group/look 重复：{seed}/{key}")
        indexed[seed][key] = row
    if set(indexed) != set(seeds) or any(set(indexed[seed]) != expected for seed in seeds):
        raise ValueError("cascade seeds 必须完整覆盖相同 group/look 矩阵")

    output: list[dict[str, Any]] = []
    for key in sorted(expected):
        source_rows = [indexed[seed][key] for seed in seeds]
        for field in ("scene_type", "generator_mode"):
            if any(row.get(field) != source_rows[0].get(field) for row in source_rows[1:]):
                raise ValueError(f"cascade seed metadata mismatch {field} at {key}")
        record: dict[str, Any] = {
            "model_id": f"{model_name}_mean_of_3_seeds",
            "model_name": model_name,
            "group_id": key[0],
            "look": key[1],
            "n_training_seeds": 3,
            "noise_replicates_averaged_per_seed": 3,
            "scene_type": source_rows[0].get("scene_type", ""),
            "generator_mode": source_rows[0].get("generator_mode", ""),
            "selection_or_model_choice": True,
            "test_set_accessed": False,
            "test_set_used": False,
        }
        for metric in metrics:
            values = [_number(row.get(metric)) for row in source_rows]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"cascade metric applicability differs across seeds at {key}: {metric}")
            else:
                record[metric] = float(statistics.fmean(value for value in values if value is not None))
        output.append(record)
    return output


def _load_evaluation(model_name: str, seed: int, replicate: int) -> tuple[list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    protocol_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_{model_name}_seed{seed}_rep{replicate:02d}_v1.json"
    protocol = verify_frozen_protocol(protocol_path)
    if protocol.get("phase") != "I5-CASCADE-SCREEN" or protocol.get("training_seed") != seed:
        raise ValueError(f"cascade protocol phase/seed mismatch: {protocol_path}")
    if protocol.get("dataset", {}).get("role") != "i1_screen_v2" or protocol.get("screen_noise_replicate") != replicate:
        raise ValueError(f"cascade protocol role/replicate mismatch: {protocol_path}")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
        if protocol.get(flag) is not False:
            raise ValueError(f"cascade protocol must declare {flag}=false")
    output_root = REPO / protocol["output_root"]
    manifest_path = output_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("cascade evaluation manifest protocol hash mismatch")
    dataset = protocol["dataset"]
    for manifest_key, dataset_key in (("scene_bank", "scene_bank_sha256"), ("scene_manifest", "scene_manifest_sha256"), ("noise_bank", "noise_bank_sha256"), ("noise_manifest", "noise_manifest_sha256")):
        if manifest.get("data_sha256", {}).get(manifest_key) != dataset.get(dataset_key):
            raise ValueError(f"cascade evaluation data hash mismatch: {manifest_key}")
        if sha256_file(REPO / dataset[manifest_key]) != dataset.get(dataset_key):
            raise ValueError(f"cascade input bank hash mismatch: {manifest_key}")
    for filename in ("per_group_metrics.csv", "summary_by_model_look.csv"):
        if sha256_file(output_root / filename) != manifest.get("result_sha256", {}).get(filename):
            raise ValueError(f"cascade evaluation output hash mismatch: {filename}")
    if manifest.get("source_sha256") != protocol.get("source_sha256") or manifest.get("test_set_used") is not False or manifest.get("test_set_accessed") is not False or manifest.get("selection_or_model_choice") is not True:
        raise ValueError("cascade evaluation manifest source/access flags mismatch")
    if len(protocol.get("models", [])) != 1 or len(manifest.get("models", [])) != 1:
        raise ValueError("cascade evaluation must contain exactly one trained model")
    protocol_model, result_model = protocol["models"][0], manifest["models"][0]
    if protocol_model.get("model_name") != model_name or result_model.get("model_name") != model_name:
        raise ValueError("cascade model identity mismatch")
    expected_model_id = f"{model_name}_seed{seed}"
    if protocol_model.get("model_id") != expected_model_id or result_model.get("model_id") != expected_model_id:
        raise ValueError("cascade model ID mismatch")
    asset_map = (
        ("training_manifest_sha256", "training_manifest_sha256"),
        ("effective_config_sha256", "config_sha256"),
        ("runtime_sha256", "runtime_sha256"),
        ("checkpoint_sha256", "checkpoint_sha256"),
        ("training_protocol_sha256", "training_protocol_sha256"),
    )
    for protocol_key, result_key in asset_map:
        if protocol_model.get(protocol_key) != result_model.get(result_key):
            raise ValueError(f"cascade training asset hash mismatch: {protocol_key}")
    rows = _read_csv(output_root / "per_group_metrics.csv")
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    expected_groups = list(range(start, stop))
    expected_keys = {(group, look) for group in expected_groups for look in LOOKS}
    observed: set[tuple[int, int]] = set()
    for row in rows:
        key = (int(row["group_id"]), int(row["look"]))
        if key in observed:
            raise ValueError(f"duplicate cascade result row: {model_name}/{seed}/{replicate}/{key}")
        observed.add(key)
        if row.get("model_id") != expected_model_id or int(row.get("seed", -1)) != seed:
            raise ValueError("cascade result row model/seed mismatch")
        for metric in METRICS:
            _number(row.get(metric, ""))
    if observed != expected_keys or len(rows) != len(expected_keys) or manifest.get("rows") != len(expected_keys):
        raise ValueError(f"cascade result coverage mismatch: {model_name}/{seed}/{replicate}")
    return rows, protocol, manifest


def _summarize_by_seed(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_name"]), int(row["seed"]), int(row["look"]))].append(row)
    result: list[dict[str, Any]] = []
    for (model_name, seed, look), current in sorted(grouped.items()):
        record: dict[str, Any] = {
            "model_name": model_name, "seed": seed, "look": look,
            "n_groups": len(current), "noise_replicates_averaged_per_group": 3,
            "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False,
        }
        for metric in METRICS:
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


def _summarize_across_seeds(seed_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        model_name = str(row["model_name"])
        for metric in METRICS:
            grouped[(model_name, int(row["look"]), metric)].append(row)
    result: list[dict[str, Any]] = []
    for (model_name, look, metric), current in sorted(grouped.items()):
        values = [float(row[f"{metric}_mean"]) for row in current if row[f"{metric}_mean"] is not None]
        result.append({
            "model_name": model_name,
            "look": look,
            "metric": metric,
            "mean_of_seed_means": float(statistics.fmean(values)) if values else None,
            "std_between_seed_means": float(statistics.stdev(values)) if len(values) > 1 else (0.0 if values else None),
            "min_seed_mean": min(values) if values else None,
            "max_seed_mean": max(values) if values else None,
            "n_seeds": len(values),
            "uncertainty_scope": "sample SD across three trained seeds; no seed-level CI or independent confirmation",
        })
    return result


def _load_baselines() -> tuple[list[dict[str, str]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    path = BASELINE_DIR / "i5_group_metrics_d3_i4_screen.csv"
    manifest_path = BASELINE_DIR / "analysis_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = manifest.get("outputs_sha256", {}).get(path.name)
    if expected_hash and sha256_file(path) != expected_hash:
        raise ValueError("I5 v4 baseline group metrics hash mismatch")
    rows = _read_csv(path)
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    keys = {(group, look) for group in range(start, stop) for look in LOOKS}
    baseline_by_model: dict[str, dict[tuple[int, int], dict[str, str]]] = defaultdict(dict)
    for row in rows:
        model = row["model_id"]
        key = (int(row["group_id"]), int(row["look"]))
        if key in baseline_by_model[model]:
            raise ValueError(f"duplicate baseline group/look: {model}/{key}")
        baseline_by_model[model][key] = row
    if set(baseline_by_model) != set(BASELINE_MODELS[:-1]) or any(set(indexed) != keys for indexed in baseline_by_model.values()):
        raise ValueError("I5 baseline group/look coverage mismatch")

    swinir_path = SWINIR_DIR / "per_group_seed_metrics.csv"
    swinir_manifest_path = SWINIR_DIR / "analysis_manifest.json"
    swinir_manifest = json.loads(swinir_manifest_path.read_text(encoding="utf-8"))
    expected_swinir_hash = swinir_manifest.get("result_sha256", {}).get(swinir_path.name)
    swinir_summary_path = SWINIR_DIR / "across_seed_summary.csv"
    expected_swinir_summary_hash = swinir_manifest.get("result_sha256", {}).get(swinir_summary_path.name)
    if not expected_swinir_hash or sha256_file(swinir_path) != expected_swinir_hash:
        raise ValueError("SwinIR comparator per-group metrics hash mismatch")
    if not expected_swinir_summary_hash or sha256_file(swinir_summary_path) != expected_swinir_summary_hash:
        raise ValueError("SwinIR comparator across-seed summary hash mismatch")
    swinir_source = REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_i5_swinir_analysis.py"
    if sha256_file(swinir_source) != swinir_manifest.get("source_sha256"):
        raise ValueError("SwinIR comparator analysis source hash mismatch")
    if swinir_manifest.get("test_set_accessed") is not False or swinir_manifest.get("test_set_used") is not False:
        raise ValueError("SwinIR comparator manifest access flags are invalid")
    swinir_rows = _read_csv(swinir_path)
    by_seed: dict[int, dict[tuple[int, int], dict[str, str]]] = defaultdict(dict)
    for row in swinir_rows:
        seed = int(row["seed"])
        key = (int(row["group_id"]), int(row["look"]))
        if key in by_seed[seed]:
            raise ValueError(f"duplicate SwinIR seed group/look: {seed}/{key}")
        by_seed[seed][key] = row
    if set(by_seed) != {202612101, 202612102, 202612103} or any(set(indexed) != keys for indexed in by_seed.values()):
        raise ValueError("SwinIR comparator must include all three frozen seeds and complete coverage")
    swinir_group_rows: list[dict[str, Any]] = []
    for key in sorted(keys):
        source = [by_seed[seed][key] for seed in sorted(by_seed)]
        record: dict[str, Any] = {
            "model_id": "SwinIR_mean_of_3_seeds", "group_id": key[0], "look": key[1],
            "scene_type": source[0].get("scene_type", ""),
            "generator_mode": source[0].get("generator_mode", ""),
        }
        for metric in METRICS:
            values = [_number(row.get(metric)) for row in source]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"SwinIR metric applicability differs across seed at {key}/{metric}")
            else:
                record[metric] = float(statistics.fmean(value for value in values if value is not None))
        swinir_group_rows.append(record)
    baseline_by_model["SwinIR_mean_of_3_seeds"] = {
        (int(row["group_id"]), int(row["look"])): row for row in swinir_group_rows
    }
    return rows, baseline_by_model, {
        "path": str(path.relative_to(REPO)),
        "sha256": sha256_file(path),
        "manifest_sha256": sha256_file(manifest_path),
        "swinir_source_path": str(swinir_source.relative_to(REPO)),
        "swinir_source_sha256": sha256_file(swinir_source),
        "swinir_analysis_manifest_sha256": sha256_file(swinir_manifest_path),
        "swinir_group_metrics_sha256": expected_swinir_hash,
        "swinir_across_seed_summary_sha256": expected_swinir_summary_hash,
    }


def _bootstrap_comparisons(
    candidate_groups: Mapping[str, Sequence[Mapping[str, Any]]],
    baseline_by_model: Mapping[str, Mapping[tuple[int, int], Mapping[str, Any]]],
    *,
    resamples: int,
) -> list[dict[str, Any]]:
    comparisons: list[dict[str, Any]] = []
    comparators = (*BASELINE_MODELS, "cascade_other")
    for model_name in MODELS:
        candidate = {(int(row["group_id"]), int(row["look"])): row for row in candidate_groups[model_name]}
        for comparator in comparators:
            if comparator == "cascade_other":
                other_name = MODELS[1] if model_name == MODELS[0] else MODELS[0]
                other = {(int(row["group_id"]), int(row["look"])): row for row in candidate_groups[other_name]}
                inference_available = True
            else:
                other = dict(baseline_by_model[comparator])
                inference_available = COMPARATOR_INFERENCE_AVAILABLE.get(comparator, True)
            if set(other) != set(candidate):
                raise ValueError(f"paired Screen group/look coverage differs: {model_name}/{comparator}")
            for look in LOOKS:
                keys = sorted(key for key in candidate if key[1] == look)
                for metric_index, metric in enumerate(BOOTSTRAP_METRICS):
                    baseline_values: list[float] = []
                    candidate_values: list[float] = []
                    for key in keys:
                        left = _number(other[key].get(metric))
                        right = _number(candidate[key].get(metric))
                        if (left is None) != (right is None):
                            raise ValueError(f"paired metric applicability differs: {model_name}/{comparator}/{key}/{metric}")
                        if left is not None and right is not None:
                            baseline_values.append(left)
                            candidate_values.append(right)
                    if not baseline_values:
                        continue
                    seed = 202612300 + MODELS.index(model_name) * 1000 + comparators.index(comparator) * 100 + LOOKS.index(look) * 10 + metric_index
                    result = paired_group_bootstrap(baseline_values, candidate_values, seed=seed, resamples=resamples)
                    comparisons.append({
                        "candidate": model_name,
                        "comparator": comparator,
                        "comparator_inference_available": inference_available,
                        "look": look,
                        "metric": metric,
                        **result,
                        "delta_direction": "candidate_minus_comparator; positive always means larger metric",
                        "interval_scope": "paired bootstrap over 512 Screen groups conditional on the three trained candidate seeds; no seed-level CI",
                        "multiple_comparisons_adjustment": "none; exploratory consumed Screen only",
                        "selection_or_model_choice": True,
                        "test_set_accessed": False,
                        "test_set_used": False,
                    })
    return comparisons


def _subgroup_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str, str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["model_name"]), int(row["seed"]), str(row["generator_mode"]), str(row["scene_type"]), int(row["look"]))].append(row)
    result: list[dict[str, Any]] = []
    for (model_name, seed, generator_mode, scene_type, look), current in sorted(grouped.items()):
        record = {
            "model_name": model_name, "seed": seed, "generator_mode": generator_mode,
            "scene_type": scene_type, "look": look, "n_groups": len(current),
            "noise_replicates_averaged": 3, "test_set_accessed": False, "test_set_used": False,
        }
        for metric in METRICS:
            values = [value for row in current if (value := _number(row.get(metric))) is not None]
            record[metric] = float(statistics.fmean(values)) if values else None
            record[f"{metric}_n_groups"] = len(values)
        result.append(record)
    return result


def _failure_cases(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for model_name in MODELS:
        for seed in SEEDS:
            for look in (1, 4):
                current = [row for row in rows if row["model_name"] == model_name and int(row["seed"]) == seed and int(row["look"]) == look]
                current.sort(key=lambda row: (float(row["psnr_db"]), int(row["group_id"])))
                for rank, row in enumerate(current[:10], start=1):
                    result.append({
                        "model_name": model_name, "seed": seed, "look": look,
                        "worst_psnr_rank": rank, "group_id": row["group_id"],
                        "scene_type": row["scene_type"], "generator_mode": row["generator_mode"],
                        "psnr_db": row["psnr_db"], "edge_amplitude_mae": row["edge_amplitude_mae"],
                        "bright_point_pixel_mae": row["bright_point_pixel_mae"],
                        "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False,
                    })
    return result


def _plot(summary: Sequence[Mapping[str, Any]], path: Path) -> None:
    panel_defs = (
        ("psnr_db_mean", "PSNR（dB）"),
        ("edge_amplitude_mae_mean", "边缘幅值 MAE"),
        ("bright_point_pixel_mae_mean", "亮结构 pixel MAE"),
    )
    shown = (*MODELS, "D3_EDSR_40K", "C0", "SwinIR_mean_of_3_seeds")
    palette = {MODELS[0]: "#2166ac", MODELS[1]: "#b2182b", "D3_EDSR_40K": "#4d9221", "C0": "#762a83", "SwinIR_mean_of_3_seeds": "#e08214"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for axis, (metric, label) in zip(axes, panel_defs):
        for model in shown:
            if model in MODELS:
                subset = [row for row in summary if row["model_name"] == model]
                values = [
                    float(statistics.fmean(float(row[metric]) for row in subset if int(row["look"]) == look))
                    for look in LOOKS
                ]
                axis.plot(LOOKS, values, marker="o", color=palette[model], linewidth=2.0, label=model)
            else:
                base_rows, _baseline_by_model, _meta = _load_baselines()
                if model == "SwinIR_mean_of_3_seeds":
                    source = _read_csv(SWINIR_DIR / "across_seed_summary.csv")
                    values = [float(next(row["mean_of_seed_means"] for row in source if int(row["look"]) == look and row["metric"] == metric.removesuffix("_mean"))) for look in LOOKS]
                else:
                    source_rows = [row for row in base_rows if row["model_id"] == model]
                    values = []
                    for look in LOOKS:
                        current = [_number(row.get(metric.removesuffix("_mean"))) for row in source_rows if int(row["look"]) == look]
                        finite = [value for value in current if value is not None]
                        values.append(float(statistics.fmean(finite)))
                axis.plot(LOOKS, values, marker="s", color=palette[model], linewidth=1.6, linestyle="--", label=model)
        axis.set_xscale("log", base=2)
        axis.set_xticks(LOOKS, labels=[str(value) for value in LOOKS])
        axis.set_xlabel("等效 looks L")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("I5 学习级联与参考基线：已消费 Screen 描述性结果")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze(*, bootstrap_resamples: int = 10_000) -> dict[str, Any]:
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    if bootstrap_resamples < 100:
        raise ValueError("bootstrap_resamples 必须 >=100")
    started = dt.datetime.now(dt.timezone.utc)
    all_seed_rows: list[dict[str, Any]] = []
    protocol_hashes: dict[str, str] = {}
    evaluation_manifest_hashes: dict[str, str] = {}
    evaluation_result_hashes: dict[str, str] = {}
    training_assets: dict[str, dict[str, str]] = {}
    model_profiles: dict[str, dict[str, Any]] = {}
    evaluation_elapsed: dict[str, float] = {}
    for model_name in MODELS:
        for seed in SEEDS:
            rows_by_replicate: dict[int, list[dict[str, str]]] = {}
            for replicate in REPLICATES:
                rows, protocol, manifest = _load_evaluation(model_name, seed, replicate)
                rows_by_replicate[replicate] = rows
                key = f"{model_name}_seed{seed}_rep{replicate:02d}"
                protocol_hashes[key] = str(protocol["protocol_sha256"])
                output_root = REPO / protocol["output_root"]
                evaluation_manifest_hashes[key] = sha256_file(output_root / "manifest.json")
                evaluation_result_hashes[key] = str(manifest["result_sha256"]["per_group_metrics.csv"])
                evaluation_elapsed[key] = float(manifest["elapsed_s"])
                entry = protocol["models"][0]
                training_assets[f"{model_name}_seed{seed}"] = {field: str(entry[field]) for field in (
                    "training_manifest_sha256", "effective_config_sha256", "runtime_sha256", "checkpoint_sha256", "training_protocol_sha256",
                )}
                if replicate == 1:
                    profile = manifest["models"][0]
                    run_dir = REPO / entry["run_dir"]
                    runtime_path = run_dir / "runtime.json"
                    if sha256_file(runtime_path) != entry["runtime_sha256"]:
                        raise ValueError("cascade training runtime hash mismatch")
                    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
                    model_profiles[f"{model_name}_seed{seed}"] = {
                        "parameters": profile["parameter_count"],
                        "macs_per_lr_image": profile["macs_per_lr_image"],
                        "training_updates": runtime["updates"],
                        "training_best_step": profile["training_best_step"],
                        "training_elapsed_s": runtime["elapsed_s"],
                        "training_peak_cuda_memory_bytes": runtime["peak_cuda_memory_bytes"],
                        "screen_evaluation_elapsed_s_by_replicate": {},
                    }
                model_profiles[f"{model_name}_seed{seed}"]["screen_evaluation_elapsed_s_by_replicate"][f"rep{replicate:02d}"] = manifest["models"][0]["elapsed_s"]
            start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
            all_seed_rows.extend(aggregate_noise_replicates(
                rows_by_replicate, expected_group_ids=range(start, stop),
                model_name=model_name, seed=seed, looks=LOOKS, metrics=METRICS,
            ))

    seed_summary = _summarize_by_seed(all_seed_rows)
    across_seed_summary = _summarize_across_seeds(seed_summary)
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    expected_groups = range(start, stop)
    candidate_groups = {
        model_name: mean_across_seeds(
            [row for row in all_seed_rows if row["model_name"] == model_name],
            model_name=model_name, expected_seeds=SEEDS,
            expected_group_ids=expected_groups, looks=LOOKS, metrics=METRICS,
        )
        for model_name in MODELS
    }
    _baseline_rows, baseline_by_model, baseline_meta = _load_baselines()
    paired = _bootstrap_comparisons(candidate_groups, baseline_by_model, resamples=bootstrap_resamples)
    subgroup = _subgroup_summary(all_seed_rows)
    failures = _failure_cases(all_seed_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    _write_csv(OUTPUT_DIR / "per_group_seed_metrics.csv", all_seed_rows)
    _write_csv(OUTPUT_DIR / "seed_summary.csv", seed_summary)
    _write_csv(OUTPUT_DIR / "across_seed_summary.csv", across_seed_summary)
    _write_csv(OUTPUT_DIR / "paired_group_bootstrap.csv", paired)
    _write_csv(OUTPUT_DIR / "subgroup_summary.csv", subgroup)
    _write_csv(OUTPUT_DIR / "failure_cases_l1_l4.csv", failures)
    figure = OUTPUT_DIR / "i5_cascade_screen_metrics.png"
    _plot(seed_summary, figure)
    output_files = (
        "per_group_seed_metrics.csv", "seed_summary.csv", "across_seed_summary.csv",
        "paired_group_bootstrap.csv", "subgroup_summary.csv", "failure_cases_l1_l4.csv", "i5_cascade_screen_metrics.png",
    )
    runtime_files = sorted(Path("experiments").glob("phase_i_structure_speckle_20261202_run*/runs/**/runtime.json"))
    training_seconds = 0.0
    for path in runtime_files:
        value = float(json.loads(path.read_text(encoding="utf-8")).get("elapsed_s", 0.0))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid training runtime: {path}")
        training_seconds += value
    evaluation_seconds = sum(evaluation_elapsed.values())
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "analysis_id": "i5_cascade_screen_analysis_v3",
        "status": "DESCRIPTIVE_SCREEN_COMPLETE_NOT_PROMOTED",
        "evaluation_protocol_sha256": protocol_hashes,
        "evaluation_manifest_sha256": evaluation_manifest_hashes,
        "evaluation_result_sha256": evaluation_result_hashes,
        "training_assets": training_assets,
        "baseline_source": baseline_meta,
        "source_sha256": sha256_file(Path(__file__)),
        "model_profile_by_seed": model_profiles,
        "runtime_budget": {
            "training_runtime_json_count": len(runtime_files),
            "phase_i_training_elapsed_s": training_seconds,
            "phase_i_training_elapsed_hours": training_seconds / 3600.0,
            "training_budget_reference_hours": 8.0,
            "over_reference_s": max(0.0, training_seconds - 8.0 * 3600.0),
            "cascade_screen_evaluation_elapsed_s": evaluation_seconds,
            "cascade_screen_evaluation_elapsed_hours": evaluation_seconds / 3600.0,
            "scope": "训练时间来自所有 Phase I runtime.json；评价单列为推理时间，不计入训练小时。",
        },
        "rows": {
            "per_group_seed_metrics": len(all_seed_rows),
            "across_seed_group_metrics": sum(len(values) for values in candidate_groups.values()),
            "paired_group_bootstrap": len(paired),
            "subgroup_summary": len(subgroup),
            "failure_cases_l1_l4": len(failures),
        },
        "statistics": {
            "noise_replicates_averaged_within_seed_group_look": 3,
            "training_seeds": list(SEEDS),
            "bootstrap_resamples": bootstrap_resamples,
            "bootstrap_scope": "paired Screen group resampling conditional on the three trained seeds",
            "seed_uncertainty": "between-seed sample SD is descriptive; no seed-level CI",
            "multiple_comparisons_adjustment": "none; exploratory consumed Screen only",
        },
        "claims_boundary": "此 Screen cohort 已用于 Phase I 模型选择；级联仅训练 5,000 updates。对照包括 40k EDSR、7k I4 消融、5k SwinIR 和传统方法；比较只能描述已消费 Screen，不是独立晋级或充分训练结论。SwinIR 同样是低预算对照，C3 使用 oracle look。Final 未访问。",
        "selection_or_model_choice": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "output_sha256": {name: sha256_file(OUTPUT_DIR / name) for name in output_files},
        "elapsed_analysis_s": (dt.datetime.now(dt.timezone.utc) - started).total_seconds(),
    }
    with (OUTPUT_DIR / "analysis_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    args = parser.parse_args()
    print(json.dumps(analyze(bootstrap_resamples=args.bootstrap_resamples), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
