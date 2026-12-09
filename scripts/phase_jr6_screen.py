"""六个 JR6 checkpoint 完成后的冻结 Screen 评价。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from scipy.stats import wilcoxon

from experiments.phase_i_structure_speckle_20261202_code.phase_i_evaluation import evaluate_fixed_noise
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model
ROOT = Path(__file__).resolve().parents[1]
SCREEN_PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr6_screen_evaluation_v1_20261204.json"
SCREEN_AMENDMENT_PATH = ROOT / "protocols/mmcanet_phase_j/jr6_screen_evaluation_v1r1_20261204.json"
TRAIN_ENTRY_PATH = ROOT / "scripts/phase_jr6_te1.py"
if "phase_jr6_te1_for_screen" not in sys.modules:
    spec = importlib.util.spec_from_file_location("phase_jr6_te1_for_screen", TRAIN_ENTRY_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"JR6 training entry is unavailable: {TRAIN_ENTRY_PATH}")
    training_entry = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training_entry
    spec.loader.exec_module(training_entry)
else:
    training_entry = sys.modules["phase_jr6_te1_for_screen"]
DEFAULT_OUTPUT_ROOT = training_entry.DEFAULT_OUTPUT_ROOT
TRAIN_PROTOCOL_PATH = training_entry.PROTOCOL_PATH
_sha256_file = training_entry._sha256_file
group_ids_for_role = training_entry.group_ids_for_role
load_jr6_protocol = training_entry.load_jr6_protocol
require_complete_training_matrix = training_entry.require_complete_training_matrix
verify_data_manifest = training_entry.verify_data_manifest

PRIMARY_METRIC = "edge_amplitude_mae"
PSNR_METRIC = "psnr_db"
GUARDRAILS = (
    "bright_point_pixel_mae",
    "bright_peak_abs_error",
    "bright_local_integral_absolute_relative_error",
    "flat_residual_noise_energy",
    "residual_high_frequency_energy",
    "false_bright_structure_rate",
)
SECONDARY_METRICS = (
    "ssim",
    "edge_position_error_px",
    "edge_width_abs_error_px",
    *GUARDRAILS,
)
METRIC_DIRECTIONS = {
    "edge_amplitude_mae": "lower",
    "psnr_db": "higher",
    "ssim": "higher",
    "edge_position_error_px": "lower",
    "edge_width_abs_error_px": "lower",
    "bright_point_pixel_mae": "lower",
    "bright_peak_abs_error": "lower",
    "bright_local_integral_absolute_relative_error": "lower",
    "flat_residual_noise_energy": "lower",
    "residual_high_frequency_energy": "lower",
    "false_bright_structure_rate": "lower",
}
PHASE_I_SOURCE_FILES = (
    "phase_i_data.py",
    "phase_i_evaluation.py",
    "phase_i_metrics.py",
    "phase_i_models.py",
    "phase_i_training.py",
)


def _load_screen_protocol() -> tuple[dict[str, Any], dict[str, Any]]:
    protocol = json.loads(SCREEN_PROTOCOL_PATH.read_text(encoding="utf-8"))
    amendment = json.loads(SCREEN_AMENDMENT_PATH.read_text(encoding="utf-8"))
    if amendment.get("parent_protocol", {}).get("sha256") != _sha256_file(SCREEN_PROTOCOL_PATH):
        raise ValueError("JR6 screen evaluation amendment does not match its parent protocol")
    training_parent = protocol.get("parent_training_protocol", {})
    if (
        training_parent.get("protocol_id") != "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1R2"
        or training_parent.get("sha256") != _sha256_file(TRAIN_PROTOCOL_PATH)
    ):
        raise ValueError("JR6 screen evaluation protocol does not match the frozen training protocol")
    return protocol, amendment


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Return Holm-adjusted p-values in their input order."""
    values = [float(value) for value in p_values]
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("p 值必须是 [0,1] 内的有限数")
    order = sorted(range(len(values)), key=lambda index: values[index])
    adjusted = [0.0] * len(values)
    running_max = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running_max = max(running_max, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running_max
    return adjusted


def _row_metric_value(row: Mapping[str, Any], metric_name: str) -> float | None:
    _validate_metric_applicability(row, metric_name)
    if metric_name == "bright_local_integral_absolute_relative_error":
        value = row.get("bright_local_integral_signed_relative_error")
        if value in (None, ""):
            return None
        value = abs(float(value))
    else:
        raw = row.get(metric_name)
        if raw in (None, ""):
            return None
        value = float(raw)
    if value is None:
        raise ValueError(f"指标 {metric_name} must be finite for every applicable group")
    if not math.isfinite(value):
        raise ValueError(f"指标 {metric_name} 出现 NaN/Inf")
    return value


BRIGHT_REGION_METRICS = {
    "bright_peak_abs_error",
    "bright_local_integral_absolute_relative_error",
}


def _validate_metric_applicability(row: Mapping[str, Any], metric_name: str) -> None:
    raw = row.get(
        "bright_local_integral_signed_relative_error"
        if metric_name == "bright_local_integral_absolute_relative_error"
        else metric_name
    )
    missing = raw in (None, "")
    if metric_name not in BRIGHT_REGION_METRICS:
        if missing:
            raise ValueError(f"指标 {metric_name} must be finite for every group")
        return
    try:
        numeric_count = float(row["bright_region_count"])
        if not math.isfinite(numeric_count) or numeric_count != math.floor(numeric_count):
            raise ValueError("bright_region_count must be a finite integer")
        count = int(numeric_count)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("亮点区域指标缺少冻结的 bright_region_count 元数据") from error
    if count < 0:
        raise ValueError("bright_region_count 不可为负")
    if count == 0 and not missing:
        raise ValueError("empty bright regions require bright metrics to be absent")
    if count > 0 and missing:
        raise ValueError("bright metrics must be finite when bright regions are present")


def paired_metric_summary(
    records: Sequence[Mapping[str, Any]],
    *,
    metric_name: str,
    lower_is_better: bool,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20_261_204,
) -> dict[str, Any]:
    """按 scene group 配对 M0/M1，并对完整 group cluster 做 percentile bootstrap。"""
    if not records:
        raise ValueError("配对评价记录不可为空")
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap 至少需要 100 次重采样")
    paired: dict[tuple[str, int, int, str, int], dict[str, float | None]] = {}
    clusters: set[tuple[str, int]] = set()
    for row in records:
        try:
            role = str(row["screen_role"])
            group_id = int(row["group_id"])
            seed = int(row["seed"])
            noise_condition = str(row["noise_condition"])
            look = int(row["look"])
            variant = str(row["model_id"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("配对记录缺少 screen role/group/seed/noise/look/model 字段") from error
        if variant not in {"M0", "M1"}:
            raise ValueError(f"未知 JR6 model variant：{variant}")
        cluster = (role, group_id)
        clusters.add(cluster)
        pair_key = (role, group_id, seed, noise_condition, look)
        variants = paired.setdefault(pair_key, {})
        if variant in variants:
            raise ValueError("配对评价记录包含重复的 group/seed/noise/look/model")
        variants[variant] = _row_metric_value(row, metric_name)

    pair_values: list[tuple[tuple[str, int], int, float, float]] = []
    inapplicable_clusters: set[tuple[str, int]] = set()
    for pair_key, variants in paired.items():
        if set(variants) != {"M0", "M1"}:
            raise ValueError("每个 group/seed/noise/look 必须同时有 M0 与 M1")
        value_m0, value_m1 = variants["M0"], variants["M1"]
        if (value_m0 is None) != (value_m1 is None):
            raise ValueError("方法间指标适用性不一致")
        cluster = (pair_key[0], pair_key[1])
        if value_m0 is None:
            inapplicable_clusters.add(cluster)
            continue
        pair_values.append((cluster, pair_key[2], float(value_m0), float(value_m1)))

    if not pair_values:
        raise ValueError(f"指标 {metric_name} 在全部 group 上均不适用")
    applicable_clusters = {item[0] for item in pair_values}
    partial = inapplicable_clusters & applicable_clusters
    if partial:
        raise ValueError("同一 scene group 的指标适用性在不同 seed/noise/look 间不一致")

    group_values: dict[tuple[str, int], list[tuple[float, float]]] = defaultdict(list)
    seed_values: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for cluster, seed, value_m0, value_m1 in pair_values:
        group_values[cluster].append((value_m0, value_m1))
        seed_values[seed].append((value_m0, value_m1))
    ordered_groups = sorted(group_values)
    group_m0 = np.asarray([np.mean([x[0] for x in group_values[key]]) for key in ordered_groups], dtype=np.float64)
    group_m1 = np.asarray([np.mean([x[1] for x in group_values[key]]) for key in ordered_groups], dtype=np.float64)
    group_delta = group_m1 - group_m0
    mean_m0 = float(np.mean(group_m0, dtype=np.float64))
    mean_m1 = float(np.mean(group_m1, dtype=np.float64))
    mean_delta = float(np.mean(group_delta, dtype=np.float64))

    rng = np.random.default_rng(int(bootstrap_seed))
    role_positions: dict[str, list[int]] = defaultdict(list)
    for index, key in enumerate(ordered_groups):
        role_positions[key[0]].append(index)
    bootstrap_m0 = np.zeros(bootstrap_replicates, dtype=np.float64)
    bootstrap_m1 = np.zeros(bootstrap_replicates, dtype=np.float64)
    for positions in role_positions.values():
        sampled = rng.integers(0, len(positions), size=(bootstrap_replicates, len(positions)), dtype=np.int32)
        role_indices = np.asarray(positions, dtype=np.int32)[sampled]
        role_weight = len(positions) / len(ordered_groups)
        bootstrap_m0 += group_m0[role_indices].mean(axis=1, dtype=np.float64) * role_weight
        bootstrap_m1 += group_m1[role_indices].mean(axis=1, dtype=np.float64) * role_weight
    bootstrap_delta = bootstrap_m1 - bootstrap_m0
    delta_interval = np.quantile(bootstrap_delta, [0.025, 0.975]).astype(float).tolist()
    relative_interval: list[float] | None = None
    relative_improvement: float | None = None
    if lower_is_better and abs(mean_m0) > 1e-12 and np.all(np.abs(bootstrap_m0) > 1e-12):
        relative_improvement = float(100.0 * (mean_m0 - mean_m1) / abs(mean_m0))
        bootstrap_relative = 100.0 * (bootstrap_m0 - bootstrap_m1) / np.abs(bootstrap_m0)
        relative_interval = np.quantile(bootstrap_relative, [0.025, 0.975]).astype(float).tolist()

    seed_delta: dict[str, float] = {}
    seed_relative: dict[str, float | None] = {}
    for seed, values in sorted(seed_values.items()):
        seed_m0 = float(np.mean([value[0] for value in values], dtype=np.float64))
        seed_m1 = float(np.mean([value[1] for value in values], dtype=np.float64))
        seed_delta[str(seed)] = seed_m1 - seed_m0
        seed_relative[str(seed)] = (
            float(100.0 * (seed_m0 - seed_m1) / abs(seed_m0))
            if lower_is_better and abs(seed_m0) > 1e-12
            else None
        )

    if len(group_delta) < 2 or np.all(np.isclose(group_delta, 0.0)):
        p_value = 1.0 if np.all(np.isclose(group_delta, 0.0)) else None
    else:
        alternative = "less" if lower_is_better else "greater"
        p_value = max(1e-4, float(wilcoxon(group_delta, alternative=alternative).pvalue))
    return {
        "metric": metric_name,
        "direction": "lower" if lower_is_better else "higher",
        "n_groups": len(clusters),
        "n_applicable_groups": len(applicable_clusters),
        "n_inapplicable_groups": len(clusters) - len(applicable_clusters),
        "n_paired_group_seed_conditions": len(pair_values),
        "bootstrap_strata": {role: len(positions) for role, positions in sorted(role_positions.items())},
        "mean_m0": mean_m0,
        "mean_m1": mean_m1,
        "mean_delta_m1_minus_m0": mean_delta,
        "relative_improvement_percent": relative_improvement,
        "bootstrap_95_ci_delta_m1_minus_m0": delta_interval,
        "bootstrap_95_ci_relative_improvement_percent": relative_interval,
        "seed_mean_delta_m1_minus_m0": seed_delta,
        "seed_relative_improvement_percent": seed_relative,
        "one_sided_wilcoxon_p_value": p_value,
    }


def _metric_rows(rows: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    all_metrics = (PRIMARY_METRIC, PSNR_METRIC, *protocol["metrics"]["secondary_holm_metrics"])
    metric_rows: list[dict[str, Any]] = []
    bootstrap = protocol["statistics"]["bootstrap"]
    roles = protocol["data_access"]["screen_roles"]
    conditions = [("independent", look) for look in protocol["data_access"]["standard_noise"]["looks"]]
    conditions.append(("spatial_correlated", protocol["data_access"]["spatial_correlated_stress"]["looks"]))
    strata = [(role, condition, look) for role in roles for condition, look in conditions]
    for stratum_index, (role, condition, look) in enumerate(strata):
        selected = [row for row in rows if row["screen_role"] == role and row["noise_condition"] == condition and int(row["look"]) == int(look)]
        p_indices: list[int] = []
        for metric_index, metric in enumerate(dict.fromkeys(all_metrics)):
            summary = paired_metric_summary(
                selected,
                metric_name=metric,
                lower_is_better=METRIC_DIRECTIONS[metric] == "lower",
                bootstrap_replicates=int(bootstrap["replicates"]),
                bootstrap_seed=int(bootstrap["seed"]) + stratum_index * 100 + metric_index,
            )
            record = {
                "scope": "stratum",
                "screen_role": role,
                "noise_condition": condition,
                "look": int(look),
                **summary,
            }
            metric_rows.append(record)
            if metric in protocol["metrics"]["secondary_holm_metrics"] and summary["one_sided_wilcoxon_p_value"] is not None:
                p_indices.append(len(metric_rows) - 1)
        adjusted = holm_bonferroni([metric_rows[index]["one_sided_wilcoxon_p_value"] for index in p_indices])
        for index, value in zip(p_indices, adjusted):
            metric_rows[index]["holm_adjusted_p_value"] = value

    return metric_rows


def summarize_screen_decision(records: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """按冻结主终点、PSNR 非劣界与误差护栏重算决策摘要。"""
    standard_rows = [row for row in records if row["noise_condition"] == "independent"]
    bootstrap = protocol["statistics"]["bootstrap"]
    aggregate_summaries = {
        metric: paired_metric_summary(
            standard_rows,
            metric_name=metric,
            lower_is_better=METRIC_DIRECTIONS[metric] == "lower",
            bootstrap_replicates=int(bootstrap["replicates"]),
            bootstrap_seed=int(bootstrap["seed"]) + 10_000 + index,
        )
        for index, metric in enumerate((PRIMARY_METRIC, PSNR_METRIC, *GUARDRAILS))
    }
    primary = aggregate_summaries[PRIMARY_METRIC]
    psnr = aggregate_summaries[PSNR_METRIC]
    target_improvement = float(protocol["metrics"]["primary"]["target_relative_improvement_percent"])
    primary_pass = (
        primary["relative_improvement_percent"] is not None
        and primary["relative_improvement_percent"] >= target_improvement
        and all(value is not None and value > 0.0 for value in primary["seed_relative_improvement_percent"].values())
    )
    psnr_min = float(protocol["metrics"]["psnr_noninferiority"]["lower_95_ci_bound_min_db"])
    psnr_pass = psnr["bootstrap_95_ci_delta_m1_minus_m0"][0] >= psnr_min
    guardrail_checks = {
        metric: summary["bootstrap_95_ci_delta_m1_minus_m0"][1] <= 0.0
        for metric, summary in aggregate_summaries.items()
        if metric in GUARDRAILS
    }
    return {
        "status": "PASS" if primary_pass and psnr_pass and all(guardrail_checks.values()) else "FAIL",
        "primary_metric_pass": primary_pass,
        "psnr_noninferiority_pass": psnr_pass,
        "guardrails_pass": all(guardrail_checks.values()),
        "guardrail_checks": guardrail_checks,
        "aggregate_standard_independent_gamma": aggregate_summaries,
        "row_count": len(records),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }


def _write_csv_exclusive(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"CSV 不可为空：{path}")
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows({
            key: json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
            if isinstance(value, (list, dict)) else value
            for key, value in row.items()
        } for row in rows)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    data = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    with temporary.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _load_checkpoint(model: torch.nn.Module, checkpoint_path: Path, *, seed: int, variant: str, device: torch.device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError(f"checkpoint 结构不匹配：{checkpoint_path}")
    config = checkpoint.get("config") or {}
    if config.get("seed") != seed or config.get("loss_name") != ("pixel" if variant == "M0" else "pixel_edge"):
        raise ValueError(f"checkpoint seed/loss 与冻结协议不匹配：{checkpoint_path}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()


def evaluate_screen(
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    device: str = "cuda",
    batch_size: int | None = None,
) -> dict[str, Any]:
    protocol, amendment = _load_screen_protocol()
    expected_batch = int(amendment["amendment"]["evaluation_batch_size"])
    batch_size = expected_batch if batch_size is None else int(batch_size)
    if batch_size != expected_batch:
        raise ValueError(f"评价 batch 必须等于冻结值 {expected_batch}")
    output_root = Path(output_root).resolve()
    if not output_root.is_relative_to(ROOT.resolve()):
        raise ValueError("JR6 screen 产物必须保存在 JDSR 仓库目录内")
    screen_dir = output_root / Path(protocol["outputs"]["directory"]).name
    if screen_dir.exists():
        raise FileExistsError(screen_dir)
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    training_protocol = load_jr6_protocol()
    checkpoint_matrix = require_complete_training_matrix(output_root, training_protocol)
    if len(checkpoint_matrix) != 6:
        raise RuntimeError("Screen 开启前必须完成六个训练 seed/loss checkpoint")

    screen_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = screen_dir / "jr6_screen_manifest.json"
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    initial_manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "IN_PROGRESS",
        "screen_protocol_id": protocol["protocol_id"],
        "screen_protocol_sha256": _sha256_file(SCREEN_PROTOCOL_PATH),
        "screen_amendment_protocol_id": amendment["protocol_id"],
        "screen_amendment_sha256": _sha256_file(SCREEN_AMENDMENT_PATH),
        "training_protocol_id": training_protocol["protocol_id"],
        "training_protocol_sha256": _sha256_file(TRAIN_PROTOCOL_PATH),
        "started_at_utc": started_utc,
        "device": str(device_obj),
        "evaluation_batch_size": batch_size,
        "screen_results_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "checkpoints": [
            {"variant": variant, "seed": seed, "path": str(path.relative_to(ROOT)), "sha256": _sha256_file(path)}
            for (variant, seed), path in sorted(checkpoint_matrix.items())
        ],
        "screen_input_manifest_sha256": None,
        "source_sha256": {},
    }
    source_paths = [
        Path(__file__), SCREEN_PROTOCOL_PATH, SCREEN_AMENDMENT_PATH, TRAIN_PROTOCOL_PATH,
        ROOT / "scripts/phase_jr6_te1.py",
        *(ROOT / "experiments/phase_i_structure_speckle_20261202_code" / name for name in PHASE_I_SOURCE_FILES),
    ]
    initial_manifest["source_sha256"] = {str(path.relative_to(ROOT)): _sha256_file(path) for path in source_paths}
    _atomic_json(manifest_path, initial_manifest)

    started = time.perf_counter()
    disk_free_before = shutil.disk_usage(ROOT).free
    try:
        # Mark payload/hash access before reading any screen bytes, including SHA-256 verification.
        initial_manifest["screen_results_accessed"] = True
        _atomic_json(manifest_path, initial_manifest)
        screen_roles = set(protocol["data_access"]["screen_roles"])
        data_manifest = verify_data_manifest(output_root, payload_roles=screen_roles)
        initial_manifest["screen_input_manifest_sha256"] = _sha256_file(output_root / "data_manifest.json")
        initial_manifest["screen_payload_sha256_verified"] = True
        _atomic_json(manifest_path, initial_manifest)

        training = training_protocol["training"]
        records: list[dict[str, Any]] = []
        if device_obj.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device_obj)
        data_root = output_root / "data"
        for role in protocol["data_access"]["screen_roles"]:
            cohort = data_manifest["cohorts"][role]
            group_ids = group_ids_for_role(cohort["group_role"])
            scene_bank = np.load(data_root / cohort["scene_bank"], mmap_mode="r", allow_pickle=False)
            if scene_bank.shape != (len(group_ids), 1, 128, 128) or not np.isfinite(scene_bank).all():
                raise ValueError(f"Screen scene bank shape/value mismatch: {role}")
            scene_manifest = json.loads((data_root / cohort["scene_manifest"]).read_text(encoding="utf-8"))
            scene_records = scene_manifest["records"]
            if [int(row["group_id"]) for row in scene_records] != group_ids:
                raise ValueError(f"Screen scene order mismatch: {role}")
            metadata_by_group = {
                int(row["group_id"]): {
                    "scene_type": row["scene_type"],
                    "generator_mode": row["generator_mode"],
                    "bright_regions": row.get("bright_regions", []),
                }
                for row in scene_records
            }
            noise_bank = np.load(data_root / cohort["fixed_noise_bank"], mmap_mode="r", allow_pickle=False)
            if noise_bank.shape != (len(group_ids), 4, 1, 64, 64) or not np.isfinite(noise_bank).all():
                raise ValueError(f"Screen fixed noise bank shape/value mismatch: {role}")
            noise_manifest = json.loads((data_root / cohort["fixed_noise_manifest"]).read_text(encoding="utf-8"))
            if noise_manifest.get("group_ids") != group_ids:
                raise ValueError(f"Screen fixed noise order mismatch: {role}")
            standard_noise = {int(look): noise_bank[:, index] for index, look in enumerate(training_protocol["data_contract"]["looks"])}
            spatial_record = data_manifest["spatial_correlated_noise"][role]
            spatial_noise = np.load(data_root / Path(spatial_record["path"]).name, mmap_mode="r", allow_pickle=False)
            if spatial_noise.shape != (len(group_ids), 64, 64) or not np.isfinite(spatial_noise).all():
                raise ValueError(f"Screen spatial correlated noise shape/value mismatch: {role}")

            for variant in training["losses"]:
                for seed in training["seeds"]:
                    checkpoint_path = checkpoint_matrix[(variant, int(seed))]
                    model = make_model(
                        training["model"],
                        conditioned=bool(training["conditioned"]),
                        channels=int(training["channels"]),
                        blocks=int(training["blocks"]),
                        multiscale=bool(training["multiscale"]),
                        dual_branch=bool(training["dual_branch"]),
                        embed_dim=int(training["embed_dim"]),
                    )
                    _load_checkpoint(model, checkpoint_path, seed=int(seed), variant=variant, device=device_obj)
                    standard_rows = evaluate_fixed_noise(
                        model,
                        scene_bank,
                        standard_noise,
                        group_ids,
                        model_id=variant,
                        seed=int(seed),
                        metadata_by_group=metadata_by_group,
                        device=device_obj,
                        batch_size=batch_size,
                    )
                    for row in standard_rows:
                        row["screen_role"] = role
                        row["noise_condition"] = "independent"
                        row["bright_local_integral_absolute_relative_error"] = (
                            None if row.get("bright_local_integral_signed_relative_error") is None
                            else abs(float(row["bright_local_integral_signed_relative_error"]))
                        )
                    records.extend(standard_rows)

                    correlated_rows = evaluate_fixed_noise(
                        model,
                        scene_bank,
                        {4: spatial_noise[:, None, :, :]},
                        group_ids,
                        model_id=variant,
                        seed=int(seed),
                        metadata_by_group=metadata_by_group,
                        device=device_obj,
                        batch_size=batch_size,
                    )
                    for row in correlated_rows:
                        row["screen_role"] = role
                        row["noise_condition"] = "spatial_correlated"
                        row["bright_local_integral_absolute_relative_error"] = (
                            None if row.get("bright_local_integral_signed_relative_error") is None
                            else abs(float(row["bright_local_integral_signed_relative_error"]))
                        )
                    records.extend(correlated_rows)
                    del model
                    if device_obj.type == "cuda":
                        torch.cuda.empty_cache()

        expected_standard_rows = 2 * len(training["seeds"]) * 512 * 4 * len(training["losses"])
        expected_correlated_rows = 2 * len(training["seeds"]) * 512 * len(training["losses"])
        if len(records) != expected_standard_rows + expected_correlated_rows:
            raise ValueError(f"Screen 评价行数不完整：{len(records)}")
        row_keys = {
            (row["screen_role"], row["noise_condition"], int(row["look"]), int(row["group_id"]), int(row["seed"]), row["model_id"])
            for row in records
        }
        if len(row_keys) != len(records):
            raise ValueError("Screen 评价存在重复 group/seed/noise/look/model 记录")
        summary_rows = _metric_rows(records, protocol)
        decision = summarize_screen_decision(records, protocol)
        decision["schema_version"] = "1.0"
        decision["stratified_metrics"] = summary_rows
        decision["expected_row_count"] = expected_standard_rows + expected_correlated_rows

        per_group_path = screen_dir / "jr6_screen_per_group_metrics.csv"
        paired_path = screen_dir / "jr6_screen_paired_summary.csv"
        decision_path = screen_dir / "jr6_screen_decision.json"
        _write_csv_exclusive(per_group_path, records)
        _write_csv_exclusive(paired_path, summary_rows)
        _atomic_json(decision_path, decision)
        outputs = [per_group_path, paired_path, decision_path]
        runtime = {
            "elapsed_seconds": time.perf_counter() - started,
            "disk_free_before_bytes": disk_free_before,
            "disk_free_after_bytes": shutil.disk_usage(ROOT).free,
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device_obj)) if device_obj.type == "cuda" else None,
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device_obj)) if device_obj.type == "cuda" else None,
        }
        initial_manifest.update({
            "status": "COMPLETE",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "screen_results_accessed": True,
            "screen_input_manifest_sha256": _sha256_file(output_root / "data_manifest.json"),
            "screen_payload_sha256_verified": True,
            "screen_cohort_counts": {role: len(group_ids_for_role(load_jr6_protocol()["data_contract"]["cohorts"][role]["group_role"])) for role in protocol["data_access"]["screen_roles"]},
            "row_count": len(records),
            "runtime": runtime,
            "outputs": {
                path.name: {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
                for path in outputs
            },
        })
        _atomic_json(manifest_path, initial_manifest)
        return decision
    except Exception as error:
        initial_manifest.update({
            "status": "FAILED",
            "failed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "screen_results_accessed": bool(initial_manifest["screen_results_accessed"]),
            "error_type": type(error).__name__,
            "error": str(error),
        })
        _atomic_json(manifest_path, initial_manifest)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评价 JR6 M0/M1 结构保真 Screen。")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args(argv)
    try:
        result = evaluate_screen(output_root=args.output_root, device=args.device, batch_size=args.batch_size)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"JR6 Screen 评价失败：{error}", file=sys.stderr)
        return 2
    print(json.dumps({"JR6 Screen 状态": result["status"], "row_count": result["row_count"]}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
