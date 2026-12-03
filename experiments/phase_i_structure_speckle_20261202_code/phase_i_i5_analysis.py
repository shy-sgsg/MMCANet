"""汇总 I5 补充性强 EDSR Screen，并按基础场景组进行配对分析。"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i2_analysis import paired_group_bootstrap
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i4_analysis import aggregate_i4_replicates

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs"
OUTPUT_DIR = RUN_ROOT / "i5_screen_addendum_analysis_v4"
DISCLOSURE = REPO / "experiments/phase_i_structure_speckle_20261202_run02/phase_i_session_access_disclosure_20261203.json"
METRICS = (
    "psnr_db", "ssim", "rmse", "mae", "edge_correlation", "edge_amplitude_mae",
    "edge_position_error_px", "edge_width_abs_error_px", "edge_direction_alignment",
    "flat_region_mae", "flat_residual_noise_energy", "bright_point_signed_mean_bias",
    "bright_point_mean_absolute_error", "bright_point_pixel_mae", "bright_peak_abs_error",
    "false_bright_structure_rate", "residual_high_frequency_energy", "high_frequency_structure_correlation",
)
COMPARISONS = (
    ("C0", "capacity_baseline"), ("C1", "multiscale_screen"),
    ("C2", "dual_branch_screen"), ("C3", "oracle_condition_screen"),
    ("Bicubic_X2", "bicubic_reference"), ("Lee_Bicubic_X2", "lee_reference"),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("I5 metric contains a non-finite number")
    return result


def aggregate_d3_replicates(
    rows_by_replicate: Mapping[int, Iterable[Mapping[str, Any]]],
    *,
    metrics: tuple[str, ...] = METRICS,
) -> list[dict[str, Any]]:
    """先按基础场景和 look 平均三种噪声实现，不扩大独立样本数。"""
    expected = {1, 2, 3}
    if set(rows_by_replicate) != expected:
        raise ValueError("I5 Screen replicate coverage must be exactly 1..3")
    indexed: dict[int, dict[tuple[str, str, int, int], dict[str, Any]]] = {}
    for replicate, rows in rows_by_replicate.items():
        current: dict[tuple[str, str, int, int], dict[str, Any]] = {}
        for source in rows:
            if str(source.get("model_id")) != "D3_EDSR_40K":
                raise ValueError("I5 addendum inputs must contain only D3_EDSR_40K")
            key = (str(source["model_id"]), str(source["condition_mode"]), int(source["look"]), int(source["group_id"]))
            if key in current:
                raise ValueError(f"duplicate I5 row in replicate {replicate}: {key}")
            current[key] = dict(source)
        indexed[replicate] = current
    reference = set(indexed[1])
    if not reference or any(set(indexed[index]) != reference for index in (2, 3)):
        raise ValueError("I5 Screen replicate model/group/look coverage mismatch")
    output: list[dict[str, Any]] = []
    metadata = ("condition_mode", "condition_looks", "seed", "scene_type", "generator_mode")
    for key in sorted(reference):
        sources = [indexed[index][key] for index in (1, 2, 3)]
        record = {name: sources[0].get(name, "") for name in ("model_id", "condition_mode", "condition_looks", "look", "group_id", "seed", "scene_type", "generator_mode")}
        record["look"] = int(sources[0]["look"])
        record["group_id"] = int(sources[0]["group_id"])
        record["seed"] = int(sources[0]["seed"])
        for name in metadata:
            if any(source.get(name, "") != sources[0].get(name, "") for source in sources[1:]):
                raise ValueError(f"I5 metadata differs across noise replicates for {key}: {name}")
        for metric in metrics:
            values = [_number(source.get(metric)) for source in sources]
            if all(value is None for value in values):
                record[metric] = None
            elif any(value is None for value in values):
                raise ValueError(f"I5 metric applicability differs across noise replicates for {key}: {metric}")
            else:
                record[metric] = mean(value for value in values if value is not None)
        record["noise_replicates_averaged"] = 3
        record["selection_or_model_choice"] = True
        record["test_set_accessed"] = False
        record["test_set_used"] = False
        output.append(record)
    return output


def validate_noise_replicates(protocols: Iterable[Mapping[str, Any]]) -> list[int]:
    """确认三份协议使用相同场景、顺序完整且噪声 bank 互不相同。"""
    entries = list(protocols)
    if len(entries) != 3:
        raise ValueError("I5 Screen replicate coverage must be exactly 1..3")
    by_replicate: dict[int, Mapping[str, Any]] = {}
    for item in entries:
        replicate = item.get("screen_noise_replicate")
        if replicate is None:
            match = re.search(r"_rep(0[1-3])_", str(item.get("protocol_id", "")))
            if match is None:
                raise ValueError("I5 protocol must identify its fixed noise replicate")
            replicate = int(match.group(1))
        replicate = int(replicate)
        if replicate in by_replicate:
            raise ValueError("I5 Screen replicate coverage must be exactly 1..3")
        by_replicate[replicate] = item
    if set(by_replicate) != {1, 2, 3}:
        raise ValueError("I5 Screen replicate coverage must be exactly 1..3")
    datasets = [by_replicate[index].get("dataset", {}) for index in (1, 2, 3)]
    first = datasets[0]
    for dataset in datasets[1:]:
        if dataset.get("role") != first.get("role") or dataset.get("scene_bank_sha256") != first.get("scene_bank_sha256") or dataset.get("scene_manifest_sha256") != first.get("scene_manifest_sha256") or dataset.get("group_ids") != first.get("group_ids") or dataset.get("looks") != first.get("looks"):
            raise ValueError("I5 noise replicates must share identical scene bank and group order")
    if len({dataset.get("noise_bank_sha256") for dataset in datasets}) != 3:
        raise ValueError("I5 protocols must bind three distinct noise bank hashes")
    if len({dataset.get("noise_manifest_sha256") for dataset in datasets}) != 3:
        raise ValueError("I5 protocols must bind three distinct noise manifest hashes")
    return [1, 2, 3]


def validate_screen_protocol_alignment(protocol_sets: Mapping[str, Iterable[Mapping[str, Any]]]) -> None:
    """Fail closed if D3, classical, and I4 inputs do not bind the same Screen data."""
    if len(protocol_sets) < 2:
        raise ValueError("I5 alignment requires at least two method protocol sets")
    indexed: dict[str, dict[int, Mapping[str, Any]]] = {}
    reference_structure: tuple[Any, ...] | None = None
    for name, protocols in protocol_sets.items():
        entries = list(protocols)
        validate_noise_replicates(entries)
        current: dict[int, Mapping[str, Any]] = {}
        for item in entries:
            replicate = item.get("screen_noise_replicate")
            if replicate is None:
                match = re.search(r"_rep(0[1-3])_", str(item.get("protocol_id", "")))
                if match is None:
                    raise ValueError(f"{name} protocol must identify its fixed noise replicate")
                replicate = int(match.group(1))
            current[int(replicate)] = item
        for replicate, item in current.items():
            dataset = item.get("dataset", {})
            group_ids = tuple(int(value) for value in dataset.get("group_ids", []))
            looks = tuple(int(value) for value in dataset.get("looks", []))
            if dataset.get("role") != "i1_screen_v2" or len(group_ids) != 512 or len(set(group_ids)) != 512 or looks != (1, 2, 3, 4, 6, 8):
                raise ValueError(f"{name} protocol {replicate} is not the registered 512-group Screen matrix")
            structure = (dataset.get("role"), dataset.get("scene_bank_sha256"), dataset.get("scene_manifest_sha256"), group_ids, looks)
            if reference_structure is None:
                reference_structure = structure
            elif structure != reference_structure:
                raise ValueError("I5 method protocol sets do not share identical Screen scene inputs and group order")
        indexed[name] = current
    names = list(indexed)
    for replicate in (1, 2, 3):
        reference = indexed[names[0]][replicate]["dataset"]
        reference_noise = (reference.get("noise_bank_sha256"), reference.get("noise_manifest_sha256"))
        for name in names[1:]:
            dataset = indexed[name][replicate]["dataset"]
            if (dataset.get("noise_bank_sha256"), dataset.get("noise_manifest_sha256")) != reference_noise:
                raise ValueError("I5 method protocol sets do not share the same fixed noise bank per replicate")


def validate_group_matrix(
    rows: Iterable[Mapping[str, Any]],
    *,
    model_ids: Iterable[str],
    expected_groups: Iterable[int],
    looks: Iterable[int] = (1, 2, 3, 4, 6, 8),
) -> None:
    """Require each method/look to cover the full Screen group list exactly once."""
    model_set = set(model_ids)
    group_set = {int(value) for value in expected_groups}
    look_set = {int(value) for value in looks}
    expected = {(model, look, group) for model in model_set for look in look_set for group in group_set}
    observed: set[tuple[str, int, int]] = set()
    scene_metadata: dict[tuple[int, int], tuple[Any, Any]] = {}
    for row in rows:
        model = str(row.get("model_id", ""))
        look = int(row["look"])
        group = int(row["group_id"])
        key = (model, look, group)
        if key in observed:
            raise ValueError(f"I5 group matrix contains duplicate model/look/group row: {key}")
        observed.add(key)
        if key not in expected:
            raise ValueError(f"I5 group matrix contains unexpected model/look/group row: {key}")
        meta_key = (look, group)
        metadata = (row.get("generator_mode"), row.get("scene_type"))
        if meta_key in scene_metadata and scene_metadata[meta_key] != metadata:
            raise ValueError(f"I5 methods do not share scene metadata for look/group {meta_key}")
        scene_metadata[meta_key] = metadata
    if observed != expected:
        missing = len(expected - observed)
        extra = len(observed - expected)
        raise ValueError(f"I5 group matrix coverage mismatch: missing={missing}, extra={extra}")


def _paired_rows(
    group_rows: list[dict[str, Any]],
    *,
    seed: int,
    resamples: int,
    expected_groups: Iterable[int],
    metrics: tuple[str, ...] = METRICS,
    comparisons: tuple[tuple[str, str], ...] = COMPARISONS,
) -> list[dict[str, Any]]:
    output = []
    expected = {int(value) for value in expected_groups}
    for comparison_index, (candidate, mechanism) in enumerate(comparisons):
        for look in (1, 2, 3, 4, 6, 8):
            candidate_rows = {int(row["group_id"]): row for row in group_rows if row["model_id"] == candidate and int(row["look"]) == look}
            d3_rows = {int(row["group_id"]): row for row in group_rows if row["model_id"] == "D3_EDSR_40K" and int(row["look"]) == look}
            if set(candidate_rows) != expected or set(d3_rows) != expected:
                raise ValueError(f"I5 paired comparison group coverage mismatch for {candidate} at L={look}")
            for metric_index, metric in enumerate(metrics):
                candidate_values = {group: _number(row.get(metric)) for group, row in candidate_rows.items()}
                d3_values = {group: _number(row.get(metric)) for group, row in d3_rows.items()}
                candidate_applicable = {group for group, value in candidate_values.items() if value is not None}
                baseline_applicable = {group for group, value in d3_values.items() if value is not None}
                if candidate_applicable != baseline_applicable:
                    raise ValueError(f"I5 paired metric applicability mismatch for {candidate}, L={look}, metric={metric}")
                pairs = [(d3_values[group], candidate_values[group]) for group in sorted(candidate_applicable)]
                row = {"candidate_id": candidate, "baseline_id": "D3_EDSR_40K", "mechanism": mechanism, "look": look, "metric": metric, "delta_definition": "candidate_minus_baseline_D3"}
                if pairs:
                    metric_seed = seed + comparison_index * 10000 + look * 100 + metric_index
                    stats = paired_group_bootstrap([item[0] for item in pairs], [item[1] for item in pairs], seed=metric_seed, resamples=resamples)
                    row.update(stats)
                    row.update({"bootstrap_seed": metric_seed, "bootstrap_resamples": resamples})
                else:
                    row.update({"mean_delta": None, "ci95_low": None, "ci95_high": None, "n_groups": 0, "bootstrap_seed": None, "bootstrap_resamples": resamples})
                row.update({"resampling_unit": "paired_base_group_after_three_noise_replicates_averaged", "selection_or_model_choice": True, "one_training_seed_per_model": True})
                output.append(row)
    return output


def _subgroup_rows(group_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for model_id in sorted({str(row["model_id"]) for row in group_rows}):
        for look in (1, 2, 3, 4, 6, 8):
            rows_at_look = [row for row in group_rows if row["model_id"] == model_id and int(row["look"]) == look]
            for generator in sorted({str(row["generator_mode"]) for row in rows_at_look}):
                subset = [row for row in rows_at_look if str(row["generator_mode"]) == generator]
                result: dict[str, Any] = {"model_id": model_id, "look": look, "generator_mode": generator, "n_groups": len(subset)}
                for metric in METRICS:
                    values = [_number(row.get(metric)) for row in subset]
                    finite = [value for value in values if value is not None]
                    result[f"mean_{metric}"] = float(np.mean(finite)) if finite else None
                output.append(result)
    return output


def _plot(group_rows: list[dict[str, Any]], path: Path, *, seed: int, resamples: int) -> None:
    models = ("D3_EDSR_40K", "Bicubic_X2", "Lee_Bicubic_X2", "C0", "C1", "C2", "C3")
    colors = {"D3_EDSR_40K": "#222222", "Bicubic_X2": "#aaaaaa", "Lee_Bicubic_X2": "#d3a52c", "C0": "#3b5b92", "C1": "#e07a2d", "C2": "#3b8d6e", "C3": "#8f5da6"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for axis, metric, label in ((axes[0], "psnr_db", "PSNR (dB)"), (axes[1], "edge_amplitude_mae", "边缘强度 MAE")):
        for model_index, model_id in enumerate(models):
            means, lower, upper = [], [], []
            for look_index, look in enumerate((1, 2, 3, 4, 6, 8)):
                values = [_number(row.get(metric)) for row in group_rows if row["model_id"] == model_id and int(row["look"]) == look]
                values = [value for value in values if value is not None]
                rng = np.random.default_rng(seed + model_index * 10000 + look_index)
                samples = np.asarray(values, dtype=np.float64)
                resampled = samples[rng.integers(0, len(samples), size=(resamples, len(samples)))].mean(axis=1)
                means.append(float(samples.mean()))
                lower.append(float(np.quantile(resampled, 0.025)))
                upper.append(float(np.quantile(resampled, 0.975)))
            x = np.asarray((1, 2, 3, 4, 6, 8), dtype=np.float64)
            axis.plot(x, means, marker="o", label=model_id, color=colors[model_id])
            axis.fill_between(x, lower, upper, alpha=0.13, color=colors[model_id])
        axis.set_xlabel("looks L")
        axis.set_ylabel(label)
        axis.set_title(label)
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=2)
    fig.suptitle("I5 Screen 补充对照：组级均值与 95% bootstrap 区间（非独立验证）")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def analyze() -> dict[str, Any]:
    disclosure = json.loads(DISCLOSURE.read_text(encoding="utf-8"))
    if disclosure.get("historical_phase_g_or_h_evaluation_text_scanned") is not True or disclosure.get("phase_h_values_used_for_phase_i_model_selection_or_analysis") is not False:
        raise ValueError("session access disclosure must be explicit")
    protocol_paths = [REPO / f"protocols/mmcanet_phase_i/phase_i_i5_edsr40k_screen_addendum_rep{index:02d}_v2.json" for index in (1, 2, 3)]
    frozen_protocols = [verify_frozen_protocol(path) for path in protocol_paths]
    validate_noise_replicates(frozen_protocols)
    rows_by_replicate: dict[int, list[dict[str, str]]] = {}
    protocol_records = []
    expected_data_sha: dict[str, str] | None = None
    expected_groups: list[int] | None = None
    for replicate, (protocol_path, protocol) in enumerate(zip(protocol_paths, frozen_protocols), start=1):
        run_dir = RUN_ROOT / f"i5_edsr40k_screen_addendum_v2_rep{replicate:02d}"
        manifest_path = run_dir / "manifest.json"
        result_path = run_dir / "per_group_metrics.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if protocol.get("screen_noise_replicate") != replicate or protocol.get("dataset", {}).get("role") != "i1_screen_v2":
            raise ValueError(f"I5 replicate {replicate} protocol role mismatch")
        if protocol.get("selection_or_model_choice") is not True or manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError(f"I5 replicate {replicate} protocol/output mismatch")
        for record in (protocol, manifest):
            for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
                if record.get(flag) is not False:
                    raise ValueError(f"I5 replicate {replicate} must record {flag}=false")
        session = protocol.get("session_access_disclosure", {})
        if session.get("sha256") != sha256_file(DISCLOSURE) or session.get("historical_phase_g_or_h_evaluation_text_scanned") is not True:
            raise ValueError("I5 protocol session disclosure mismatch")
        if manifest.get("result_sha256", {}).get("per_group_metrics.csv") != sha256_file(result_path):
            raise ValueError(f"I5 replicate {replicate} result hash mismatch")
        data_sha = protocol["dataset"]
        exact_sha = {key: data_sha[key] for key in ("scene_bank_sha256", "scene_manifest_sha256", "noise_bank_sha256", "noise_manifest_sha256")}
        if expected_data_sha is None:
            expected_data_sha = {"scene_bank_sha256": exact_sha["scene_bank_sha256"], "scene_manifest_sha256": exact_sha["scene_manifest_sha256"]}
            expected_groups = [int(value) for value in data_sha["group_ids"]]
        elif exact_sha["scene_bank_sha256"] != expected_data_sha["scene_bank_sha256"] or exact_sha["scene_manifest_sha256"] != expected_data_sha["scene_manifest_sha256"]:
            raise ValueError("I5 noise replicates do not share identical scene inputs")
        if [int(value) for value in data_sha["group_ids"]] != expected_groups:
            raise ValueError("I5 noise replicate group order mismatch")
        rows_by_replicate[replicate] = _read_csv(result_path)
        protocol_records.append({"protocol_sha256": protocol["protocol_sha256"], "manifest_sha256": sha256_file(manifest_path), "result_sha256": sha256_file(result_path), "noise_manifest_sha256": exact_sha["noise_manifest_sha256"]})

    d3_rows = aggregate_d3_replicates(rows_by_replicate)
    classical_protocol_paths = [REPO / f"protocols/mmcanet_phase_i/phase_i_i5_classical_screen_addendum_rep{index:02d}_v2.json" for index in (1, 2, 3)]
    classical_protocols = [verify_frozen_protocol(path) for path in classical_protocol_paths]
    i4_protocol_paths = [REPO / f"protocols/mmcanet_phase_i/phase_i_i4_screen_evaluation_rep{index:02d}_v1.json" for index in (1, 2, 3)]
    i4_protocols = [verify_frozen_protocol(path) for path in i4_protocol_paths]
    validate_screen_protocol_alignment({"D3": frozen_protocols, "classical": classical_protocols, "I4": i4_protocols})
    i4_root = RUN_ROOT / "i4_screen_analysis_v1"
    i4_manifest = json.loads((i4_root / "analysis_manifest.json").read_text(encoding="utf-8"))
    i4_evaluation_refs = i4_manifest.get("evaluation_runs", [])
    if len(i4_evaluation_refs) != 3 or [item.get("protocol_sha256") for item in i4_evaluation_refs] != [item["protocol_sha256"] for item in i4_protocols]:
        raise ValueError("I4 evaluation analysis manifest does not bind the three verified Screen protocols")
    classical_rows_by_replicate: dict[int, list[dict[str, str]]] = {}
    classical_protocol_records = []
    classical_source_root = REPO / "experiments/phase_i_structure_speckle_20261202_code"
    current_classical_dependencies = {name: sha256_file(classical_source_root / name) for name in ("phase_i_data.py", "phase_i_evaluation.py", "phase_i_governance.py", "phase_i_metrics.py")}
    for replicate, (protocol_path, protocol) in enumerate(zip(classical_protocol_paths, classical_protocols), start=1):
        frozen_source_sha = protocol.get("source_sha256")
        run_dir = RUN_ROOT / f"i5_classical_screen_addendum_v2_rep{replicate:02d}"
        manifest_path = run_dir / "manifest.json"
        result_path = run_dir / "per_group_metrics.csv"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(frozen_source_sha, dict) or manifest.get("source_sha256") != frozen_source_sha:
            raise ValueError(f"classical protocol {replicate} source hash differs from its run manifest")
        if any(frozen_source_sha.get(name) != digest for name, digest in current_classical_dependencies.items()):
            raise ValueError(f"classical protocol {replicate} shared dependency source hash mismatch")
        if manifest.get("protocol_sha256") != protocol["protocol_sha256"] or manifest.get("result_sha256", {}).get("per_group_metrics.csv") != sha256_file(result_path):
            raise ValueError(f"classical baseline replicate {replicate} manifest/result mismatch")
        for record in (protocol, manifest):
            for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
                if record.get(flag) is not False:
                    raise ValueError(f"classical replicate {replicate} must record {flag}=false")
        classical_rows_by_replicate[replicate] = _read_csv(result_path)
        classical_protocol_records.append({"protocol_sha256": protocol["protocol_sha256"], "manifest_sha256": sha256_file(manifest_path), "result_sha256": sha256_file(result_path), "noise_manifest_sha256": protocol["dataset"]["noise_manifest_sha256"]})
    classical_group_rows = aggregate_i4_replicates(classical_rows_by_replicate, metrics=METRICS, expected_replicates=3)
    if len(classical_group_rows) != 512 * 6 * 2:
        raise ValueError("classical group metrics must cover two methods, 512 groups, and six looks")
    i4_group_path = i4_root / "i4_group_metrics_three_replicates.csv"
    if i4_manifest.get("outputs_sha256", {}).get(i4_group_path.name) != sha256_file(i4_group_path):
        raise ValueError("I4 comparison group metrics hash mismatch")
    i4_rows = _read_csv(i4_group_path)
    candidates = [row for row in i4_rows if row["model_id"] in {"C0", "C1", "C2", "C3"}]
    d3_ids = {int(row["group_id"]) for row in d3_rows}
    expected_group_set = set(expected_groups or [])
    if d3_ids != expected_group_set or len(d3_rows) != 512 * 6:
        raise ValueError("D3 group-level aggregation must cover 512 groups and six looks")
    group_rows = candidates + d3_rows + classical_group_rows
    expected_models = {"D3_EDSR_40K", "Bicubic_X2", "Lee_Bicubic_X2", "C0", "C1", "C2", "C3"}
    validate_group_matrix(group_rows, model_ids=expected_models, expected_groups=expected_group_set)
    paired_rows = _paired_rows(group_rows, seed=20261213, resamples=10_000, expected_groups=expected_group_set)
    subgroups = _subgroup_rows(group_rows)
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    _write_csv(OUTPUT_DIR / "i5_group_metrics_d3_i4_screen.csv", group_rows)
    _write_csv(OUTPUT_DIR / "i5_paired_group_bootstrap.csv", paired_rows)
    _write_csv(OUTPUT_DIR / "i5_generator_subgroup_summary.csv", subgroups)
    _plot(group_rows, OUTPUT_DIR / "i5_screen_psnr_edge.png", seed=20261213, resamples=10_000)
    source_path = Path(__file__)
    manifest = {
        "role": "posthoc_consumed_screen_descriptive_addendum", "screen_group_count": len(d3_ids),
        "group_metric_rows": len(group_rows), "d3_group_metric_rows": len(d3_rows), "classical_group_metric_rows": len(classical_group_rows),
        "paired_comparison_rows": len(paired_rows), "noise_replicates_averaged_within_group": 3,
        "group_coverage": {"groups_per_method_look": 512, "looks": [1, 2, 3, 4, 6, 8], "models": sorted(expected_models), "cross_method_scene_metadata_equal": True},
        "multiple_comparisons_adjustment": "none; all paired bootstrap intervals are exploratory/descriptive, unadjusted, and cannot adjudicate promotion",
        "bootstrap_seed": 20261213, "bootstrap_resamples": 10_000,
        "evaluation_protocols": protocol_records,
        "classical_evaluation_protocols": classical_protocol_records,
        "classical_source_provenance": {"frozen_protocol_matches_run_manifest": True, "shared_dependencies_match_current_sources": True, "original_classical_evaluator_source_bytes_preserved": False, "original_evaluator_sha256": classical_protocols[0]["source_sha256"].get("phase_i_i5_classical.py")},
        "i4_group_metrics_sha256": sha256_file(i4_group_path),
        "analysis_code_sha256": sha256_file(source_path),
        "session_access_disclosure": {"path": DISCLOSURE.relative_to(REPO).as_posix(), "sha256": sha256_file(DISCLOSURE), "historical_phase_g_or_h_evaluation_text_scanned": True, "phase_h_values_used_for_phase_i_model_selection_or_analysis": False},
        "selection_or_model_choice": True, "independent_validation": False, "one_training_seed_per_model": True,
        "test_set_accessed": False, "test_set_used": False,
        "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
        "outputs_sha256": {name: sha256_file(OUTPUT_DIR / name) for name in ("i5_group_metrics_d3_i4_screen.csv", "i5_paired_group_bootstrap.csv", "i5_generator_subgroup_summary.csv", "i5_screen_psnr_edge.png")},
    }
    (OUTPUT_DIR / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(analyze(), ensure_ascii=False, sort_keys=True))
