"""Phase JR1 的 M0/M1/M2/M4 预算预检和核心统计验证。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_j_q_analysis
import phase_j_simulation
import phase_j_statistics


PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr1_core_m0_m1_m2_m4_v2_20261204.json"
PREVIOUS_PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr1_core_m0_m1_m2_m4_v1_20261204.json"
PARENT_PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/j0_metric_validation_v2_20261203.json"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2"
STRESS_CASES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("step10", {"change_form": "step", "change_percent": 10}),
    ("step50", {"change_form": "step", "change_percent": 50}),
    ("linear20", {"change_form": "linear", "change_percent": 20}),
    ("periodic20", {"change_form": "periodic", "change_percent": 20}),
    ("spatial_sigma_0_5", {"spatial_sigma": 0.5}),
    ("spatial_sigma_1", {"spatial_sigma": 1.0}),
    ("spatial_sigma_2", {"spatial_sigma": 2.0}),
    ("temporal_rho_0_3", {"temporal_power_correlation": 0.3}),
    ("temporal_rho_0_6", {"temporal_power_correlation": 0.6}),
    ("spatial_temporal_rho_0_3", {"spatial_sigma": 1.0, "temporal_power_correlation": 0.3}),
    ("heterogeneous_null", {"scene_kind": "heterogeneous"}),
    ("low_intensity_null", {"scene_kind": "low_intensity"}),
    ("registration_0_25", {"scene_kind": "heterogeneous", "registration_drift_pixels": 0.25}),
    ("registration_0_5", {"scene_kind": "heterogeneous", "registration_drift_pixels": 0.5}),
    ("registration_1", {"scene_kind": "heterogeneous", "registration_drift_pixels": 1.0}),
)
SOURCE_FILES = (
    "scripts/phase_jr1_core.py",
    "scripts/phase_j_simulation.py",
    "scripts/phase_j_statistics.py",
    "scripts/phase_j_q_analysis.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: str | Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    if protocol.get("protocol_id") in {
        "PHASE-JR1-CORE-M0-M1-M2-M4-V1",
        "PHASE-JR1-CORE-M0-M1-M2-M4-V2",
    }:
        if protocol.get("parent_protocol_sha256") != _sha256(PARENT_PROTOCOL_PATH):
            raise ValueError("父 J0 V2 协议哈希已变化")
        if protocol["methods"]["M3"]["role"] != "cost diagnostic only; excluded from this protocol's thresholds, comparisons, and decisions":
            raise ValueError("JR1 核心协议不得将 M3 纳入决策")
        if protocol["sampling"]["performance_preflight"]["n_independent_scenarios"] != 10:
            raise ValueError("JR1 预检必须冻结为 10 个独立场景")
        if protocol["protocol_id"].endswith("V2"):
            if protocol.get("previous_protocol_sha256") != _sha256(PREVIOUS_PROTOCOL_PATH):
                raise ValueError("JR1 V1 父协议哈希已变化")
            if protocol["methods"]["M4"]["candidate_roi_size_pixels"] != 32:
                raise ValueError("JR1 V2 M4 必须严格使用 Q 流程的 32x32 ROI")
            if protocol["statistics"]["calibration_alpha_per_method"] != 0.01:
                raise ValueError("JR1 V2 M1/M2 校准 alpha 必须按冻结值 0.01")
    return protocol


def _parent_seed_roles(parent: dict[str, Any]) -> dict[str, set[int]]:
    sampling = parent["sampling"]
    looks_values = parent["data_contract"]["looks"]
    calibration: set[int] = set()
    null_holdout: set[int] = set()
    step20_holdout: set[int] = set()
    stress: set[int] = set()
    for looks in looks_values:
        calibration.update(sampling["calibration_seed_base"] + looks * 1_000_000 + i for i in range(sampling["primary_null_n_calibration"]))
        null_holdout.update(sampling["holdout_seed_base"] + looks * 1_000_000 + i for i in range(sampling["primary_null_n_holdout_per_look"]))
        step20_holdout.update(sampling["holdout_seed_base"] + 10_000_000 + looks * 1_000_000 + i for i in range(sampling["primary_20_percent_step_n_holdout_per_look"]))
        for stratum_index in range(15):
            stress.update(
                sampling["holdout_seed_base"] + 500_000_000 + looks * 1_000_000 + stratum_index * 100 + i
                for i in range(sampling["stress_n_holdout_per_stratum_per_look"])
            )
    return {"calibration": calibration, "null_holdout": null_holdout, "step20_holdout": step20_holdout, "stress": stress}


def _current_seed_roles(protocol: dict[str, Any]) -> dict[str, set[int]]:
    sampling = protocol["sampling"]
    looks_values = protocol["data_contract"]["looks"]
    calibration: set[int] = set()
    null_holdout: set[int] = set()
    step20_holdout: set[int] = set()
    stress: set[int] = set()
    performance = set(
        sampling["performance_preflight"]["seed_base"] + i
        for i in range(sampling["performance_preflight"]["n_independent_scenarios"])
    )
    for looks in looks_values:
        calibration.update(
            sampling["calibration_seed_base"] + looks * 1_000_000 + sampling["calibration_seed_offset"] + i
            for i in range(protocol["sampling"]["primary_null_n_calibration_per_look"])
        )
        null_holdout.update(
            sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["holdout_null_seed_offset"] + i
            for i in range(protocol["sampling"]["primary_null_n_holdout_per_look"])
        )
        step20_holdout.update(
            sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["holdout_step20_seed_offset"] + i
            for i in range(protocol["sampling"]["primary_20_percent_step_n_holdout_per_look"])
        )
        for stratum_index in range(len(protocol["sampling"]["stress_strata"])):
            stress.update(
                sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["stress_seed_offset"] + stratum_index * 100 + i
                for i in range(protocol["sampling"]["stress_n_holdout_per_stratum_per_look"])
            )
    return {"performance_preflight": performance, "calibration": calibration, "null_holdout": null_holdout, "step20_holdout": step20_holdout, "stress": stress}


def audit_seed_streams(
    protocol: dict[str, Any],
    parent: dict[str, Any] | None = None,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    current_roles = _current_seed_roles(protocol)
    role_names = tuple(current_roles)
    within_overlap: dict[str, int] = {}
    for left_index, left_name in enumerate(role_names):
        for right_name in role_names[left_index + 1 :]:
            within_overlap[f"{left_name}:{right_name}"] = len(current_roles[left_name] & current_roles[right_name])
    within_count = sum(within_overlap.values())
    parent_overlap: dict[str, int] = {}
    if parent is not None:
        parent_roles = _parent_seed_roles(parent)
        for current_name, current_values in current_roles.items():
            for parent_name, parent_values in parent_roles.items():
                parent_overlap[f"{current_name}:{parent_name}"] = len(current_values & parent_values)
    previous_overlap: dict[str, int] = {}
    if previous is not None:
        previous_roles = _current_seed_roles(previous)
        for current_name, current_values in current_roles.items():
            for previous_name, previous_values in previous_roles.items():
                previous_overlap[f"{current_name}:{previous_name}"] = len(current_values & previous_values)
    return {
        "within_protocol_overlap_count": within_count,
        "within_protocol_overlap_by_role": within_overlap,
        "parent_v2_overlap_count": sum(parent_overlap.values()),
        "parent_v2_overlap_by_role": parent_overlap,
        "previous_jr1_v1_overlap_count": sum(previous_overlap.values()),
        "previous_jr1_v1_overlap_by_role": previous_overlap,
        "performance_seed_count": len(current_roles["performance_preflight"]),
        "role_seed_counts": {name: len(values) for name, values in current_roles.items()},
    }


def validate_seed_streams(
    protocol: dict[str, Any],
    parent: dict[str, Any] | None = None,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if protocol.get("protocol_id", "").endswith("V2") and previous is None:
        previous = load_protocol(PREVIOUS_PROTOCOL_PATH)
    audit = audit_seed_streams(protocol, parent, previous)
    if audit["within_protocol_overlap_count"]:
        raise ValueError(f"JR1 内部 seed 流重叠：{audit['within_protocol_overlap_by_role']}")
    if parent is not None and audit["parent_v2_overlap_count"]:
        raise ValueError(f"JR1 seed 流与未运行的父 V2 重叠：{audit['parent_v2_overlap_by_role']}")
    if previous is not None and audit["previous_jr1_v1_overlap_count"]:
        raise ValueError(f"JR1 V2 seed 流与已运行 V1 重叠：{audit['previous_jr1_v1_overlap_by_role']}")
    return audit


def build_preflight_scenarios(protocol: dict[str, Any], count: int | None = None) -> list[dict[str, Any]]:
    preflight = protocol["sampling"]["performance_preflight"]
    total = int(preflight["n_independent_scenarios"])
    scenario_count = total if count is None else int(count)
    if scenario_count < 1 or scenario_count > total:
        raise ValueError(f"预检场景数必须在 1 到 {total} 之间")
    scene_kinds = ("uniform", "heterogeneous", "low_intensity", "bright_structures")
    looks_values = protocol["data_contract"]["looks"]
    result: list[dict[str, Any]] = []
    for index in range(scenario_count):
        result.append({
            "condition": "performance_null",
            "subset": "performance_preflight",
            "looks": int(looks_values[index % len(looks_values)]),
            "seed": int(preflight["seed_base"] + index),
            "scene_kind": scene_kinds[index % len(scene_kinds)],
            "change_form": "none",
            "change_percent": 0.0,
            "affected_area_fraction": 0.25,
            "registration_drift_pixels": 0.0,
            "spatial_sigma": 0.0,
            "temporal_power_correlation": 0.0,
            "m4_seed": int(preflight["seed_base"] + 300_000_000 + index),
        })
    return result


def _parent_dates(protocol: dict[str, Any]) -> list[str]:
    return json.loads(PARENT_PROTOCOL_PATH.read_text(encoding="utf-8"))["historical_boundary"]["dates_utc"]


def _evaluate_m4_q_roi_rule(
    values: np.ndarray,
    valid: np.ndarray,
    *,
    seed: int,
    protocol: dict[str, Any],
    bootstrap_replicates: int,
) -> dict[str, Any]:
    """Run M4 on the same three 32x32 candidate ROIs used by the Q workflow."""
    rules = protocol["methods"]["M4"]
    roi_size = int(rules.get("candidate_roi_size_pixels", 32))
    texture_max = float(rules.get("candidate_roi_texture_max", 0.30))
    expected_roi_count = int(rules.get("candidate_roi_count", 3))
    valid_stack = np.broadcast_to(np.asarray(valid, dtype=bool)[None, :, :], np.asarray(values).shape)
    candidates = phase_j_q_analysis._candidate_rois(
        np.asarray(values, dtype=np.float64),
        valid_stack,
        size=roi_size,
        texture_max=texture_max,
    )
    if len(candidates) != expected_roi_count:
        return {
            "status": "UNCERTAIN",
            "selected_roi_count": len(candidates),
            "roi_size_pixels": roi_size,
            "complete_blocks": 0,
            "maximum_absolute_interval_bound": None,
            "roi_details": [],
            "reason": f"candidate ROI 数量 {len(candidates)} 不等于冻结要求 {expected_roi_count}",
        }

    details: list[dict[str, Any]] = []
    interval_bounds: list[float] = []
    complete_blocks: list[int] = []
    for index, roi in enumerate(candidates):
        row_off, col_off = int(roi["row_off"]), int(roi["col_off"])
        region = (
            slice(row_off, row_off + roi_size),
            slice(col_off, col_off + roi_size),
        )
        result = phase_j_q_analysis.temporal_equivalence(
            values[:, region[0], region[1]],
            valid_stack[:, region[0], region[1]],
            seed=(int(seed) + row_off * 1_000_003 + col_off * 10_007 + index) & ((1 << 63) - 1),
            block_size=int(rules["block_size_pixels"]),
            bootstrap_replicates=int(bootstrap_replicates),
            margin=max(abs(float(value)) for value in rules["relative_equivalence_margin"]),
        )
        intervals = result.get("intervals") or []
        maximum_bound = max(
            (max(abs(float(lower)), abs(float(upper))) for lower, upper in intervals),
            default=None,
        )
        if maximum_bound is not None:
            interval_bounds.append(maximum_bound)
        complete_blocks.append(int(result.get("complete_blocks", 0)))
        details.append({
            "intensity_level": str(roi["intensity_level"]),
            "row_off": row_off,
            "col_off": col_off,
            "size": roi_size,
            "robust_texture": float(roi["robust_texture"]),
            "status": str(result["status"]),
            "complete_blocks": int(result.get("complete_blocks", 0)),
            "maximum_absolute_interval_bound": maximum_bound,
        })
    statuses = [detail["status"] for detail in details]
    status = "FAIL" if "FAIL" in statuses else (
        "PASS" if len(statuses) == expected_roi_count and all(value == "PASS" for value in statuses) else "UNCERTAIN"
    )
    return {
        "status": status,
        "selected_roi_count": len(details),
        "roi_size_pixels": roi_size,
        "complete_blocks": min(complete_blocks, default=0),
        "maximum_absolute_interval_bound": max(interval_bounds, default=None),
        "roi_details": details,
    }


def evaluate_scenario(
    spec: dict[str, Any],
    protocol: dict[str, Any],
    *,
    image_shape: tuple[int, int] | None = None,
    m4_bootstrap_replicates: int | None = None,
) -> dict[str, Any]:
    dates = phase_j_statistics.parse_day_numbers(_parent_dates(protocol))
    shape = tuple(image_shape or protocol["data_contract"]["shape"][1:])
    started = time.perf_counter()
    scene = phase_j_simulation.simulate_group(
        dates=dates,
        n_looks=int(spec["looks"]),
        seed=int(spec["seed"]),
        scene_kind=str(spec.get("scene_kind", "uniform")),
        change_form=str(spec.get("change_form", "none")),
        change_percent=float(spec.get("change_percent", 0.0)),
        affected_area_fraction=float(spec.get("affected_area_fraction", 0.25)),
        registration_drift_pixels=float(spec.get("registration_drift_pixels", 0.0)),
        spatial_sigma=float(spec.get("spatial_sigma", 0.0)),
        temporal_power_correlation=float(spec.get("temporal_power_correlation", 0.0)),
        image_shape=shape,
    )
    simulated_at = time.perf_counter()
    stats = phase_j_statistics.scene_statistics(
        scene["observations"], dates, int(spec["looks"]), common_valid=scene["valid_mask"],
        m3_bootstrap_replicates=0, m3_seed=int(spec["seed"]),
    )
    statistics_at = time.perf_counter()
    m4_protocol = protocol["methods"]["M4"]
    m4_replicates = int(m4_protocol["bootstrap_replicates"] if m4_bootstrap_replicates is None else m4_bootstrap_replicates)
    m4 = _evaluate_m4_q_roi_rule(
        scene["observations"], scene["valid_mask"],
        seed=int(spec.get("m4_seed", int(spec["seed"]) + 300_000_000)),
        protocol=protocol,
        bootstrap_replicates=m4_replicates,
    )
    ended = time.perf_counter()
    return {
        "scenario": dict(spec),
        "metrics": {
            "M0": {
                "median": float(stats["m0"]["median"]),
                "p95": float(stats["m0"]["p95"]),
                "maximum": float(stats["m0"]["maximum"]),
                "legacy_gate_passed": bool(stats["m0"]["legacy_gate_passed"]),
            },
            "M1": {
                "statistic": float(stats["m1_statistic"]),
                "maximum_absolute_effect": float(stats["m1_maximum_absolute_effect"]),
            },
            "M2": {"statistic": float(stats["m2_statistic"])},
            "M4": {
                "status": str(m4["status"]),
                "selected_roi_count": int(m4["selected_roi_count"]),
                "roi_size_pixels": int(m4["roi_size_pixels"]),
                "complete_blocks": int(m4["complete_blocks"]),
                "bootstrap_replicates": m4_replicates,
                "roi_details": m4["roi_details"],
                "maximum_absolute_interval_bound": m4["maximum_absolute_interval_bound"],
                "reason": m4.get("reason"),
            },
        },
        "timing": {
            "simulation_seconds": simulated_at - started,
            "m0_m1_m2_m3_disabled_seconds": statistics_at - simulated_at,
            "m4_seconds": ended - statistics_at,
            "total_wall_seconds": ended - started,
        },
        "access": {"test_set_accessed": False, "test_set_used": False, "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False},
    }


def _evaluate_payload(payload: tuple[dict[str, Any], dict[str, Any], tuple[int, int] | None, int | None]) -> dict[str, Any]:
    spec, protocol, image_shape, m4_replicates = payload
    return evaluate_scenario(spec, protocol, image_shape=image_shape, m4_bootstrap_replicates=m4_replicates)


def _source_hashes() -> dict[str, str]:
    return {name: _sha256(ROOT / name) for name in SOURCE_FILES}


def _environment_record() -> dict[str, Any]:
    memory: dict[str, Any] = {"available_bytes": None, "total_bytes": None}
    try:
        import psutil
        memory = {"available_bytes": int(psutil.virtual_memory().available), "total_bytes": int(psutil.virtual_memory().total)}
    except ImportError:
        pass
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory": memory,
    }


def _child_cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(usage.ru_utime + usage.ru_stime)


def _child_peak_rss_kib() -> int:
    return int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_performance_preflight(
    output_path: str | Path,
    *,
    workers: Sequence[int] = (1, 2, 4),
) -> dict[str, Any]:
    protocol = load_protocol()
    parent = load_protocol(PARENT_PROTOCOL_PATH)
    seed_audit = validate_seed_streams(protocol, parent)
    worker_values = tuple(dict.fromkeys(int(value) for value in workers))
    if not worker_values or any(value < 1 or value > 4 for value in worker_values) or 1 not in worker_values:
        raise ValueError("预检 worker 数必须包含 1，且范围为 1–4")
    specs = build_preflight_scenarios(protocol)
    dates = phase_j_statistics.parse_day_numbers(_parent_dates(protocol))
    payloads = [(spec, protocol, None, None) for spec in specs]
    measurements: list[dict[str, Any]] = []
    canonical_metrics: dict[int, dict[str, Any]] | None = None
    serial_wall: float | None = None
    for worker_count in worker_values:
        wall_start = time.perf_counter()
        process_cpu_start = time.process_time()
        child_cpu_start = _child_cpu_seconds()
        parent_rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if worker_count == 1:
            results = [_evaluate_payload(payload) for payload in payloads]
        else:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                results = list(executor.map(_evaluate_payload, payloads))
        wall_seconds = time.perf_counter() - wall_start
        cpu_seconds = (time.process_time() - process_cpu_start) + (_child_cpu_seconds() - child_cpu_start)
        parent_peak = max(int(parent_rss_before), int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        child_peak = _child_peak_rss_kib() if worker_count > 1 else 0
        metrics_by_seed = {int(result["scenario"]["seed"]): result["metrics"] for result in results}
        if canonical_metrics is None:
            canonical_metrics = metrics_by_seed
            serial_wall = wall_seconds
        elif metrics_by_seed != canonical_metrics:
            raise RuntimeError(f"worker={worker_count} 改变了预检统计结果")
        speedup = float(serial_wall / wall_seconds) if serial_wall is not None and wall_seconds > 0 else 1.0
        measurements.append({
            "workers": worker_count,
            "scenario_count": len(results),
            "wall_seconds": wall_seconds,
            "cpu_seconds": cpu_seconds,
            "speedup_vs_serial": speedup,
            "parallel_efficiency": speedup / worker_count,
            "parent_peak_rss_kib": parent_peak,
            "largest_child_peak_rss_kib": child_peak,
            "conservative_peak_rss_kib": parent_peak + child_peak * worker_count,
        })
    output = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "parent_protocol_sha256": _sha256(PARENT_PROTOCOL_PATH),
        "source_sha256": _source_hashes(),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": "conda run --no-capture-output -n AISAR python -m scripts.phase_jr1_core preflight --output experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2/jr1_preflight_v2.json --workers 1 2 4",
        "scenario_count": len(specs),
        "scenarios": specs,
        "worker_measurements": measurements,
        "metrics_identical_across_worker_counts": True,
        "seed_audit": seed_audit,
        "environment": _environment_record(),
        "m3_full_scene_cost_artifact": "../phase_jr_core_m0_m1_m2_m4_20261204_v1/jr1_m3_cost_benchmark_v1.json",
        "access": {"test_set_accessed": False, "test_set_used": False, "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False},
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(output_path)
    _write_json_atomic(output_path, output)
    return output


def _scenario_spec(condition: str, subset: str, looks: int, seed: int, **kwargs: Any) -> dict[str, Any]:
    spec = {
        "condition": condition,
        "subset": subset,
        "looks": int(looks),
        "seed": int(seed),
        "scene_kind": "uniform",
        "change_form": "none",
        "change_percent": 0.0,
        "affected_area_fraction": 0.25,
        "registration_drift_pixels": 0.0,
        "spatial_sigma": 0.0,
        "temporal_power_correlation": 0.0,
        "m4_seed": int(seed) + 300_000_000,
    }
    spec.update(kwargs)
    return spec


def _specs_for_look(protocol: dict[str, Any], looks: int, subset: str) -> list[dict[str, Any]]:
    sampling = protocol["sampling"]
    specs: list[dict[str, Any]] = []
    if subset == "calibration":
        for index in range(sampling["primary_null_n_calibration_per_look"]):
            seed = sampling["calibration_seed_base"] + looks * 1_000_000 + sampling["calibration_seed_offset"] + index
            specs.append(_scenario_spec("primary_null_calibration", subset, looks, seed))
    elif subset == "evaluation":
        for index in range(sampling["primary_null_n_holdout_per_look"]):
            seed = sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["holdout_null_seed_offset"] + index
            specs.append(_scenario_spec("primary_null_holdout", "holdout", looks, seed))
        for index in range(sampling["primary_20_percent_step_n_holdout_per_look"]):
            seed = sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["holdout_step20_seed_offset"] + index
            specs.append(_scenario_spec("primary_step20_holdout", "holdout", looks, seed, change_form="step", change_percent=20))
        for stratum_index, (name, parameters) in enumerate(STRESS_CASES):
            for index in range(sampling["stress_n_holdout_per_stratum_per_look"]):
                seed = sampling["holdout_seed_base"] + looks * 1_000_000 + sampling["stress_seed_offset"] + stratum_index * 100 + index
                spec = _scenario_spec(name, "stress", looks, seed, **parameters)
                specs.append(spec)
    else:
        raise ValueError(f"未知场景子集：{subset}")
    return specs


def _flat_row(result: dict[str, Any], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    scenario = result["scenario"]
    metrics = result["metrics"]
    thresholds = thresholds or {}
    m1_rejected = None if "M1" not in thresholds else metrics["M1"]["statistic"] > thresholds["M1"]
    m2_rejected = None if "M2" not in thresholds else metrics["M2"]["statistic"] > thresholds["M2"]
    familywise = None if m1_rejected is None or m2_rejected is None else bool(m1_rejected or m2_rejected)
    return {
        "condition": scenario["condition"], "subset": scenario["subset"], "looks": scenario["looks"], "seed": scenario["seed"],
        "scene_kind": scenario["scene_kind"], "change_form": scenario["change_form"], "change_percent": scenario["change_percent"],
        "registration_drift_pixels": scenario["registration_drift_pixels"], "spatial_sigma": scenario["spatial_sigma"],
        "temporal_power_correlation": scenario["temporal_power_correlation"],
        "m0_median": metrics["M0"]["median"], "m0_p95": metrics["M0"]["p95"], "m0_maximum": metrics["M0"]["maximum"],
        "m0_legacy_gate_passed": metrics["M0"]["legacy_gate_passed"],
        "m1_statistic": metrics["M1"]["statistic"], "m1_maximum_absolute_effect": metrics["M1"]["maximum_absolute_effect"],
        "m2_statistic": metrics["M2"]["statistic"], "m4_status": metrics["M4"]["status"],
        "m4_selected_roi_count": metrics["M4"]["selected_roi_count"],
        "m4_roi_size_pixels": metrics["M4"]["roi_size_pixels"],
        "m4_complete_blocks": metrics["M4"]["complete_blocks"],
        "m4_max_interval_abs": metrics["M4"]["maximum_absolute_interval_bound"],
        "m4_roi_details_json": json.dumps(metrics["M4"]["roi_details"], ensure_ascii=False, sort_keys=True, allow_nan=False),
        "m4_uncertain_reason": metrics["M4"].get("reason", ""),
        "threshold_m1": thresholds.get("M1", ""), "threshold_m2": thresholds.get("M2", ""),
        "m1_rejected": "" if m1_rejected is None else m1_rejected,
        "m2_rejected": "" if m2_rejected is None else m2_rejected,
        "familywise_rejected": "" if familywise is None else familywise,
        "simulation_seconds": result["timing"]["simulation_seconds"],
        "statistics_seconds": result["timing"]["m0_m1_m2_m3_disabled_seconds"],
        "m4_seconds": result["timing"]["m4_seconds"], "total_wall_seconds": result["timing"]["total_wall_seconds"],
    }


CSV_FIELDS = (
    "condition", "subset", "looks", "seed", "scene_kind", "change_form", "change_percent", "registration_drift_pixels", "spatial_sigma", "temporal_power_correlation",
    "m0_median", "m0_p95", "m0_maximum", "m0_legacy_gate_passed", "m1_statistic", "m1_maximum_absolute_effect", "m2_statistic",
    "m4_status", "m4_selected_roi_count", "m4_roi_size_pixels", "m4_complete_blocks", "m4_max_interval_abs",
    "m4_roi_details_json", "m4_uncertain_reason", "threshold_m1", "threshold_m2", "m1_rejected", "m2_rejected", "familywise_rejected",
    "simulation_seconds", "statistics_seconds", "m4_seconds", "total_wall_seconds",
)


def _rate_record(successes: int, trials: int) -> dict[str, Any]:
    if trials < 1:
        raise ValueError("success rate requires at least one trial")
    lower, upper = phase_j_simulation._rate_record(successes, trials)["one_sided_95_lower"], phase_j_simulation._rate_record(successes, trials)["one_sided_95_upper"]
    return {"successes": int(successes), "trials": int(trials), "rate": float(successes / trials), "one_sided_95_lower": float(lower), "one_sided_95_upper": float(upper)}


def _evaluate_many(specs: Sequence[dict[str, Any]], protocol: dict[str, Any], pool: ProcessPoolExecutor | None) -> Iterator[dict[str, Any]]:
    payloads = ((spec, protocol, None, None) for spec in specs)
    if pool is None:
        yield from (_evaluate_payload(payload) for payload in payloads)
    else:
        yield from pool.map(_evaluate_payload, payloads)


def _aggregate_core(rows: list[dict[str, Any]], looks_values: Sequence[int], thresholds: dict[int, dict[str, float]]) -> dict[str, Any]:
    primary: dict[str, Any] = {}
    m0_summary: dict[str, Any] = {}
    m4_summary: dict[str, Any] = {}
    for looks in looks_values:
        null_rows = [row for row in rows if row["looks"] == looks and row["condition"] == "primary_null_holdout"]
        step_rows = [row for row in rows if row["looks"] == looks and row["condition"] == "primary_step20_holdout"]
        family_false = sum(bool(row["familywise_rejected"]) for row in null_rows)
        family_power = sum(bool(row["familywise_rejected"]) for row in step_rows)
        method_results: dict[str, Any] = {}
        for method in ("m1", "m2"):
            false_count = sum(bool(row[f"{method}_rejected"]) for row in null_rows)
            power_count = sum(bool(row[f"{method}_rejected"]) for row in step_rows)
            method_results[method] = {
                "false_rejection": _rate_record(false_count, len(null_rows)),
                "step20_detection": _rate_record(power_count, len(step_rows)),
            }
        family_false_record = _rate_record(family_false, len(null_rows))
        family_power_record = _rate_record(family_power, len(step_rows))
        primary[str(looks)] = {
            "familywise_false_rejection": family_false_record,
            "familywise_step20_detection": family_power_record,
            "methods": method_results,
            "status": "PASS" if family_false_record["one_sided_95_upper"] <= 0.05 and family_power_record["rate"] >= 0.8 else "UNCERTAIN",
        }
        m0_summary[str(looks)] = {}
        for condition, selected in (("primary_null_holdout", null_rows), ("primary_step20_holdout", step_rows)):
            maxima = np.asarray([row["m0_maximum"] for row in selected], dtype=np.float64)
            m0_summary[str(looks)][condition] = {
                "median_of_scene_maxima": float(np.median(maxima)),
                "p95_of_scene_maxima": float(np.quantile(maxima, 0.95)),
                "maximum_of_scene_maxima": float(np.max(maxima)),
                "legacy_0_1_gate_pass_rate": float(np.mean([row["m0_legacy_gate_passed"] for row in selected])),
            }
        m4_summary[str(looks)] = {}
        for condition, selected in (("stable_null", null_rows), ("step20", step_rows)):
            statuses = [row["m4_status"] for row in selected]
            m4_summary[str(looks)][condition] = {
                "pass": _rate_record(statuses.count("PASS"), len(statuses)),
                "fail": _rate_record(statuses.count("FAIL"), len(statuses)),
                "uncertain_count": statuses.count("UNCERTAIN"),
            }
    stress: dict[str, Any] = {}
    for condition in sorted({row["condition"] for row in rows if row["subset"] == "stress"}):
        selected = [row for row in rows if row["condition"] == condition]
        statuses = [row["m4_status"] for row in selected]
        stress[condition] = {
            "n_scenes": len(selected),
            "m0_legacy_gate_pass_rate": float(np.mean([row["m0_legacy_gate_passed"] for row in selected])),
            "m1_rejection_rate": float(np.mean([row["m1_rejected"] for row in selected])),
            "m2_rejection_rate": float(np.mean([row["m2_rejected"] for row in selected])),
            "m4_pass_rate": float(statuses.count("PASS") / len(statuses)),
            "m4_fail_rate": float(statuses.count("FAIL") / len(statuses)),
            "m4_uncertain_count": statuses.count("UNCERTAIN"),
            "interpretation": "每层 30 个独立场景，仅作预先指定的压力描述，不据此校准门槛。",
        }
    method_scores: dict[str, Any] = {}
    for method in ("m1", "m2"):
        method_scores[method] = {
            "maximum_fpr_upper95_across_looks": max(primary[str(look)]["methods"][method]["false_rejection"]["one_sided_95_upper"] for look in looks_values),
            "mean_step20_power_across_looks": float(np.mean([primary[str(look)]["methods"][method]["step20_detection"]["rate"] for look in looks_values])),
        }
    eligible = [method for method, score in method_scores.items() if score["maximum_fpr_upper95_across_looks"] <= 0.05 and score["mean_step20_power_across_looks"] >= 0.8]
    best = max(eligible or list(method_scores), key=lambda method: method_scores[method]["mean_step20_power_across_looks"])
    return {
        "primary_by_looks": primary,
        "m0_by_looks": m0_summary,
        "m4_by_looks": m4_summary,
        "stress_by_condition": stress,
        "method_scores": method_scores,
        "best_method": best,
        "best_method_status": "PASS" if eligible else "UNCERTAIN",
        "thresholds_by_looks": {str(look): thresholds[look] for look in looks_values},
    }


def run_core_matrix(output_root: str | Path = DEFAULT_OUTPUT_ROOT, *, workers: int = 4) -> dict[str, Any]:
    protocol = load_protocol()
    parent = load_protocol(PARENT_PROTOCOL_PATH)
    seed_audit = validate_seed_streams(protocol, parent)
    if workers < 1 or workers > int(protocol["resources"]["full_core_run_workers"]):
        raise ValueError("核心运行 worker 数超出冻结预算")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for name in ("jr1_run_manifest.json", "jr1_core_metrics.csv", "jr1_core_metrics.csv.part", "jr1_core_summary.json"):
        if (output_root / name).exists():
            raise FileExistsError(output_root / name)
    free_bytes = shutil.disk_usage(output_root).free
    if free_bytes < int(protocol["resources"]["minimum_free_disk_bytes"]):
        raise OSError(f"剩余磁盘空间低于保留门槛：{free_bytes}")
    protocol_sha = _sha256(PROTOCOL_PATH)
    started_at = dt.datetime.now(dt.timezone.utc)
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    child_cpu_start = _child_cpu_seconds()
    manifest_path = output_root / "jr1_run_manifest.json"
    manifest = {
        "schema_version": "1.0", "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol_sha,
        "parent_protocol_sha256": _sha256(PARENT_PROTOCOL_PATH), "source_sha256": _source_hashes(),
        "status": "RUNNING", "started_at_utc": started_at.isoformat(), "workers": workers,
        "seed_audit": seed_audit, "environment": _environment_record(), "minimum_free_disk_bytes": int(protocol["resources"]["minimum_free_disk_bytes"]),
        "test_set_accessed": False, "test_set_used": False, "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
    }
    _write_json_atomic(manifest_path, manifest)
    partial_csv = output_root / "jr1_core_metrics.csv.part"
    final_csv = output_root / "jr1_core_metrics.csv"
    rows: list[dict[str, Any]] = []
    thresholds: dict[int, dict[str, float]] = {}
    try:
        with partial_csv.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            completed = 0
            with ProcessPoolExecutor(max_workers=workers) if workers > 1 else _NullExecutor() as executor:
                pool = executor if isinstance(executor, ProcessPoolExecutor) else None
                for looks in protocol["data_contract"]["looks"]:
                    specs = _specs_for_look(protocol, int(looks), "calibration")
                    calibration_m1: list[float] = []
                    calibration_m2: list[float] = []
                    for result in _evaluate_many(specs, protocol, pool):
                        row = _flat_row(result)
                        rows.append(row)
                        writer.writerow(row)
                        calibration_m1.append(float(result["metrics"]["M1"]["statistic"]))
                        calibration_m2.append(float(result["metrics"]["M2"]["statistic"]))
                        completed += 1
                        if completed % 25 == 0:
                            handle.flush()
                            print(f"JR1 已处理 {completed} 个场景组。", flush=True)
                    alpha = float(protocol["statistics"]["calibration_alpha_per_method"])
                    thresholds[int(looks)] = {
                        "M1": phase_j_statistics.calibration_cutoff(calibration_m1, alpha),
                        "M2": phase_j_statistics.calibration_cutoff(calibration_m2, alpha),
                    }
                    specs = _specs_for_look(protocol, int(looks), "evaluation")
                    for result in _evaluate_many(specs, protocol, pool):
                        row = _flat_row(result, thresholds[int(looks)])
                        rows.append(row)
                        writer.writerow(row)
                        completed += 1
                        if completed % 25 == 0:
                            handle.flush()
                            print(f"JR1 已处理 {completed} 个场景组。", flush=True)
                        if time.perf_counter() - start_wall > int(protocol["resources"]["cpu_network_deadline_seconds"]):
                            raise TimeoutError("JR1 CPU/网络墙钟预算已耗尽，保留 .csv.part 与运行清单。")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial_csv, final_csv)
        aggregate = _aggregate_core(rows, protocol["data_contract"]["looks"], thresholds)
        summary = {
            "schema_version": "1.0", "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol_sha,
            "parent_protocol_sha256": _sha256(PARENT_PROTOCOL_PATH), "row_count": len(rows),
            "calibration_scene_count": int(len(protocol["data_contract"]["looks"]) * protocol["sampling"]["primary_null_n_calibration_per_look"]),
            "null_holdout_scene_count": int(len(protocol["data_contract"]["looks"]) * protocol["sampling"]["primary_null_n_holdout_per_look"]),
            "step20_holdout_scene_count": int(len(protocol["data_contract"]["looks"]) * protocol["sampling"]["primary_20_percent_step_n_holdout_per_look"]),
            "stress_scene_count": int(len(protocol["data_contract"]["looks"]) * len(STRESS_CASES) * protocol["sampling"]["stress_n_holdout_per_stratum_per_look"]),
            "M3_status": "cost diagnostic only; not used for inference or selection",
            "M3_cost_benchmark": "jr1_m3_cost_benchmark_v1.json",
            "seed_audit": seed_audit, "access": manifest | {"status": "COMPLETE"},
            **aggregate,
        }
        _write_json_atomic(output_root / "jr1_core_summary.json", summary)
        elapsed_wall = time.perf_counter() - start_wall
        elapsed_cpu = (time.process_time() - start_cpu) + (_child_cpu_seconds() - child_cpu_start)
        manifest.update({
            "status": "COMPLETE", "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "elapsed_wall_seconds": elapsed_wall, "elapsed_cpu_seconds_including_children": elapsed_cpu,
            "peak_rss_kib_parent": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "peak_rss_kib_largest_child": _child_peak_rss_kib(), "output_csv_sha256": _sha256(final_csv),
            "output_row_count": len(rows), "test_set_accessed": False, "test_set_used": False,
        })
        _write_json_atomic(manifest_path, manifest)
        print(f"JR1 核心模拟完成：场景组={len(rows)}，最佳候选={aggregate['best_method']}，状态={aggregate['best_method_status']}。", flush=True)
        return summary
    except Exception as error:
        manifest.update({"status": "FAILED", "failed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "error_type": type(error).__name__, "error": str(error), "completed_rows": len(rows)})
        _write_json_atomic(manifest_path, manifest)
        raise


class _NullExecutor:
    def __enter__(self) -> "_NullExecutor":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 Phase JR1 统计预检与 M0/M1/M2/M4 核心验证")
    commands = parser.add_subparsers(dest="command", required=True)
    preflight = commands.add_parser("preflight", help="测量 10 个训练侧场景和 CPU 并行效率")
    preflight.add_argument("--output", default=str(DEFAULT_OUTPUT_ROOT / "jr1_preflight_v2.json"))
    preflight.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    run = commands.add_parser("run", help="运行冻结的 JR1 核心统计矩阵")
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.command == "preflight":
        result = run_performance_preflight(args.output, workers=args.workers)
        print(json.dumps({"scenario_count": result["scenario_count"], "worker_measurements": result["worker_measurements"]}, ensure_ascii=False))
        return 0
    summary = run_core_matrix(args.output_root, workers=args.workers)
    print(json.dumps({"row_count": summary["row_count"], "best_method": summary["best_method"], "status": summary["best_method_status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
