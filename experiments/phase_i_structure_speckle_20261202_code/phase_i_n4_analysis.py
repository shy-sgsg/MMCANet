"""按场景组汇总 I3-N4 连续 looks 估计器的 Screen 结果。"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping

import numpy as np

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_n4_look_estimator_v6.json"
RUN_DIR = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_look_estimator_v6"
OUTPUT_DIR = REPO / "experiments/phase_i_structure_speckle_20261202_run02/runs/i3_n4_look_estimator_analysis_v1"
TRAINING_LOOKS = (1, 2, 4, 8)


def aggregate_screen_rows(rows: Iterable[Mapping[str, Any]], expected_replicates: int = 3) -> list[dict[str, Any]]:
    if expected_replicates < 1:
        raise ValueError("expected_replicates must be positive")
    grouped: dict[tuple[int, int], dict[int, float]] = defaultdict(dict)
    group_looks: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        for flag in ("test_set_accessed", "test_set_used"):
            if row.get(flag) not in (False, "False", "false", "0"):
                raise ValueError(f"N4 Screen row must set {flag}=false")
        if row.get("selection_or_model_choice") not in (True, "True", "true", "1"):
            raise ValueError("N4 Screen row must disclose selection/model-choice use")
        group_id = int(row["group_id"])
        look = int(row["true_looks"])
        replicate = int(row["noise_replicate"])
        estimate = float(row["estimated_looks"])
        if replicate < 1 or replicate > expected_replicates or not math.isfinite(estimate) or estimate <= 0:
            raise ValueError("N4 Screen row has invalid replicate or estimated looks")
        key = (look, group_id)
        if replicate in grouped[key]:
            raise ValueError(f"duplicate N4 Screen replicate: L{look}/group{group_id}/rep{replicate}")
        grouped[key][replicate] = estimate
        group_looks[group_id].add(look)
    if not grouped:
        raise ValueError("N4 Screen results are empty")
    expected_replicate_ids = set(range(1, expected_replicates + 1))
    looks = sorted({look for look, _ in grouped})
    group_ids = sorted(group_looks)
    if any(group_looks[group_id] != set(looks) for group_id in group_ids):
        raise ValueError("N4 Screen groups do not share complete look coverage")
    output: list[dict[str, Any]] = []
    for look in looks:
        for group_id in group_ids:
            estimates = grouped[(look, group_id)]
            if set(estimates) != expected_replicate_ids:
                raise ValueError(f"N4 Screen replicate coverage differs: L{look}/group{group_id}")
            estimate = mean(estimates[index] for index in sorted(estimates))
            nearest = min(TRAINING_LOOKS, key=lambda level: (abs(math.log(level) - math.log(estimate)), level))
            log_error = math.log(estimate) - math.log(look)
            output.append({
                "group_id": group_id,
                "true_looks": look,
                "estimated_looks": estimate,
                "logL_error": log_error,
                "absolute_logL_error": abs(log_error),
                "absolute_L_error": abs(estimate - look),
                "relative_L_error": abs(estimate - look) / look,
                "nearest_training_level": nearest,
                "nearest_training_logL_distance": abs(math.log(nearest) - math.log(look)),
                "exact_training_level_match": int(nearest == look) if look in TRAINING_LOOKS else None,
                "noise_replicates_averaged": expected_replicates,
            })
    return output


def _bootstrap_mean_ci(values: list[float], *, seed: int, resamples: int) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all() or resamples < 100:
        raise ValueError("bootstrap needs finite group values and at least 100 resamples")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, len(array), size=(resamples, len(array)))
    means = array[indexes].mean(axis=1)
    return float(array.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_by_look(group_rows: list[dict[str, Any]], *, seed: int, resamples: int) -> list[dict[str, Any]]:
    metrics = ("logL_rmse", "logL_mae", "L_absolute_error", "L_relative_error", "exact_training_level_accuracy", "nearest_training_logL_distance")
    output = []
    looks = sorted({int(row["true_looks"]) for row in group_rows})
    for look_index, look in enumerate(looks):
        current = [row for row in group_rows if int(row["true_looks"]) == look]
        metric_values: dict[str, list[float]] = {
            "logL_rmse": [float(row["logL_error"]) ** 2 for row in current],
            "logL_mae": [float(row["absolute_logL_error"]) for row in current],
            "L_absolute_error": [float(row["absolute_L_error"]) for row in current],
            "L_relative_error": [float(row["relative_L_error"]) for row in current],
            "nearest_training_logL_distance": [float(row["nearest_training_logL_distance"]) for row in current],
        }
        if look in TRAINING_LOOKS:
            metric_values["exact_training_level_accuracy"] = [float(row["exact_training_level_match"]) for row in current]
        for metric in metrics:
            if metric not in metric_values:
                output.append({"true_looks": look, "metric": metric, "estimate": None, "ci95_low": None, "ci95_high": None, "n_groups": len(current), "bootstrap_seed": seed + look_index * 10 + len(output), "bootstrap_resamples": resamples})
                continue
            values = metric_values[metric]
            metric_seed = seed + look_index * 10 + len(output)
            estimate, lower, upper = _bootstrap_mean_ci(values, seed=metric_seed, resamples=resamples)
            if metric == "logL_rmse":
                estimate, lower, upper = math.sqrt(estimate), math.sqrt(max(0.0, lower)), math.sqrt(max(0.0, upper))
            output.append({"true_looks": look, "metric": metric, "estimate": estimate, "ci95_low": lower, "ci95_high": upper, "n_groups": len(current), "bootstrap_seed": metric_seed, "bootstrap_resamples": resamples})
    return output


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty results: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run() -> dict[str, Any]:
    protocol = verify_frozen_protocol(PROTOCOL)
    run_manifest_path = RUN_DIR / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    if run_manifest.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("N4 estimator run/protocol hash mismatch")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used"):
        if run_manifest.get(flag) is not False or protocol.get(flag) is not False:
            raise ValueError(f"N4 estimator protocol/run must set {flag}=false")
    if protocol["evaluation_rule"].get("final_role_accessed") is not False:
        raise ValueError("N4 Final cohort must remain sealed")
    input_path = RUN_DIR / "screen_estimator_eval.csv"
    expected_hash = run_manifest["outputs"]["screen_estimator_eval.csv"]
    if sha256_file(input_path) != expected_hash:
        raise ValueError("N4 Screen evaluation result hash mismatch")
    rows = aggregate_screen_rows(_read_csv(input_path), expected_replicates=3)
    bootstrap = protocol["evaluation_rule"]["bootstrap"]
    summaries = summarize_by_look(rows, seed=int(bootstrap["seed"]), resamples=int(bootstrap["resamples"]))
    if OUTPUT_DIR.exists():
        raise FileExistsError(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True)
    _write_csv(OUTPUT_DIR / "n4_group_summary.csv", rows)
    _write_csv(OUTPUT_DIR / "n4_look_bootstrap_summary.csv", summaries)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps({"screen_group_count": len({row['group_id'] for row in rows}), "looks": sorted({row['true_looks'] for row in rows}), "group_rows": len(rows), "replicates_averaged_within_group": 3, "metrics": summaries, "selection_or_model_choice": True, "test_set_accessed": False, "test_set_used": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "protocol_path": PROTOCOL.relative_to(REPO).as_posix(),
        "protocol_sha256": protocol["protocol_sha256"],
        "estimator_run_manifest_sha256": sha256_file(run_manifest_path),
        "screen_estimator_eval_sha256": sha256_file(input_path),
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "screen_group_count": len({row["group_id"] for row in rows}),
        "group_rows": len(rows),
        "replicates_averaged_within_group": 3,
        "bootstrap_seed": int(bootstrap["seed"]),
        "bootstrap_resamples": int(bootstrap["resamples"]),
        "selection_or_model_choice": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "outputs": {name: sha256_file(OUTPUT_DIR / name) for name in ("n4_group_summary.csv", "n4_look_bootstrap_summary.csv", "summary.json")},
    }
    (OUTPUT_DIR / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True))
