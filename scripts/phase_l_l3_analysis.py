"""Phase L3 冻结development_l3逐组评价与配对bootstrap分析。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_evaluation import evaluate_frozen_model
from scripts.phase_l_models import build_phase_l_model
from scripts.phase_l_runner import array_sha256, build_phase_l_role_arrays


EXPECTED_RUN_IDS = (
    "l3_a_single_s20261220",
    "l3_b_equal_s20261220",
    "l3_c_median_s20261220",
    "l3_d_rrns_s20261220",
    "l3_e_rrns_mask_s20261220",
    "l3_f_oracle_s20261220",
)
METHOD_IDS = (
    "L3-A-single",
    "L3-B-equal",
    "L3-C-median",
    "L3-D-rrns",
    "L3-E-rrns-mask",
    "L3-F-oracle",
)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20261220
DEVELOPMENT_ROLE = "development_l3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须为对象：{path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"CSV没有数据行：{path}")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _finite_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _validate_log(run_dir: Path, filename: str, expected_steps: list[int]) -> dict[str, Any]:
    path = run_dir / filename
    rows = _read_csv(path)
    step_key = "step" if "step" in rows[0] else "update"
    steps = [int(row[step_key]) for row in rows]
    strict = len(steps) == len(set(steps)) and steps == sorted(steps)
    finite = True
    for row in rows:
        for key, value in row.items():
            if key in {
                "method",
                "target_role",
                "supervision_strategy",
                "target_strategy",
                "selection_target_role",
            }:
                continue
            number = _finite_number(value)
            if number is None:
                finite = False
    return {
        "path": str(path),
        "rows": len(rows),
        "expected_rows": len(expected_steps),
        "step_coverage": steps == expected_steps,
        "strictly_increasing_steps": strict,
        "all_numeric_fields_finite": finite,
        "first_step": steps[0],
        "last_step": steps[-1],
        "sha256": _sha256(path),
        "pass": len(rows) == len(expected_steps) and steps == expected_steps and strict and finite,
    }


def _audit_run(matrix_dir: Path, run_id: str, method_id: str) -> dict[str, Any]:
    run_dir = matrix_dir / "runs" / run_id
    manifest_path = run_dir / "manifest.json"
    config_path = run_dir / "config.json"
    runtime_path = run_dir / "runtime.json"
    freeze_path = run_dir / "checkpoint_freeze.json"
    manifest = _read_json(manifest_path)
    config = _read_json(config_path)
    runtime = _read_json(runtime_path)
    freeze = _read_json(freeze_path)
    checks: dict[str, bool] = {}
    checks["complete"] = manifest.get("status") == "complete" and runtime.get("status") == "complete"
    checks["identity"] = manifest.get("run_id") == run_id and manifest.get("seed") == 20261220
    checks["common_budget"] = (
        manifest.get("configured_updates") == 5000
        and manifest.get("completed_updates") == 5000
        and config.get("updates") == 5000
        and runtime.get("completed_updates") == 5000
    )
    checks["method_target_role"] = (
        manifest.get("selection_target_role") == "clean_development_l3_hr"
        and config.get("selection_target_role") == "clean_development_l3_hr"
        and manifest.get("training_target_role") == {
            "L3-A-single": "single_independent_noisy_reference",
            "L3-B-equal": "eight_reference_equal_mean",
            "L3-C-median": "eight_reference_pixel_median",
            "L3-D-rrns": "eight_reference_reliability_weighted",
            "L3-E-rrns-mask": "reliability_weighted_masked_changed_pixels",
            "L3-F-oracle": "oracle_reliability_diagnostic_only",
        }[method_id]
    )
    checks["test_flags_false"] = all(
        item is False
        for item in (
            manifest.get("test_set_accessed"),
            manifest.get("test_set_used"),
            config.get("test_set_accessed"),
            config.get("test_set_used"),
            freeze.get("test_set_accessed"),
            freeze.get("test_set_used"),
        )
    )
    checks["config_hash_closure"] = (
        _sha256(config_path) == manifest.get("config_sha256") == freeze.get("config_sha256")
    )
    checks["manifest_freeze_closure"] = _sha256(manifest_path) == freeze.get("manifest_sha256")
    checkpoint_hashes = manifest.get("checkpoint_sha256", {})
    best_path = run_dir / "checkpoints" / "best.pt"
    last_path = run_dir / "checkpoints" / "last.pt"
    resume_path = run_dir / "checkpoints" / "resume_state.pt"
    checks["checkpoint_hash_closure"] = (
        freeze.get("checkpoint") == "checkpoints/best.pt"
        and best_path.is_file()
        and _sha256(best_path) == freeze.get("checkpoint_sha256") == checkpoint_hashes.get("best.pt")
        and last_path.is_file()
        and _sha256(last_path) == checkpoint_hashes.get("last.pt")
        and resume_path.is_file()
        and _sha256(resume_path) == checkpoint_hashes.get("resume_state.pt")
    )
    checks["source_hash_closure"] = all(
        Path(relative).is_file() and _sha256(Path(relative)) == expected
        for relative, expected in manifest.get("source_sha256", {}).items()
    )
    checks["input_fingerprint_closure"] = (
        _canonical_sha256(manifest.get("input_fingerprint", {}))
        == manifest.get("input_fingerprint_sha256")
        == config.get("input_fingerprint_sha256")
    )
    train_log = _validate_log(run_dir, "train_log.csv", [1, *range(50, 5001, 50)])
    selection_log = _validate_log(run_dir, "selection_log.csv", list(range(500, 5001, 500)))
    checks["train_log"] = train_log["pass"]
    checks["selection_log"] = selection_log["pass"]
    passed = all(checks.values())
    if not passed:
        failed = [key for key, value in checks.items() if not value]
        raise ValueError(f"{run_id}完整性审计失败：{failed}")
    return {
        "run_id": run_id,
        "method_id": method_id,
        "status": "PASS",
        "checks": checks,
        "train_log": train_log,
        "selection_log": selection_log,
        "runtime": runtime,
        "config_sha256": manifest["config_sha256"],
        "manifest_sha256": _sha256(manifest_path),
        "input_fingerprint_sha256": manifest["input_fingerprint_sha256"],
        "source_sha256": manifest["source_sha256"],
        "checkpoint_sha256": checkpoint_hashes,
        "best_checkpoint": freeze,
        "test_set_accessed": False,
        "test_set_used": False,
    }


def _load_l3_development(matrix_dir: Path) -> dict[str, Any]:
    dataset_manifest = _read_json(matrix_dir / "dataset_manifest.json")
    role_manifest = dataset_manifest.get("roles", {}).get(DEVELOPMENT_ROLE)
    if not isinstance(role_manifest, dict):
        raise ValueError("matrix dataset manifest缺少development_l3角色")
    data = build_phase_l_role_arrays(DEVELOPMENT_ROLE, reference_count=1)
    if tuple(int(value) for value in data["group_ids"]) != phase_l_group_ids(DEVELOPMENT_ROLE):
        raise ValueError("重建的development_l3 group ID与冻结cohort不一致")
    expected_hashes = role_manifest.get("array_sha256", {})
    for key, expected in expected_hashes.items():
        if data.get("array_sha256", {}).get(key) != expected:
            raise ValueError(f"development_l3数组哈希不匹配：{key}")
    if data["array_sha256"].get("input_lr") != expected_hashes.get("input_lr"):
        raise ValueError("development_l3 input_lr与matrix manifest不匹配")
    if data["array_sha256"].get("clean_hr") != expected_hashes.get("clean_hr"):
        raise ValueError("development_l3 clean_hr与matrix manifest不匹配")
    if len(data["group_ids"]) != 256:
        raise ValueError("development_l3必须完整覆盖冻结的256个group")
    data["array_sha256"] = dict(data["array_sha256"])
    return data


def _make_final_checkpoint_view(run_dir: Path, destination: Path) -> Path:
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = destination / "checkpoints"
    checkpoint_dir.mkdir()
    original_manifest = run_dir / "manifest.json"
    original_checkpoint = run_dir / "checkpoints" / "last.pt"
    if not original_checkpoint.is_file():
        raise FileNotFoundError(original_checkpoint)
    shutil.copyfile(original_manifest, destination / "manifest.json")
    final_link = checkpoint_dir / "last.pt"
    os.link(original_checkpoint, final_link)
    manifest = _read_json(original_manifest)
    freeze = {
        "run_id": manifest["run_id"],
        "checkpoint": "checkpoints/last.pt",
        "checkpoint_sha256": _sha256(final_link),
        "manifest_sha256": _sha256(destination / "manifest.json"),
        "config_sha256": manifest["config_sha256"],
        "test_set_accessed": False,
        "test_set_used": False,
        "analysis_checkpoint_variant": "final",
        "original_run_dir": str(run_dir),
    }
    _write_json(destination / "checkpoint_freeze.json", freeze)
    return destination


def _metric_summaries(evaluations_root: Path, run_eval_dirs: Mapping[str, Path]) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for evaluation_id, evaluation_dir in run_eval_dirs.items():
        rows = _read_csv(evaluation_dir / "per_group_metrics.csv")
        excluded = {"seed", "group_id"}
        for key in rows[0]:
            if key in excluded:
                continue
            values = [_finite_number(row.get(key)) for row in rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            rows_out.append(
                {
                    "evaluation_id": evaluation_id,
                    "metric": key,
                    "group_count": len(rows),
                    "finite_count": len(present),
                    "missing_or_nonfinite_count": len(rows) - len(present),
                    "mean": float(np.mean(present, dtype=np.float64)),
                    "median": float(np.median(present)),
                    "std_population": float(np.std(present, dtype=np.float64)),
                }
            )
    fields = [
        "evaluation_id", "metric", "group_count", "finite_count",
        "missing_or_nonfinite_count", "mean", "median", "std_population",
    ]
    _write_csv(evaluations_root.parent / "metric_summary.csv", rows_out, fields)
    return rows_out


def _paired_bootstrap(
    evaluations_root: Path,
    run_eval_dirs: Mapping[str, Path],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, np.ndarray] = {}
    values: dict[str, dict[int, float]] = {}
    for method_id in METHOD_IDS:
        for variant in ("best", "final"):
            evaluation_id = f"{method_id}:{variant}"
            rows = _read_csv(run_eval_dirs[evaluation_id] / "per_group_metrics.csv")
            group_map: dict[int, float] = {}
            for row in rows:
                if row.get("cohort") != DEVELOPMENT_ROLE:
                    raise ValueError(f"{evaluation_id}出现错误cohort")
                group_id = int(row["group_id"])
                if group_id in group_map:
                    raise ValueError(f"{evaluation_id}出现重复group_id={group_id}")
                metric = _finite_number(row.get("model_psnr_db"))
                if metric is None:
                    raise ValueError(f"{evaluation_id}的model_psnr_db含缺失或非有限值")
                group_map[group_id] = metric
            values.setdefault(variant, {})[method_id] = group_map
    expected_groups = set(phase_l_group_ids(DEVELOPMENT_ROLE))
    for variant, methods in values.items():
        for method_id, group_map in methods.items():
            if set(group_map) != expected_groups:
                raise ValueError(f"{variant}/{method_id}的group集合不完整")

    rng = np.random.default_rng(seed)
    output_rows: list[dict[str, Any]] = []
    descriptive: dict[str, Any] = {}
    for variant in ("best", "final"):
        methods = values[variant]
        descriptive[variant] = {}
        for method_id in METHOD_IDS:
            method_values = np.asarray(
                [methods[method_id][group_id] for group_id in sorted(expected_groups)],
                dtype=np.float64,
            )
            descriptive[variant][method_id] = {
                "group_count": int(len(method_values)),
                "mean_psnr_db": float(method_values.mean()),
                "median_psnr_db": float(np.median(method_values)),
                "std_population_psnr_db": float(method_values.std(ddof=0)),
            }
        for method_id in METHOD_IDS:
            for comparator in ("L3-A-single", "L3-B-equal"):
                if method_id == comparator:
                    continue
                group_ids = sorted(expected_groups)
                delta = np.asarray(
                    [methods[method_id][gid] - methods[comparator][gid] for gid in group_ids],
                    dtype=np.float64,
                )
                indices = rng.integers(0, len(delta), size=(replicates, len(delta)))
                sampled = delta[indices]
                mean_boot = sampled.mean(axis=1)
                median_boot = np.median(sampled, axis=1)
                output_rows.append(
                    {
                        "checkpoint_variant": variant,
                        "method_id": method_id,
                        "comparator": comparator,
                        "direction": "candidate_minus_comparator",
                        "group_count": int(len(delta)),
                        "mean_delta_psnr_db": float(delta.mean()),
                        "mean_ci95_low": float(np.quantile(mean_boot, 0.025)),
                        "mean_ci95_high": float(np.quantile(mean_boot, 0.975)),
                        "median_delta_psnr_db": float(np.median(delta)),
                        "median_ci95_low": float(np.quantile(median_boot, 0.025)),
                        "median_ci95_high": float(np.quantile(median_boot, 0.975)),
                        "bootstrap_replicates": int(replicates),
                        "bootstrap_seed": int(seed),
                    }
                )
    fields = [
        "checkpoint_variant", "method_id", "comparator", "direction", "group_count",
        "mean_delta_psnr_db", "mean_ci95_low", "mean_ci95_high",
        "median_delta_psnr_db", "median_ci95_low", "median_ci95_high",
        "bootstrap_replicates", "bootstrap_seed",
    ]
    _write_csv(evaluations_root.parent / "paired_bootstrap.csv", output_rows, fields)
    return output_rows, descriptive


def run_analysis(
    *,
    matrix_dir: str | Path,
    output_dir: str | Path,
    device: str = "cuda",
    batch_size: int = 64,
) -> dict[str, Any]:
    matrix_path = Path(matrix_dir)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用，冻结L3分析要求显式CUDA评价")
    protocol_path = Path("protocols/phase_l/phase_l_l3_rrns_screen_v1.json")
    addendum_path = Path("protocols/phase_l/phase_l_l3_analysis_addendum_v1a.json")
    protocol_sha = _sha256(protocol_path)
    protocol = _read_json(protocol_path)
    addendum = _read_json(addendum_path)
    if addendum.get("base_protocol_sha256") != protocol_sha:
        raise ValueError("L3分析补充协议绑定的base protocol SHA不匹配")
    matrix_status = _read_json(matrix_path / "matrix_status.json")
    if matrix_status.get("status") != "complete":
        raise ValueError("L3矩阵未完整完成")
    if tuple(matrix_status.get("completed_runs", [])) != EXPECTED_RUN_IDS:
        raise ValueError("L3 matrix_status的run次序或覆盖与冻结六臂不一致")
    if matrix_status.get("test_set_accessed") is not False or matrix_status.get("test_set_used") is not False:
        raise ValueError("matrix test flags必须为false")
    # Runner schema: matrix_results.json is a JSON array, unlike the object-valued manifests.
    matrix_results = json.loads((matrix_path / "matrix_results.json").read_text(encoding="utf-8"))
    if not isinstance(matrix_results, list) or tuple(item.get("run_id") for item in matrix_results) != EXPECTED_RUN_IDS:
        raise ValueError("matrix_results必须完整且顺序符合冻结六臂")
    matrix_config = _read_json(matrix_path / "matrix_config.json")
    expected_matrix = {
        "architecture": "EDSR-Joint",
        "development_role": DEVELOPMENT_ROLE,
        "seed": 20261220,
        "updates": 5000,
        "batch_size": 64,
        "learning_rate": 0.0003,
        "features": 32,
        "blocks": 8,
        "looks": 4,
        "device": "cuda",
    }
    for key, expected in expected_matrix.items():
        if matrix_config.get(key) != expected:
            raise ValueError(f"matrix_config合同不匹配：{key}")
    if not all(value is False for value in addendum.get("sealed_roles", {}).values()):
        raise ValueError("L3 analysis addendum保护角色标志必须为false")

    run_audits = [
        _audit_run(matrix_path, run_id, method_id)
        for run_id, method_id in zip(EXPECTED_RUN_IDS, METHOD_IDS, strict=True)
    ]
    data = _load_l3_development(matrix_path)
    group_ids_sha256 = array_sha256(np.asarray(data["group_ids"], dtype=np.int64))
    destination.mkdir(parents=True, exist_ok=False)
    evaluation_root = destination / "evaluations"
    evaluation_root.mkdir()
    analysis_manifest: dict[str, Any] = {
        "analysis_id": addendum["analysis_id"],
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "matrix_dir": str(matrix_path),
        "matrix_status_sha256": _sha256(matrix_path / "matrix_status.json"),
        "matrix_results_sha256": _sha256(matrix_path / "matrix_results.json"),
        "matrix_config_sha256": _sha256(matrix_path / "matrix_config.json"),
        "protocol_sha256": protocol_sha,
        "analysis_addendum_sha256": _sha256(addendum_path),
        "analysis_source_sha256": {
            "scripts/phase_l_l3_analysis.py": _sha256(Path(__file__).resolve()),
            "scripts/phase_l_evaluation.py": _sha256(Path("scripts/phase_l_evaluation.py")),
            "scripts/phase_l_metrics.py": _sha256(Path("scripts/phase_l_metrics.py")),
            "scripts/phase_l_screen_writer.py": _sha256(Path("scripts/phase_l_screen_writer.py")),
            "scripts/phase_l_data.py": _sha256(Path("scripts/phase_l_data.py")),
            "scripts/phase_l_models.py": _sha256(Path("scripts/phase_l_models.py")),
        },
        "role": DEVELOPMENT_ROLE,
        "group_count": len(data["group_ids"]),
        "group_ids_sha256": group_ids_sha256,
        "input_array_sha256": data["array_sha256"],
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "run_integrity_audits": run_audits,
        "completed_evaluations": [],
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(destination / "analysis_manifest.json", analysis_manifest)
    (destination / "command.txt").write_text(" ".join(sys.argv) + "\n", encoding="utf-8")

    evaluation_dirs: dict[str, Path] = {}
    try:
        for run_id, method_id in zip(EXPECTED_RUN_IDS, METHOD_IDS, strict=True):
            run_dir = matrix_path / "runs" / run_id
            for variant in ("best", "final"):
                if variant == "best":
                    checkpoint_run_dir = run_dir
                else:
                    checkpoint_run_dir = _make_final_checkpoint_view(
                        run_dir,
                        destination / "checkpoint_views" / run_id / "final",
                    )
                evaluation_id = f"{method_id}:{variant}"
                eval_dir = evaluation_root / run_id / variant
                model = build_phase_l_model(
                    matrix_config["architecture"],
                    features=int(matrix_config["features"]),
                    blocks=int(matrix_config["blocks"]),
                )
                runtime = evaluate_frozen_model(
                    run_dir=checkpoint_run_dir,
                    model=model,
                    data=data,
                    output_dir=eval_dir,
                    method_id=f"{method_id}-{variant}",
                    seed=int(matrix_config["seed"]),
                    cohort=DEVELOPMENT_ROLE,
                    batch_size=int(batch_size),
                    device=device,
                    looks=4,
                )
                evaluation_dirs[evaluation_id] = eval_dir
                analysis_manifest["completed_evaluations"].append(
                    {
                        "evaluation_id": evaluation_id,
                        "method_id": method_id,
                        "checkpoint_variant": variant,
                        "output_dir": str(eval_dir),
                        "evaluation_manifest_sha256": _sha256(eval_dir / "evaluation_manifest.json"),
                        "per_group_metrics_sha256": _sha256(eval_dir / "per_group_metrics.csv"),
                        "runtime": runtime,
                    }
                )
                _write_json(destination / "analysis_manifest.json", analysis_manifest)

        metric_summaries = _metric_summaries(evaluation_root, evaluation_dirs)
        bootstrap_rows, descriptive = _paired_bootstrap(evaluation_root, evaluation_dirs)
        analysis_manifest.update(
            {
                "status": "complete",
                "ended_utc": datetime.now(timezone.utc).isoformat(),
                "metric_summary_sha256": _sha256(destination / "metric_summary.csv"),
                "paired_bootstrap_sha256": _sha256(destination / "paired_bootstrap.csv"),
                "metric_summary_rows": len(metric_summaries),
                "paired_bootstrap_rows": len(bootstrap_rows),
                "descriptive_psnr": descriptive,
            }
        )
        _write_json(destination / "analysis_manifest.json", analysis_manifest)
        return analysis_manifest
    except Exception as exc:
        analysis_manifest.update(
            {
                "status": "failed",
                "ended_utc": datetime.now(timezone.utc).isoformat(),
                "exception_type": type(exc).__name__,
                "exception": str(exc),
            }
        )
        _write_json(destination / "analysis_manifest.json", analysis_manifest)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="执行Phase L3冻结development逐组评价和配对bootstrap")
    parser.add_argument("--matrix-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    result = run_analysis(
        matrix_dir=args.matrix_dir,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "group_count": result["group_count"],
                "completed_evaluations": len(result["completed_evaluations"]),
                "paired_bootstrap_rows": result["paired_bootstrap_rows"],
                "test_set_accessed": result["test_set_accessed"],
                "test_set_used": result["test_set_used"],
                "evaluation_l4_accessed": result["evaluation_l4_accessed"],
                "l6_evaluation_accessed": result["l6_evaluation_accessed"],
                "stress_accessed": result["stress_accessed"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
