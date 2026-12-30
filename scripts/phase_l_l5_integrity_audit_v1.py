"""独立核验 Phase L5 v1z 已冻结训练与一次性探索评价产物。"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_REL = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_real_rtc_screen_20261218_v1z"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main() -> int:
    run_dir = ROOT / RUN_REL
    output = run_dir / "integrity_audit_v1.json"
    if output.exists():
        print(f"拒绝覆盖既有审计文件：{output}", file=sys.stderr)
        return 2

    run = read_json(run_dir / "run_manifest.json")
    frozen = read_json(run_dir / "frozen_config.json")
    protocol_path = ROOT / run["protocol_path"]
    protocol = read_json(protocol_path)
    checks: list[dict[str, Any]] = []

    def record(name: str, passed: bool, detail: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    record("run_completed_and_checkpoints_frozen",
           run.get("status") == "complete" and run.get("model_checkpoints_frozen") is True,
           {"status": run.get("status"), "model_checkpoints_frozen": run.get("model_checkpoints_frozen")})
    record("protocol_hash", sha256(protocol_path) == run["protocol_sha256"],
           {"expected": run["protocol_sha256"], "actual": sha256(protocol_path)})
    config_hash = canonical_sha256(frozen["config"])
    record("frozen_config_hash", config_hash == run["config_sha256"] == frozen["config_sha256"],
           {"expected": run["config_sha256"], "actual": config_hash})

    source_results = {}
    for raw_path, expected in run["source_sha256"].items():
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        actual = sha256(path) if path.is_file() else None
        source_results[raw_path] = actual == expected
    record("source_hashes", bool(source_results) and all(source_results.values()),
           {"count": len(source_results), "mismatches": [p for p, ok in source_results.items() if not ok]})

    input_results = {}
    for name, entry in protocol["evidence_inputs"].items():
        if not name.endswith("_sha256") and f"{name}_sha256" in protocol["evidence_inputs"]:
            path = ROOT / protocol["evidence_inputs"][name]
            expected = protocol["evidence_inputs"][f"{name}_sha256"]
            actual = sha256(path) if path.is_file() else None
            input_results[name] = actual == expected == run["input_sha256"].get(name)
    l2_path = ROOT / protocol["start_condition"]["l2_matrix_status"]
    l2_hash = sha256(l2_path) if l2_path.is_file() else None
    record("frozen_input_and_l2_hashes",
           bool(input_results) and all(input_results.values()) and l2_hash == run["l2_matrix_status_sha256"],
           {"input_count": len(input_results), "input_mismatches": [k for k, ok in input_results.items() if not ok],
            "l2_expected": run["l2_matrix_status_sha256"], "l2_actual": l2_hash})

    stage_results = {}
    for stage_id, stage in run["stages"].items():
        stage_dir = run_dir / "checkpoints" / stage_id
        log_path = stage_dir / "train_log.csv"
        rows = csv_rows(log_path)
        updates = [int(row["update"]) for row in rows]
        finite = all(
            math.isfinite(float(row[key]))
            for row in rows
            for key in ("mse_scaled", "gradient_norm", "learning_rate", "elapsed_s", "amp_scale")
        )
        expected_updates = [1, *range(100, 5001, 100)]
        checkpoint_records = stage["checkpoints"]
        checkpoint_ok = len(checkpoint_records) == 10
        for entry in checkpoint_records:
            path = run_dir / entry["path"]
            checkpoint_ok &= path.is_file() and sha256(path) == entry["sha256"]
        final_hash = stage["final_checkpoint_sha256"]
        checkpoint_ok &= (
            stage.get("status") == "complete"
            and stage.get("completed_updates") == 5000
            and checkpoint_records[-1]["update"] == 5000
            and final_hash == run["final_checkpoint_hashes"].get(stage_id)
        )
        stage_results[stage_id] = {
            "passed": bool(checkpoint_ok and updates == expected_updates and finite),
            "updates": len(updates), "final_update": updates[-1] if updates else None,
            "checkpoint_count": len(checkpoint_records), "elapsed_s": stage.get("elapsed_s"),
            "peak_allocated_bytes": stage.get("peak_memory_allocated_bytes"),
            "finite_training_diagnostics": finite,
        }
    record("ten_training_stages", len(stage_results) == 10 and all(v["passed"] for v in stage_results.values()),
           stage_results)

    eval_dir = run_dir / run["evaluation_directory"]
    eval_manifest_path = eval_dir / "evaluation_manifest.json"
    evaluation = read_json(eval_manifest_path)
    evaluation_hash = sha256(eval_manifest_path)
    record("evaluation_manifest_hash_and_status",
           evaluation_hash == run["evaluation_manifest_sha256"]
           and evaluation.get("status") == "complete_exploratory_noisy_target_consistency",
           {"expected": run["evaluation_manifest_sha256"], "actual": evaluation_hash,
            "status": evaluation.get("status")})

    table_specs = {
        "development_per_anchor_metrics.csv": ("per_anchor_metrics_sha256", 192),
        "development_group_summary.csv": ("group_summary_sha256", 48),
        "development_method_summary.csv": ("method_summary_sha256", 12),
    }
    table_results = {}
    for filename, (hash_key, expected_rows) in table_specs.items():
        path = eval_dir / filename
        rows = csv_rows(path)
        values_finite = True
        for row in rows:
            for value in row.values():
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                values_finite &= math.isfinite(number)
        table_results[filename] = {
            "passed": len(rows) == expected_rows and sha256(path) == evaluation[hash_key] and values_finite,
            "rows": len(rows), "expected_rows": expected_rows, "finite": values_finite,
        }
        if filename == "development_per_anchor_metrics.csv":
            keys = [(r["candidate_id"], r["date_utc"], r["band"], r["method_id"]) for r in rows]
            table_results[filename]["unique_anchor_method_rows"] = len(keys) == len(set(keys))
            table_results[filename]["passed"] &= table_results[filename]["unique_anchor_method_rows"]
    record("evaluation_csv_hashes_counts_and_finite_values",
           all(v["passed"] for v in table_results.values()), table_results)

    figures_ok = True
    for figure in evaluation["figures"]:
        path = eval_dir / figure["path"]
        figures_ok &= path.is_file() and sha256(path) == figure["sha256"]
    record("original_qualitative_figure_hashes", len(evaluation["figures"]) == 8 and figures_ok,
           {"count": len(evaluation["figures"]), "hashes_match": bool(figures_ok)})

    flags = {
        "run_project_test_accessed": run["scope_flags"].get("project_test_accessed"),
        "run_l6_evaluation_accessed": run["scope_flags"].get("l6_evaluation_accessed"),
        "run_stress_accessed": run["scope_flags"].get("stress_accessed"),
        "evaluation_scope_flags": evaluation.get("scope_flags"),
        "untouched_confirmation_or_test": evaluation.get("untouched_confirmation_or_test"),
        "clean_reference_claim": evaluation.get("metrics_are_clean_reference_recovery"),
    }
    flags_ok = (
        all(value is False for key, value in flags.items() if key != "evaluation_scope_flags")
        and all(value is False for value in flags["evaluation_scope_flags"].values())
    )
    record("scope_and_claim_boundaries", flags_ok, flags)

    passed = all(item["passed"] for item in checks)
    report = {
        "title_zh": "Phase L5 v1z训练与探索评价独立完整性核验",
        "status": "passed" if passed else "failed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_directory": RUN_REL.as_posix(),
        "audit_script_sha256": sha256(Path(__file__).resolve()),
        "training_stage_count": len(stage_results),
        "checkpoint_count": sum(v["checkpoint_count"] for v in stage_results.values()),
        "evaluation_row_counts": {name: value["rows"] for name, value in table_results.items()},
        "checks": checks,
        "interpretation_zh": "此核验只验证既有哈希、日志、冻结checkpoint及探索性noisy-pseudo-target结果的完整性；不构成clean SAR恢复、独立泛化或阶段晋级证据。",
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"L5独立完整性核验：{'通过' if passed else '失败'}；10个stage、{report['checkpoint_count']}个checkpoint；结果：{output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
