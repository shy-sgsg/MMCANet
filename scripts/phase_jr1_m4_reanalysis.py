"""从已冻结 JR1 CSV 重建 M4 状态率，不读取或重跑场景载荷。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "experiments/phase_jr_core_m0_m1_m2_m4_20261204_v2/jr1_core_metrics.csv"
DEFAULT_OUTPUT = ROOT / "experiments/phase_jr_core_m4_sensitivity_reanalysis_20261209_v1/jr1_m4_roi_sensitivity_reanalysis.json"
PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr1_m4_sensitivity_reanalysis_v1_20261209.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_one_sided_95(successes: int, trials: int) -> dict[str, Any]:
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("invalid binomial count")
    alpha = 0.05
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1.0 - alpha, successes + 1, trials - successes))
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": float(successes / trials),
        "one_sided_95_lower": lower,
        "one_sided_95_upper": upper,
    }


def _status_rate(rows: list[dict[str, str]], desired: str) -> dict[str, Any]:
    return exact_one_sided_95(sum(row["m4_status"] == desired for row in rows), len(rows))


def summarize_csv(input_path: Path) -> dict[str, Any]:
    with Path(input_path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("JR1 M4 source CSV is empty")
    stable: dict[str, Any] = {}
    step20: dict[str, Any] = {}
    for look in sorted({int(row["looks"]) for row in rows}):
        stable_rows = [row for row in rows if row["condition"] == "primary_null_holdout" and int(row["looks"]) == look]
        step_rows = [row for row in rows if row["condition"] == "primary_step20_holdout" and int(row["looks"]) == look]
        stable[str(look)] = {"pass": _status_rate(stable_rows, "PASS"), "fail": _status_rate(stable_rows, "FAIL"), "uncertain_count": sum(row["m4_status"] == "UNCERTAIN" for row in stable_rows)}
        step20[str(look)] = {"fail": _status_rate(step_rows, "FAIL"), "pass": _status_rate(step_rows, "PASS"), "uncertain_count": sum(row["m4_status"] == "UNCERTAIN" for row in step_rows)}
    stress: dict[str, Any] = {}
    for condition in sorted({row["condition"] for row in rows if row["subset"] == "stress"}):
        selected = [row for row in rows if row["subset"] == "stress" and row["condition"] == condition]
        stress[condition] = {
            "all_looks": {"fail": _status_rate(selected, "FAIL"), "pass": _status_rate(selected, "PASS"), "uncertain_count": sum(row["m4_status"] == "UNCERTAIN" for row in selected)},
            "by_look": {},
        }
        for look in sorted({int(row["looks"]) for row in selected}):
            look_rows = [row for row in selected if int(row["looks"]) == look]
            stress[condition]["by_look"][str(look)] = {"fail": _status_rate(look_rows, "FAIL"), "pass": _status_rate(look_rows, "PASS"), "uncertain_count": sum(row["m4_status"] == "UNCERTAIN" for row in look_rows)}
    return {
        "schema_version": "1.0",
        "status": "INCOMPLETE_SPATIAL_GROUND_TRUTH_UNAVAILABLE",
        "source_row_count": len(rows),
        "stable_null_holdout_by_looks": stable,
        "step20_holdout_by_looks": step20,
        "stress_by_condition": stress,
        "spatial_stable_roi_accuracy": None,
        "eligible_stable_roi_coverage": None,
        "m4_qualification_complete": False,
        "interpretation": "本次仅从已保存的场景级 M4 状态重建精确二项区间。CSV 没有逐场景 ROI 真值标签或空间覆盖清单，不能计算稳定区域识别准确率与有效稳定区域覆盖率，也不能据此宣布 M4 合格。",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = summarize_csv(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["source_csv"] = str(args.input.relative_to(ROOT))
    result["source_csv_sha256"] = sha256_file(args.input)
    result["source_protocol"] = "protocols/mmcanet_phase_j/jr1_core_m0_m1_m2_m4_v2_20261204.json"
    result["source_protocol_sha256"] = sha256_file(ROOT / result["source_protocol"])
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "protocol_id": json.loads(PROTOCOL.read_text(encoding="utf-8"))["protocol_id"],
        "protocol_sha256": sha256_file(PROTOCOL),
        "source_csv_sha256": result["source_csv_sha256"],
        "source_code_sha256": sha256_file(Path(__file__)),
        "result_sha256": sha256_file(args.output),
        "status": result["status"],
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }
    manifest_path = args.output.parent / "reanalysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
