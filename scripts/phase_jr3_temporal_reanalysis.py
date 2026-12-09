"""按 JR3 各方法实际估计量对已有 CSV 作补充重分析。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from phase_jr3_temporal_correlation import all_pair_correlation_target

DEFAULT_INPUT = ROOT / "experiments/phase_jr3_temporal_correlation_20261204_v1/jr3_temporal_correlation_metrics.csv"
DEFAULT_OUTPUT = ROOT / "experiments/phase_jr3_temporal_correlation_reanalysis_20261209_v1"
PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr3_temporal_estimand_reanalysis_v1_20261209.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def corrected_row(row: dict[str, Any]) -> dict[str, Any]:
    method = str(row["method"])
    rho = float(row["true_rho"])
    time_count = int(row["time_count"])
    estimated = float(row["estimated_rho"])
    target = rho if method == "C3" else all_pair_correlation_target(rho, time_count)
    if method not in {"C0", "C1", "C2", "C3"}:
        raise ValueError(f"unknown JR3 method: {method}")
    return {
        **row,
        "corrected_target": target,
        "corrected_error": estimated - target,
        "target_definition": "lag_one_rho" if method == "C3" else "all_temporal_pairs_mean_rho_bar",
    }


def reanalyze(input_csv: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with Path(input_csv).open(newline="", encoding="utf-8") as stream:
        rows = [corrected_row(row) for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError("JR3 metrics CSV is empty")
    by_method_condition: dict[tuple[str, str], list[float]] = defaultdict(list)
    primary: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        error = float(row["corrected_error"])
        by_method_condition[(str(row["method"]), str(row["scene_change"]))].append(error)
        if row["scene_change"] == "stable" and float(row["texture_cv_configured"]) == 0.0:
            primary[str(row["method"])].append(error)
    summary = {
        "schema_version": "1.0",
        "status": "SUPPLEMENTARY_ESTIMAND_CORRECTION",
        "row_count": len(rows),
        "stable_texture_cv0_by_method": {
            method: {"rows": len(values), "mean_bias": float(np.mean(values)), "rmse": float(np.sqrt(np.mean(np.square(values))))}
            for method, values in sorted(primary.items())
        },
        "all_texture_by_scene_change": {
            f"{method}:{condition}": {
                "rows": len(values),
                "mean_bias": float(np.mean(values)),
                "rmse": float(np.sqrt(np.mean(np.square(values)))),
            }
            for (method, condition), values in sorted(by_method_condition.items())
        },
        "estimand": "mean_pairwise_correlation averages every temporal pair; for C0/C1/C2 use rho_bar_T=sum((T-k)rho^k)/[T(T-1)/2]. C3 estimates adjacent lag-one correlation and uses rho.",
        "real_data_accessed": False,
        "screen_payload_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(args.output_root)
    rows, summary = reanalyze(args.input)
    args.output_root.mkdir(parents=True, exist_ok=False)
    summary.update({"source_csv": str(args.input.relative_to(ROOT)), "source_csv_sha256": sha256_file(args.input)})
    summary["reanalysis_protocol_sha256"] = sha256_file(PROTOCOL)
    with (args.output_root / "jr3_temporal_correlation_reanalysis.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = args.output_root / "jr3_temporal_correlation_reanalysis.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    manifest = {
        "protocol_id": json.loads(PROTOCOL.read_text(encoding="utf-8"))["protocol_id"],
        "protocol_sha256": sha256_file(PROTOCOL),
        "parent_protocol_sha256": sha256_file(ROOT / "protocols/mmcanet_phase_j/jr3_temporal_correlation_v1_20261204.json"),
        "source_csv_sha256": summary["source_csv_sha256"],
        "source_code_sha256": sha256_file(Path(__file__)),
        "result_csv_sha256": sha256_file(args.output_root / "jr3_temporal_correlation_reanalysis.csv"),
        "result_json_sha256": sha256_file(summary_path),
        "real_data_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }
    (args.output_root / "reanalysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
