"""Post-run analysis of the single already-generated Task A screen CSV."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from experiments.phase_g_sar_jdsr_20261201.runner import write_json_new
from experiments.phase_g_sar_jdsr_20261201.statistics import paired_group_bootstrap


SECONDARY_PAIRS = (
    ("M3_multiscale", "EDSR_joint"),
    ("M3_multiscale", "M2_single_path"),
    ("M3_multiscale", "SwinIR_joint"),
    ("M3_multiscale", "DN_then_SR"),
    ("M3_multiscale", "SR_then_DN"),
    ("M3_multiscale", "lee_bicubic"),
    ("M3_multiscale", "bicubic"),
    ("EDSR_joint", "DN_then_SR"),
    ("EDSR_joint", "SR_then_DN"),
)


def compare_screen_pairs(
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_group_ids: Sequence[int],
    pairs: Sequence[tuple[str, str]] = SECONDARY_PAIRS,
    looks: Sequence[int] = (4, 1),
    seed: int = 20261201,
    resamples: int = 10000,
) -> list[dict[str, Any]]:
    """Compare fixed methods on screen rows only; no prediction is generated."""
    rows = list(rows)
    expected = tuple(int(group_id) for group_id in expected_group_ids)
    if not expected or len(set(expected)) != len(expected):
        raise ValueError("expected_group_ids must be non-empty and unique")
    if any(row.get("role") != "screen" for row in rows):
        raise ValueError("screen analysis accepts rows with role=screen only")
    if not pairs or not looks:
        raise ValueError("pairs and looks must not be empty")

    required_methods = {method for pair in pairs for method in pair}
    for looks_value in looks:
        for method in required_methods:
            method_rows = [
                row for row in rows
                if int(row["looks"]) == looks_value and row.get("method") == method
            ]
            group_ids = [int(row["group_id"]) for row in method_rows]
            if len(group_ids) != len(set(group_ids)):
                raise ValueError(f"duplicate screen row for {method} at L={looks_value}")
            if set(group_ids) != set(expected):
                raise ValueError(f"group set for {method} does not match expected screen groups")

    results: list[dict[str, Any]] = []
    for looks_value in looks:
        for method_a, method_b in pairs:
            result = paired_group_bootstrap(
                rows,
                method_a=method_a,
                method_b=method_b,
                metric="psnr_db",
                looks=looks_value,
                expected_group_ids=expected,
                seed=seed,
                resamples=resamples,
            )
            results.append(result)
    return results


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(candidate_run: str | Path, protocol_path: str | Path, output_dir: str | Path) -> Path:
    run_dir = Path(candidate_run)
    protocol_file = Path(protocol_path)
    destination = Path(output_dir)
    metrics_path = run_dir / "screen_per_group_metrics.csv"
    manifest_path = run_dir / "candidate_run_manifest.json"
    lock_path = run_dir / "screen_open_lock.json"
    for required in (metrics_path, manifest_path, lock_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if manifest.get("screen_open_count") != 1 or lock.get("screen_open_count") != 1:
        raise ValueError("secondary analysis requires exactly one completed screen")
    if manifest.get("screen_predictions_generated") is not True or manifest.get("screen_metrics_accessed") is not True:
        raise ValueError("screen metrics must be fully generated in the original run")
    if _sha256(protocol_file) != manifest.get("candidate_protocol_sha256"):
        raise ValueError("candidate protocol SHA-256 does not match the completed run")
    for flag in ("test_set_accessed", "test_set_used", "confirmation_payload_accessed", "confirmation_payload_used"):
        if manifest.get(flag) is not False:
            raise ValueError(f"protected flag must remain false: {flag}")
    with metrics_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            {
                **row,
                "group_id": int(row["group_id"]),
                "looks": int(row["looks"]),
                "psnr_db": float(row["psnr_db"]),
            }
            for row in csv.DictReader(stream)
        ]
    expected_group_ids = tuple(int(group_id) for group_id in lock["group_ids"])
    locked_methods = set(lock.get("methods", ()))
    required_methods = {method for pair in SECONDARY_PAIRS for method in pair}
    if not required_methods.issubset(locked_methods):
        raise ValueError("screen lock is missing methods required by the secondary analysis")
    results = compare_screen_pairs(rows, expected_group_ids=expected_group_ids)
    destination.mkdir(parents=True, exist_ok=False)

    csv_path = destination / "screen_secondary_comparisons.csv"
    fieldnames = [
        "looks", "method_a", "method_b", "groups", "mean_difference", "median_difference",
        "sample_std_difference", "positive_fraction", "ci95_lower", "ci95_upper",
        "bootstrap_seed", "bootstrap_resamples",
    ]
    with csv_path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in results)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    write_json_new(
        destination / "screen_secondary_comparisons.json",
        {
            "schema_version": 1,
            "role": "secondary_analysis_of_existing_screen_csv",
            "screen_inference_repeated": False,
            "screen_open_count": manifest["screen_open_count"],
            "groups": list(expected_group_ids),
            "looks": [4, 1],
            "comparisons": results,
            "thresholds_applied": False,
            "use_for_checkpoint_selection": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "confirmation_payload_accessed": False,
            "confirmation_payload_used": False,
            "candidate_run_manifest_sha256": _sha256(manifest_path),
            "screen_metrics_sha256": _sha256(metrics_path),
            "screen_open_lock_sha256": _sha256(lock_path),
            "candidate_protocol_sha256": _sha256(protocol_file),
            "bootstrap_seed": protocol["screen"]["primary_gate"]["seed"],
            "bootstrap_resamples": protocol["screen"]["primary_gate"]["resamples"],
            "code_sha256": _sha256(Path(__file__).resolve()),
        },
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="分析既有的一次 Task A screen 指标，不重复推理")
    parser.add_argument("--candidate-run", required=True, help="已经完成的 candidate run")
    parser.add_argument("--protocol", required=True, help="冻结的候选 screen 协议")
    parser.add_argument("--output-dir", required=True, help="全新次要分析输出目录")
    args = parser.parse_args()
    output = analyze(args.candidate_run, args.protocol, args.output_dir)
    print(f"已完成一次 screen 的次要配对分析：{output}")


if __name__ == "__main__":
    main()
