"""从冻结逐组 CSV 重新计算 JR6 分层 bootstrap，不读取 Screen 输入影像。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from phase_jr6_screen import SCREEN_PROTOCOL_PATH, _load_screen_protocol, _sha256_file, summarize_screen_decision

DEFAULT_INPUT = ROOT / "experiments/phase_jr_te1_replication_20261204_v1/screen_evaluation_v1/jr6_screen_per_group_metrics.csv"
DEFAULT_OUTPUT = ROOT / "experiments/phase_jr6_screen_reanalysis_20261209_v1/jr6_screen_stratified_reanalysis.json"


def _empty_to_none(row: dict[str, str]) -> dict[str, Any]:
    return {key: (None if value == "" else value) for key, value in row.items()}


def reanalyze(input_csv: Path) -> dict[str, Any]:
    protocol, _amendment = _load_screen_protocol()
    with Path(input_csv).open(newline="", encoding="utf-8") as stream:
        rows = [_empty_to_none(row) for row in csv.DictReader(stream)]
    expected = 2 * 3 * 512 * 4 * 2 + 2 * 3 * 512 * 2
    if len(rows) != expected:
        raise ValueError(f"JR6 frozen Screen CSV row count {len(rows)} does not match {expected}")
    result = summarize_screen_decision(rows, protocol)
    result.update({
        "schema_version": "1.0",
        "reanalysis_id": "JR6-SCREEN-STRATIFIED-REANALYSIS-20261209-V1",
        "source_csv": str(Path(input_csv).relative_to(ROOT)),
        "source_csv_sha256": _sha256_file(Path(input_csv)),
        "source_screen_manifest_sha256": _sha256_file(Path(input_csv).parent / "jr6_screen_manifest.json"),
        "source_frozen_decision_sha256": _sha256_file(Path(input_csv).parent / "jr6_screen_decision.json"),
        "screen_protocol_sha256": _sha256_file(SCREEN_PROTOCOL_PATH),
        "method": "paired scene-group bootstrap, resampling separately within screen_role strata and preserving each role's frozen group count",
        "original_screen_rerun": False,
        "screen_payload_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not args.input.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JR6 reanalysis input must be inside the repository")
    result = reanalyze(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "reanalysis_id": result["reanalysis_id"],
        "screen_protocol_sha256": result["screen_protocol_sha256"],
        "source_csv_sha256": result["source_csv_sha256"],
        "source_screen_manifest_sha256": result["source_screen_manifest_sha256"],
        "source_frozen_decision_sha256": result["source_frozen_decision_sha256"],
        "source_code_sha256": _sha256_file(Path(__file__)),
        "result_sha256": _sha256_file(args.output),
        "screen_payload_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
    }
    args.output.with_name("reanalysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
