"""Create a metadata-only Q/A/B/I freeze from a completed Phase J catalog."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from phase_j_catalog import freeze_candidate_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结 Phase J STAC 候选序列的日期、角色和 Q 窗口")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan_path, catalog_path, output_path = Path(args.plan), Path(args.catalog), Path(args.output)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite freeze: {output_path}")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    plan_sha256 = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    if catalog.get("plan_sha256") != plan_sha256:
        raise ValueError("catalog search was not produced from this exact frozen query plan")
    frozen = freeze_candidate_catalog(plan, catalog, plan_sha256=plan_sha256, catalog_sha256=catalog_sha256)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_name(output_path.name + ".tmp")
    temp.write_text(json.dumps(frozen, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(output_path)
    print(json.dumps({
        "output": str(output_path),
        "groups": frozen["candidate_targets"]["metadata_candidates_frozen"],
        "development": frozen["candidate_targets"]["development_candidates"],
        "evaluation": frozen["candidate_targets"]["evaluation_candidates"],
        "groups_summary": [
            {"label": row["label"], "role": row["role"], "q_count": row["role_assignment"]["counts"]["Q"], "date_span_days": row["date_span_days"]}
            for row in frozen["groups"]
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
