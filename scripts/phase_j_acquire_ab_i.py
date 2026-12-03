"""Acquire A/B references and independent I inputs only after a Q-stage pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from phase_j_acquire_q import _array_sha256, _atomic_json, _sha256_file, mask_summary, read_verified_group_cache, safe_group_key, write_group_cache
from phase_j_cog import read_cog_window
from phase_j_public_data import PublicCOGDownloader, TransferBudget


def acquire_ab_i(
    *,
    freeze_path: str | Path,
    q_analysis_path: str | Path,
    rules_path: str | Path,
    protocol_path: str | Path,
    run_dir: str | Path,
    downloader: PublicCOGDownloader | None = None,
    archive_name: str = "ab_i_windows.npz",
    manifest_name: str = "ab_i_ingest_manifest.json",
    checkpoint_name: str = "ab_i_acquisition_checkpoint.json",
    cache_prefix: str = "ab_i_cache_",
) -> dict[str, Any]:
    freeze_path, q_analysis_path, rules_path, protocol_path = map(Path, (freeze_path, q_analysis_path, rules_path, protocol_path))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    q_analysis = json.loads(q_analysis_path.read_text(encoding="utf-8"))
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    freeze_sha = _sha256_file(freeze_path)
    if q_analysis.get("freeze_sha256") != freeze_sha or q_analysis.get("rules_sha256") != _sha256_file(rules_path):
        raise ValueError("Q-stage decision does not match the frozen dates or Q-analysis rules")
    if rules.get("protocol_id") != q_analysis.get("protocol_id"):
        raise ValueError("Q-stage decision protocol id differs from the rules file")
    q_status = {str(row["label"]): str(row.get("q_stage_status")) for row in q_analysis.get("groups", [])}
    selected_groups = [group for group in freeze["groups"] if q_status.get(str(group["label"])) == "Q_STAGE_PASS"]
    if not selected_groups:
        return {
            "status": "NO_Q_STAGE_PASS_GROUPS",
            "freeze_sha256": freeze_sha,
            "groups_read": [],
            "message": "未通过 Q 阶段的组未读取 A/B/I 栅格。",
        }
    transfer = protocol["transfer"]
    start = datetime.fromisoformat(protocol["frozen_at_utc"].replace("Z", "+00:00"))
    seconds_left = start.timestamp() + float(transfer["overall_deadline_seconds"]) - time.time()
    if seconds_left <= 0:
        raise TimeoutError("overall Phase J wall-clock deadline has elapsed")
    if downloader is None:
        budget = TransferBudget(int(protocol["budget"]["response_body_bytes"]), state_path=run_dir / "transfer_budget.json")
        downloader = PublicCOGDownloader(
            budget=budget,
            access_log_path=run_dir / "access_log.jsonl",
            chunk_size=int(transfer["range_chunk_bytes"]),
            connect_timeout_seconds=float(transfer["connect_timeout_seconds"]),
            read_timeout_seconds=float(transfer["read_timeout_seconds"]),
            deadline_monotonic=time.monotonic() + seconds_left,
        )

    checkpoint_path = run_dir / checkpoint_name
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("freeze_sha256") != freeze_sha:
            raise ValueError("A/B/I checkpoint belongs to another frozen group/date manifest")
        groups_state = checkpoint.get("groups", {})
        last_error = checkpoint.get("last_error")
    else:
        groups_state, last_error = {}, None
    final_groups: dict[str, dict[str, Any]] = {}

    for group in selected_groups:
        label = safe_group_key(str(group["label"]))
        members = [member for role in ("A", "B", "I") for member in group["role_assignment"]["members"][role]]
        expected_ids = [str(member["item_id"]) for member in members]
        cache_path = run_dir / f"{cache_prefix}{label}.npz"
        prior = groups_state.get(label)
        vv_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        member_ids: list[str] = []
        records: list[dict[str, Any]] = []
        if prior:
            cached = read_verified_group_cache(cache_path, prior, expected_freeze_sha256=freeze_sha)
            vv_rows = [row.copy() for row in cached["vv"]]
            mask_rows = [row.copy() for row in cached["mask"]]
            member_ids = cached["member_ids"].astype(str).tolist()
            records = [dict(row) for row in prior.get("member_records", [])]

        for member in members:
            member_id = str(member["item_id"])
            if member_id in member_ids:
                continue
            start_bytes = downloader.budget.received_bytes
            shape = (int(group["pixel_window"]["height"]), int(group["pixel_window"]["width"]))
            error = last_error if isinstance(last_error, dict) and last_error.get("group") == label and last_error.get("item_id") == member_id else None
            if error is not None:
                record = {**error, "resume_action": "not retried; frozen max_retries is zero"}
                vv = np.full(shape, np.nan, dtype=np.float32)
                mask = np.zeros(shape, dtype=np.uint8)
            else:
                try:
                    window = group["pixel_window"]
                    kwargs = {"row_off": int(window["row_off"]), "col_off": int(window["col_off"]), "height": int(window["height"]), "width": int(window["width"])}
                    mask = read_cog_window(downloader, str(member["mask_href"]), **kwargs).astype(np.uint8, copy=False)
                    summary = mask_summary(mask)
                    if summary["valid_count"] == 0:
                        vv = np.full(mask.shape, np.nan, dtype=np.float32)
                        vv_info = {"read": False, "reason": "MASK has no pixels with code 1"}
                    else:
                        vv = read_cog_window(downloader, str(member["vv_href"]), **kwargs).astype(np.float32, copy=False)
                        vv_info = {"read": True}
                    if vv.shape != mask.shape or vv.shape != shape:
                        raise ValueError("A/B/I VV and MASK windows differ from the frozen 256x256 footprint")
                    record = {
                        "date": member["date"], "item_id": member_id, "role": member["role"],
                        "status": "INVALID_MASK" if summary["valid_count"] == 0 else "ACQUIRED", "mask": summary,
                        "mask_sha256": _array_sha256(mask), "vv_sha256": _array_sha256(vv),
                        "vv_finite_fraction": float(np.isfinite(vv).mean()), "vv": vv_info,
                    }
                except Exception as exc:
                    record = {
                        "date": member["date"], "item_id": member_id, "role": member["role"],
                        "status": "READ_FAILED", "error": f"{type(exc).__name__}: {exc}",
                    }
                    last_error = {"group": label, **record}
                    vv = np.full(shape, np.nan, dtype=np.float32)
                    mask = np.zeros(shape, dtype=np.uint8)
            record["response_body_bytes"] = int(downloader.budget.received_bytes - start_bytes)
            vv_rows.append(np.asarray(vv, dtype=np.float32).copy())
            mask_rows.append(np.asarray(mask, dtype=np.uint8).copy())
            member_ids.append(member_id)
            records.append(record)
            entry = write_group_cache(
                cache_path,
                freeze_sha256=freeze_sha,
                group_label=label,
                vv=np.stack(vv_rows), mask=np.stack(mask_rows),
                member_ids=member_ids, expected_member_ids=expected_ids,
                member_records=records,
            )
            groups_state[label] = entry
            checkpoint_row = {
                "schema_version": "1.0", "freeze_sha256": freeze_sha,
                "q_analysis_sha256": _sha256_file(q_analysis_path), "groups": groups_state,
                "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            if last_error is not None:
                checkpoint_row["last_error"] = last_error
            _atomic_json(checkpoint_path, checkpoint_row)

        entry = groups_state.get(label)
        cached = read_verified_group_cache(cache_path, entry, expected_freeze_sha256=freeze_sha)
        final_groups[label] = {
            "complete": bool(entry.get("complete")) and member_ids == expected_ids,
            "vv": cached["vv"], "mask": cached["mask"],
            "member_ids": member_ids, "member_records": records,
            "role_by_member": {str(row["item_id"]): row["role"] for row in members},
        }

    arrays: dict[str, np.ndarray] = {}
    manifest_groups = []
    for group in selected_groups:
        label = safe_group_key(str(group["label"]))
        value = final_groups[label]
        suffix = "" if value["complete"] else "_partial"
        arrays[f"{label}_vv{suffix}"] = value["vv"]
        arrays[f"{label}_mask{suffix}"] = value["mask"]
        arrays[f"{label}_member_ids{suffix}"] = np.asarray(value["member_ids"], dtype="U128")
        arrays[f"{label}_roles{suffix}"] = np.asarray([value["role_by_member"][member_id] for member_id in value["member_ids"]], dtype="U1")
        manifest_groups.append({
            "label": label, "status": "AB_I_WINDOWS_COMPLETE" if value["complete"] else "INCOMPLETE",
            "member_ids": value["member_ids"], "member_records": value["member_records"],
            "shape": list(value["vv"].shape), "vv_sha256": _array_sha256(value["vv"]),
            "mask_sha256": _array_sha256(value["mask"]),
        })
    archive_path = run_dir / archive_name
    if archive_path.exists():
        raise FileExistsError(f"refusing to overwrite A/B/I archive: {archive_path}")
    temp = archive_path.with_name(archive_path.name + ".tmp")
    with temp.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(archive_path)
    with np.load(archive_path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(arrays):
            raise RuntimeError("A/B/I archive key verification failed")
        for key, expected in arrays.items():
            if _array_sha256(archive[key]) != _array_sha256(expected):
                raise RuntimeError(f"A/B/I archive array verification failed for {key}")
    incomplete_count = sum(row["status"] == "INCOMPLETE" for row in manifest_groups)
    manifest = {
        "schema_version": "1.0", "status": "AB_I_ACQUIRED" if incomplete_count == 0 else "AB_I_ACQUIRED_WITH_INCOMPLETE_GROUPS",
        "scope": "only Q_STAGE_PASS groups; A/B references and independent I inputs",
        "freeze_sha256": freeze_sha, "q_analysis_sha256": _sha256_file(q_analysis_path),
        "archive_path": archive_path.name, "archive_sha256": _sha256_file(archive_path),
        "archive_keys": sorted(arrays), "transfer_response_body_bytes": downloader.budget.received_bytes,
        "groups_complete": len(manifest_groups) - incomplete_count, "groups_incomplete": incomplete_count,
        "groups": manifest_groups, "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    _atomic_json(run_dir / manifest_name, manifest)
    for group in selected_groups:
        (run_dir / f"{cache_prefix}{safe_group_key(str(group['label']))}.npz").unlink(missing_ok=True)
    checkpoint_path.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="仅为 Q_STAGE_PASS 组获取独立 A/B/I 窗口")
    parser.add_argument("--freeze", required=True)
    parser.add_argument("--q-analysis", required=True)
    parser.add_argument("--rules", default="protocols/mmcanet_phase_j/j3_q_stability_analysis_v1_20261203.json")
    parser.add_argument("--protocol", default="protocols/mmcanet_phase_j/j1_public_acquisition_v1_20261203.json")
    parser.add_argument("--run-dir", default="experiments/phase_j_real_sar_reference_pilot_20261203")
    parser.add_argument("--archive-name", required=True)
    parser.add_argument("--manifest-name", required=True)
    parser.add_argument("--checkpoint-name", required=True)
    parser.add_argument("--cache-prefix", required=True)
    args = parser.parse_args()
    result = acquire_ab_i(
        freeze_path=args.freeze, q_analysis_path=args.q_analysis, rules_path=args.rules,
        protocol_path=args.protocol, run_dir=args.run_dir, archive_name=args.archive_name,
        manifest_name=args.manifest_name, checkpoint_name=args.checkpoint_name, cache_prefix=args.cache_prefix,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
