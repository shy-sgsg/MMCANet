"""Acquire only frozen Q-role VV/MASK windows for Phase J."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from phase_j_cog import read_cog_window
from phase_j_public_data import PublicCOGDownloader, TransferBudget


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _atomic_json(path: str | Path, value: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with temp.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)


def _atomic_npz(path: str | Path, **arrays: np.ndarray) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    with temp.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, target)


def mask_summary(mask: np.ndarray) -> dict[str, Any]:
    values, counts = np.unique(np.asarray(mask), return_counts=True)
    codes = {str(int(value)): int(count) for value, count in zip(values, counts)}
    valid_count = int(np.count_nonzero(np.asarray(mask) == 1))
    return {
        "valid_count": valid_count,
        "valid_fraction": valid_count / int(np.asarray(mask).size),
        "codes": codes,
    }


def safe_group_key(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", str(value)):
        raise ValueError("group label is not a safe flat filename key")
    return str(value)


def write_group_cache(
    cache_path: str | Path,
    *,
    freeze_sha256: str,
    group_label: str,
    vv: np.ndarray,
    mask: np.ndarray,
    member_ids: list[str],
    expected_member_ids: list[str] | None = None,
    member_records: list[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    safe_group_key(group_label)
    vv = np.asarray(vv, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.uint8)
    if vv.ndim != 3 or vv.shape != mask.shape or vv.shape[0] != len(member_ids):
        raise ValueError("cache arrays must have matching [date, height, width] shapes")
    if len(set(member_ids)) != len(member_ids):
        raise ValueError("cache member ids must be unique")
    if member_records is not None and len(member_records) != len(member_ids):
        raise ValueError("cache member record count must match its array count")
    expected = list(expected_member_ids) if expected_member_ids is not None else list(member_ids)
    if len(set(expected)) != len(expected) or any(member not in expected for member in member_ids):
        raise ValueError("cache members must be a unique subset of expected members")
    records_json = json.dumps(list(member_records or []), ensure_ascii=False, sort_keys=True)
    _atomic_npz(
        cache_path,
        vv=vv,
        mask=mask,
        member_ids=np.asarray(member_ids, dtype="U128"),
        freeze_sha256=np.asarray(freeze_sha256),
        group_label=np.asarray(group_label),
        member_records_json=np.asarray(records_json),
    )
    return {
        "path": Path(cache_path).name,
        "sha256": _sha256_file(cache_path),
        "freeze_sha256": freeze_sha256,
        "group_label": group_label,
        "member_ids": list(member_ids),
        "expected_member_ids": expected,
        "member_records": list(member_records or []),
        "complete": member_ids == expected
        and all(bool(np.any(row == 1)) for row in mask)
        and not any(
            str(record.get("status", "")).upper() in {"READ_FAILED", "INVALID_MASK"}
            for record in (member_records or [])
        ),
    }


def read_verified_group_cache(
    cache_path: str | Path,
    entry: Mapping[str, Any],
    *,
    expected_freeze_sha256: str,
) -> dict[str, np.ndarray]:
    if entry.get("freeze_sha256") != expected_freeze_sha256:
        raise ValueError("cache freeze SHA does not match the expected freeze")
    path = Path(cache_path)
    if not path.is_file() or _sha256_file(path) != entry.get("sha256"):
        raise ValueError("cache SHA verification failed")
    with np.load(path, allow_pickle=False) as archive:
        embedded_freeze = str(archive["freeze_sha256"].item())
        group_label = str(archive["group_label"].item())
        member_ids = archive["member_ids"].astype(str).tolist()
        vv = archive["vv"].copy()
        mask = archive["mask"].copy()
    if embedded_freeze != expected_freeze_sha256 or group_label != entry.get("group_label"):
        raise ValueError("cache embedded freeze or group label does not match its manifest")
    if member_ids != list(entry.get("member_ids", [])):
        raise ValueError("cache member ids do not match its manifest")
    if vv.dtype != np.float32 or mask.dtype != np.uint8 or vv.shape != mask.shape:
        raise ValueError("cache array dtype or shape is invalid")
    if vv.ndim != 3 or vv.shape[0] != len(member_ids):
        raise ValueError("cache arrays do not match the frozen member list")
    return {"vv": vv, "mask": mask, "member_ids": np.asarray(member_ids, dtype="U128")}


def _freeze_sha(path: Path) -> str:
    return _sha256_file(path)


def _probe_seed(
    *,
    run_dir: Path,
    group: Mapping[str, Any],
    member: Mapping[str, Any],
    freeze_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    if group["label"] != "Tanzania_natural":
        return None
    manifest_path = run_dir / "q_window_v2_probe.json"
    arrays_path = run_dir / "q_window_v2_probe.npz"
    if not manifest_path.is_file() or not arrays_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("freeze_sha256") != freeze_sha256
        or manifest.get("group") != group["label"]
        or manifest.get("item_id") != member["item_id"]
        or manifest.get("date") != member["date"]
        or manifest.get("status") != "Q_WINDOW_VALID"
        or manifest.get("valid_fraction") != 1.0
    ):
        return None
    with np.load(arrays_path, allow_pickle=False) as archive:
        vv = np.asarray(archive["tanzania_q0_vv"], dtype=np.float32).copy()
        mask = np.asarray(archive["tanzania_q0_mask"], dtype=np.uint8).copy()
    if _array_sha256(vv) != manifest.get("vv_sha256") or _array_sha256(mask) != manifest.get("mask_sha256"):
        raise ValueError("existing Q probe arrays fail their recorded SHA-256")
    if vv.shape != (256, 256) or mask.shape != vv.shape or mask_summary(mask)["valid_fraction"] != 1.0:
        raise ValueError("existing Q probe shape or mask validity is inconsistent")
    record = {
        "date": member["date"],
        "item_id": member["item_id"],
        "role": "Q",
        "source": "verified_prior_q_window_probe",
        "mask_sha256": _array_sha256(mask),
        "vv_sha256": _array_sha256(vv),
        "mask": mask_summary(mask),
        "vv_finite_fraction": float(np.isfinite(vv).mean()),
        "response_body_bytes": 0,
    }
    return vv, mask, record


def acquire_q_groups(
    *,
    freeze_path: str | Path,
    protocol_path: str | Path,
    run_dir: str | Path,
    downloader: PublicCOGDownloader | None = None,
    archive_name: str = "q_windows.npz",
    manifest_name: str = "q_ingest_manifest_v2.json",
    checkpoint_name: str = "q_acquisition_checkpoint.json",
    cache_prefix: str = "q_cache_",
) -> dict[str, Any]:
    freeze_path = Path(freeze_path)
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    freeze_sha256 = _freeze_sha(freeze_path)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    transfer = protocol["transfer"]
    deadline_text = protocol["frozen_at_utc"]
    start = datetime.fromisoformat(deadline_text.replace("Z", "+00:00"))
    deadline_utc = start.timestamp() + float(transfer["overall_deadline_seconds"])
    seconds_left = max(0.0, deadline_utc - time.time())
    if seconds_left <= 0:
        raise TimeoutError("overall Phase J wall-clock deadline has elapsed")
    if downloader is None:
        budget = TransferBudget(
            int(protocol["budget"]["response_body_bytes"]),
            state_path=run_dir / "transfer_budget.json",
        )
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
        if checkpoint.get("freeze_sha256") != freeze_sha256:
            raise ValueError("Q acquisition checkpoint belongs to a different data freeze")
        groups_state = checkpoint.get("groups", {})
    else:
        checkpoint = {}
        groups_state = {}
    last_error = checkpoint.get("last_error")

    final_groups: dict[str, dict[str, Any]] = {}
    for group in freeze["groups"]:
        label = safe_group_key(str(group["label"]))
        members = list(group["role_assignment"]["members"]["Q"])
        expected_ids = [str(member["item_id"]) for member in members]
        cache_path = run_dir / f"{cache_prefix}{label}.npz"
        prior = groups_state.get(label)
        vv_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        member_ids: list[str] = []
        records: list[dict[str, Any]] = []
        if prior:
            cached = read_verified_group_cache(cache_path, prior, expected_freeze_sha256=freeze_sha256)
            vv_rows = [row.copy() for row in cached["vv"]]
            mask_rows = [row.copy() for row in cached["mask"]]
            member_ids = cached["member_ids"].astype(str).tolist()
            records = [dict(record) for record in prior.get("member_records", [])]
        id_to_index = {member_id: index for index, member_id in enumerate(member_ids)}

        for member in members:
            member_id = str(member["item_id"])
            if member_id in id_to_index:
                continue
            probe = _probe_seed(
                run_dir=run_dir, group=group, member=member, freeze_sha256=freeze_sha256
            )
            start_bytes = downloader.budget.received_bytes
            prior_error_matches = (
                isinstance(last_error, dict)
                and last_error.get("group") == label
                and last_error.get("item_id") == member_id
            )
            if prior_error_matches:
                record = {
                    **last_error,
                    "date": member["date"],
                    "item_id": member_id,
                    "role": "Q",
                    "source": "public_deafrica_rtc_cog_window",
                    "status": "READ_FAILED",
                    "resume_action": "not retried; frozen max_retries is zero",
                }
                shape = (int(group["pixel_window"]["height"]), int(group["pixel_window"]["width"]))
                vv = np.full(shape, np.nan, dtype=np.float32)
                mask = np.zeros(shape, dtype=np.uint8)
            elif probe is not None:
                vv, mask, record = probe
            else:
                window = group["pixel_window"]
                args = {
                    "row_off": int(window["row_off"]),
                    "col_off": int(window["col_off"]),
                    "height": int(window["height"]),
                    "width": int(window["width"]),
                }
                try:
                    mask = read_cog_window(downloader, str(member["mask_href"]), **args).astype(np.uint8, copy=False)
                    summary = mask_summary(mask)
                    if summary["valid_count"] == 0:
                        vv = np.full(mask.shape, np.nan, dtype=np.float32)
                        vv_record = {"read": False, "reason": "MASK has no pixels with code 1"}
                    else:
                        vv = read_cog_window(downloader, str(member["vv_href"]), **args).astype(np.float32, copy=False)
                        vv_record = {"read": True}
                    if vv.shape != mask.shape:
                        raise ValueError("VV and MASK window shapes differ")
                    record = {
                        "date": member["date"],
                        "item_id": member_id,
                        "role": "Q",
                        "source": "public_deafrica_rtc_cog_window",
                        "status": "INVALID_MASK" if summary["valid_count"] == 0 else "ACQUIRED",
                        "mask_sha256": _array_sha256(mask),
                        "vv_sha256": _array_sha256(vv),
                        "mask": summary,
                        "vv_finite_fraction": float(np.isfinite(vv).mean()),
                        "vv": vv_record,
                    }
                except Exception as exc:
                    record = {
                        "date": member["date"],
                        "item_id": member_id,
                        "role": "Q",
                        "source": "public_deafrica_rtc_cog_window",
                        "status": "READ_FAILED",
                        "error": f"{type(exc).__name__}: {exc}",
                        "response_body_bytes": downloader.budget.received_bytes - start_bytes,
                    }
                    last_error = {"group": label, **record}
                    shape = (int(group["pixel_window"]["height"]), int(group["pixel_window"]["width"]))
                    vv = np.full(shape, np.nan, dtype=np.float32)
                    mask = np.zeros(shape, dtype=np.uint8)
            if vv.shape != (int(group["pixel_window"]["height"]), int(group["pixel_window"]["width"])):
                raise ValueError("acquired Q window shape differs from the frozen pixel window")
            if mask.shape != vv.shape:
                raise ValueError("acquired VV and MASK shapes differ")
            record["response_body_bytes"] = int(downloader.budget.received_bytes - start_bytes)
            vv_rows.append(np.asarray(vv, dtype=np.float32).copy())
            mask_rows.append(np.asarray(mask, dtype=np.uint8).copy())
            member_ids.append(member_id)
            records.append(record)
            entry = write_group_cache(
                cache_path,
                freeze_sha256=freeze_sha256,
                group_label=label,
                vv=np.stack(vv_rows),
                mask=np.stack(mask_rows),
                member_ids=member_ids,
                expected_member_ids=expected_ids,
                member_records=records,
            )
            groups_state[label] = entry
            checkpoint_update = {
                "schema_version": "1.0",
                "freeze_sha256": freeze_sha256,
                "groups": groups_state,
                "updated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
            if last_error is not None:
                checkpoint_update["last_error"] = last_error
            _atomic_json(checkpoint_path, checkpoint_update)

        entry = groups_state.get(label)
        if entry is None or not entry.get("complete") or member_ids != expected_ids:
            partial_arrays = read_verified_group_cache(
                cache_path, entry, expected_freeze_sha256=freeze_sha256
            ) if entry is not None else None
            final_groups[label] = {
                "complete": False,
                "member_ids": member_ids,
                "member_records": records,
                "vv": partial_arrays["vv"] if partial_arrays is not None else None,
                "mask": partial_arrays["mask"] if partial_arrays is not None else None,
            }
            continue
        cache_arrays = read_verified_group_cache(cache_path, entry, expected_freeze_sha256=freeze_sha256)
        final_groups[label] = {
            "complete": True,
            "vv": cache_arrays["vv"],
            "mask": cache_arrays["mask"],
            "member_ids": expected_ids,
            "member_records": records,
        }

    complete_labels = [label for label, value in final_groups.items() if value["complete"]]
    if not complete_labels:
        return {
            "status": "NO_COMPLETE_Q_GROUPS",
            "freeze_sha256": freeze_sha256,
            "groups": {label: {key: value for key, value in row.items() if key not in {"vv", "mask"}} for label, row in final_groups.items()},
        }

    arrays: dict[str, np.ndarray] = {}
    manifest_groups: list[dict[str, Any]] = []
    for group in freeze["groups"]:
        label = safe_group_key(str(group["label"]))
        value = final_groups[label]
        if not value["complete"]:
            if value["vv"] is not None:
                arrays[f"{label}_vv_partial"] = value["vv"]
                arrays[f"{label}_mask_partial"] = value["mask"]
                arrays[f"{label}_member_ids_partial"] = np.asarray(value["member_ids"], dtype="U128")
            manifest_groups.append({
                "label": label,
                "role": group["role"],
                "status": "INCOMPLETE",
                "member_ids": value["member_ids"],
                "member_records": value["member_records"],
                "partial_shape": list(value["vv"].shape) if value["vv"] is not None else None,
                "vv_partial_sha256": _array_sha256(value["vv"]) if value["vv"] is not None else None,
                "mask_partial_sha256": _array_sha256(value["mask"]) if value["mask"] is not None else None,
            })
            continue
        arrays[f"{label}_vv"] = value["vv"]
        arrays[f"{label}_mask"] = value["mask"]
        arrays[f"{label}_member_ids"] = np.asarray(value["member_ids"], dtype="U128")
        manifest_groups.append({
            "label": label,
            "role": group["role"],
            "status": "Q_WINDOWS_COMPLETE",
            "shape": list(value["vv"].shape),
            "member_ids": value["member_ids"],
            "member_records": value["member_records"],
            "vv_stack_sha256": _array_sha256(value["vv"]),
            "mask_stack_sha256": _array_sha256(value["mask"]),
            "common_mask_code_1_fraction": float(np.all(value["mask"] == 1, axis=0).mean()),
        })

    final_path = run_dir / archive_name
    if final_path.exists():
        raise FileExistsError("q_windows.npz already exists; refusing to overwrite verified output")
    _atomic_npz(final_path, **arrays)
    with np.load(final_path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(arrays):
            raise RuntimeError("final Q archive key verification failed")
        for key, expected in arrays.items():
            if _array_sha256(archive[key]) != _array_sha256(expected):
                raise RuntimeError(f"final Q archive array verification failed for {key}")
    manifest = {
        "schema_version": "1.0",
        "status": "Q_ROLE_WINDOWS_ACQUIRED",
        "scope": "frozen Q-role windows only; A/B/I raster pixels were not read",
        "freeze_path": freeze_path.name,
        "freeze_sha256": freeze_sha256,
        "protocol_id": protocol["protocol_id"],
        "archive_path": final_path.name,
        "archive_sha256": _sha256_file(final_path),
        "archive_keys": sorted(arrays),
        "transfer_response_body_bytes": downloader.budget.received_bytes,
        "groups_complete": len(complete_labels),
        "groups_incomplete": len(final_groups) - len(complete_labels),
        "groups": manifest_groups,
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    manifest_path = run_dir / manifest_name
    _atomic_json(manifest_path, manifest)
    if _sha256_file(final_path) != manifest["archive_sha256"]:
        raise RuntimeError("final Q archive SHA-256 changed after manifest creation")

    # The verified flat archive contains complete and partial arrays plus failure
    # records, so per-group copies no longer serve as resume state.
    for label in final_groups:
        (run_dir / f"{cache_prefix}{label}.npz").unlink(missing_ok=True)
    checkpoint_path.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="获取冻结的 Phase J Q 组 VV/MASK 窗口")
    parser.add_argument("--freeze", default="experiments/phase_j_real_sar_reference_pilot_20261203/group_date_freeze_v2.json")
    parser.add_argument("--protocol", default="protocols/mmcanet_phase_j/j1_public_acquisition_v1_20261203.json")
    parser.add_argument("--run-dir", default="experiments/phase_j_real_sar_reference_pilot_20261203")
    parser.add_argument("--archive-name", default="q_windows.npz")
    parser.add_argument("--manifest-name", default="q_ingest_manifest_v2.json")
    parser.add_argument("--checkpoint-name", default="q_acquisition_checkpoint.json")
    parser.add_argument("--cache-prefix", default="q_cache_")
    args = parser.parse_args()
    result = acquire_q_groups(
        freeze_path=args.freeze,
        protocol_path=args.protocol,
        run_dir=args.run_dir,
        archive_name=args.archive_name,
        manifest_name=args.manifest_name,
        checkpoint_name=args.checkpoint_name,
        cache_prefix=args.cache_prefix,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
