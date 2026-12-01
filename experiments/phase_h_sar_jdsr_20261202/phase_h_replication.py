"""Phase H checkpoint freeze 与单次 evaluation 打开闸门。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _expected_keys(protocol: Mapping[str, Any]) -> set[tuple[str, int]]:
    methods = protocol.get("methods", protocol.get("training", {}).get("methods"))
    seeds = protocol.get("training", {}).get("seeds")
    if not isinstance(methods, Mapping) or not methods or not isinstance(seeds, list) or not seeds:
        raise ValueError("冻结协议缺少 methods 或 training.seeds")
    keys = {(str(method), int(seed)) for seed in seeds for method in methods}
    if len(keys) != len(methods) * len(seeds):
        raise ValueError("协议中的方法与训练 seed 存在重复项")
    return keys


def _write_json_create_once(path: Path, content: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(content, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def freeze_checkpoints(
    run_dir: str | Path,
    records: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    *,
    protocol_sha256: str,
) -> dict[str, Any]:
    """核验每个方法/seed 的独立 checkpoint 并创建一次性冻结清单。"""
    root = Path(run_dir).resolve()
    destination = root / "all_checkpoints_frozen.json"
    if destination.exists():
        raise FileExistsError(destination)
    expected = _expected_keys(protocol)
    seen: set[tuple[str, int]] = set()
    frozen_rows: list[dict[str, Any]] = []
    for record in records:
        method = str(record.get("method", ""))
        seed_value = record.get("seed")
        if isinstance(seed_value, bool) or not isinstance(seed_value, int):
            raise ValueError("checkpoint 记录必须包含整数 seed")
        key = (method, seed_value)
        if key not in expected or key in seen:
            raise ValueError(f"checkpoint 方法/seed 缺失协议约束或重复：{key}")
        source = Path(str(record.get("path", ""))).resolve()
        try:
            relative = source.relative_to(root)
        except ValueError as exc:
            raise ValueError("Phase H checkpoint 必须位于当前 run 目录内") from exc
        if not source.is_file():
            raise FileNotFoundError(f"checkpoint 不存在：{source}")
        digest = sha256_file(source)
        supplied = record.get("sha256")
        if supplied is not None and supplied != digest:
            raise ValueError(f"checkpoint SHA-256 与训练记录不符：{relative}")
        seen.add(key)
        frozen_rows.append(
            {
                "method": method,
                "seed": seed_value,
                "path": relative.as_posix(),
                "sha256": digest,
                "selected_update": record.get("selected_update"),
                "parameters": record.get("parameters"),
                "config_sha256": record.get("config_sha256"),
            }
        )
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ValueError(f"checkpoint 集合不完整：missing={missing} extra={extra}")
    frozen_rows.sort(key=lambda row: (row["seed"], row["method"]))
    result = {
        "schema_version": 1,
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol_sha256,
        "all_checkpoints_frozen": True,
        "checkpoint_count": len(frozen_rows),
        "checkpoints": frozen_rows,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    _write_json_create_once(destination, result)
    return result


def open_evaluation_once(run_dir: str | Path, protocol_path: str | Path) -> dict[str, Any]:
    """只有所有新 checkpoint 完整冻结后，才允许一次性打开 H1 evaluation。"""
    root = Path(run_dir).resolve()
    lock_path = root / "evaluation_open_lock.json"
    if lock_path.exists():
        raise FileExistsError("evaluation 已打开；Phase H 禁止重复访问或重跑调参")
    frozen_path = root / "all_checkpoints_frozen.json"
    if not frozen_path.is_file():
        raise FileNotFoundError("evaluation 前缺少 all_checkpoints_frozen.json")
    protocol_file = Path(protocol_path)
    protocol_bytes = protocol_file.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_digest = hashlib.sha256(protocol_bytes).hexdigest()
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_h_task_a_fresh_seed_replication_v2_cuda":
        raise ValueError("evaluation 使用的不是冻结 H1 协议")
    if frozen.get("all_checkpoints_frozen") is not True:
        raise ValueError("冻结清单没有确认全部 checkpoint 已冻结")
    if frozen.get("protocol_sha256") != protocol_digest:
        raise ValueError("checkpoint 冻结清单与 H1 协议 SHA-256 不匹配")
    expected = _expected_keys(protocol)
    checkpoint_rows = frozen.get("checkpoints")
    if not isinstance(checkpoint_rows, list) or len(checkpoint_rows) != len(expected):
        raise ValueError("冻结 checkpoint 数量与 H1 协议不匹配")
    observed: set[tuple[str, int]] = set()
    for row in checkpoint_rows:
        key = (str(row.get("method", "")), int(row.get("seed", -1)))
        if key not in expected or key in observed:
            raise ValueError(f"冻结 checkpoint 方法/seed 集合非法或重复：{key}")
        checkpoint_path = (root / str(row.get("path", ""))).resolve()
        try:
            checkpoint_path.relative_to(root)
        except ValueError as exc:
            raise ValueError("冻结 checkpoint 路径逃逸 run 目录") from exc
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"冻结 checkpoint 缺失：{checkpoint_path}")
        if sha256_file(checkpoint_path) != row.get("sha256"):
            raise ValueError(f"冻结 checkpoint SHA-256 已变化：{checkpoint_path.name}")
        observed.add(key)
    if observed != expected:
        raise ValueError("冻结 checkpoint 未覆盖全部模型与全新 seed")
    group_protocol = protocol.get("groups", {}).get("evaluation", {})
    group_range = group_protocol.get("group_ids_half_open")
    if not isinstance(group_range, list) or len(group_range) != 2:
        raise ValueError("协议 evaluation group ID 范围缺失")
    result = {
        "schema_version": 1,
        "open_count": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "evaluation_group_ids": list(range(int(group_range[0]), int(group_range[1]))),
        "looks": list(group_protocol.get("looks", [])),
        "checkpoint_freeze_sha256": sha256_file(frozen_path),
        "all_checkpoints_frozen": True,
        "must_not_be_repeated_or_used_for_tuning": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    _write_json_create_once(lock_path, result)
    return result
