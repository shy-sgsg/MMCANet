"""独立审计并恢复L6 checkpoint freeze登记，不接触sealed cohorts。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping

from scripts import phase_l_l6_formal_v1 as l6
from scripts.phase_l_training import _source_hashes as current_training_source_hashes


DEFAULT_RUN_DIR = l6.OUTPUT_DIR
BACKUP_NAME = "training_manifest.before_checkpoint_freeze_recovery.json"
AUDIT_NAME = "checkpoint_closure_audit.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def verify_source_closure(
    outer_saved: Mapping[str, str],
    outer_current: Mapping[str, str],
    stage_saved: Mapping[str, str],
    stage_current: Mapping[str, str],
) -> dict[str, Any]:
    """核实两份清单各自与现源码一致，并核实共同项；允许清单职责范围不同。"""
    if dict(outer_saved) != dict(outer_current):
        raise ValueError("外层矩阵源码哈希与当前源码不一致")
    if dict(stage_saved) != dict(stage_current):
        raise ValueError("训练stage源码哈希与当前源码不一致")
    common = sorted(set(outer_saved) & set(stage_saved))
    mismatched = [name for name in common if outer_saved[name] != stage_saved[name]]
    if mismatched:
        raise ValueError(f"外层与stage共同源码哈希不一致：{mismatched}")
    return {
        "outer_source_count": len(outer_saved),
        "stage_source_count": len(stage_saved),
        "common_source_count": len(common),
        "stage_only_source_paths": sorted(set(stage_saved) - set(outer_saved)),
        "outer_only_source_paths": sorted(set(outer_saved) - set(stage_saved)),
    }


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须为对象：{path}")
    return value


def _assert_false_flags(value: Mapping[str, Any], keys: tuple[str, ...], context: str) -> None:
    if any(value.get(key) is not False for key in keys):
        raise ValueError(f"{context} sealed/test flags不全为false")


def _finite_runtime(runtime: Mapping[str, Any], stage_dir: Path) -> None:
    for key, value in runtime.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError(f"runtime含非有限数值：{stage_dir}/{key}")
    if runtime.get("status") != "complete":
        raise ValueError(f"runtime状态不是complete：{stage_dir}")
    if not isinstance(runtime.get("best_selection_psnr_db"), (int, float)):
        raise ValueError(f"runtime缺少development selection PSNR：{stage_dir}")


def audit_training_log(log_path: Path, *, expected_updates: int, log_every: int) -> dict[str, Any]:
    if log_every < 1:
        raise ValueError(f"L6训练config缺少有效log_every：{log_path.parent}")
    with log_path.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_steps = [1, *range(log_every, expected_updates + 1, log_every)]
    if expected_steps[-1] != expected_updates:
        expected_steps.append(expected_updates)
    try:
        log_steps = [int(row["update"]) for row in rows]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"L6训练日志update列缺失或格式错误：{log_path}") from exc
    if log_steps != expected_steps:
        raise ValueError(f"L6训练日志更新记录不完整或顺序错误：{log_path}")
    for row_index, row in enumerate(rows, start=1):
        for field in ("loss", "gradient_norm", "learning_rate", "elapsed_s"):
            try:
                value = float(row[field])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"L6训练日志字段{field}缺失或格式错误：{log_path}:{row_index}") from exc
            if not math.isfinite(value):
                raise ValueError(f"L6训练日志字段{field}含NaN/Inf：{log_path}:{row_index}")
    return {"row_count": len(rows), "first_update": log_steps[0], "last_update": log_steps[-1]}


def _audit_stage(
    *,
    stage_dir: Path,
    expected_seed: int,
    expected_updates: int,
    expected_batch_size: int,
    expected_learning_rate: float,
    expected_freeze_record: Mapping[str, Any],
    outer_sources: Mapping[str, str],
    current_outer_sources: Mapping[str, str],
) -> dict[str, Any]:
    manifest_path = stage_dir / "manifest.json"
    config_path = stage_dir / "config.json"
    freeze_path = stage_dir / "checkpoint_freeze.json"
    runtime_path = stage_dir / "runtime.json"
    log_path = stage_dir / "train_log.csv"
    manifest = _read_json(manifest_path)
    config = _read_json(config_path)
    freeze = _read_json(freeze_path)
    runtime = _read_json(runtime_path)
    current_sources = current_training_source_hashes()

    if manifest.get("status") != "complete":
        raise ValueError(f"L6 stage未complete：{stage_dir}")
    _assert_false_flags(manifest, ("test_set_accessed", "test_set_used"), f"stage {stage_dir}")
    closure = verify_source_closure(
        outer_sources, current_outer_sources,
        manifest.get("source_sha256", {}), current_sources,
    )

    if manifest.get("run_id") != stage_dir.name or manifest.get("seed") != expected_seed:
        raise ValueError(f"L6 stage run_id/seed错误：{stage_dir}")
    if manifest.get("configured_updates") != expected_updates or manifest.get("completed_updates") != expected_updates:
        raise ValueError(f"L6 stage update预算/完成步数错误：{stage_dir}")
    if config.get("updates") != expected_updates or config.get("seed") != expected_seed:
        raise ValueError(f"L6 stage config更新数/seed错误：{stage_dir}")
    if config.get("batch_size") != expected_batch_size or not math.isclose(
        float(config.get("learning_rate", math.nan)), expected_learning_rate, rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError(f"L6 stage config batch size/learning rate错误：{stage_dir}")
    if config.get("device") != "cuda" or config.get("amp_enabled") is not True:
        raise ValueError(f"L6 stage未按冻结CUDA/AMP配置运行：{stage_dir}")
    if runtime != manifest.get("runtime"):
        raise ValueError(f"L6 stage runtime文件与manifest不一致：{stage_dir}")
    _finite_runtime(runtime, stage_dir)
    if runtime.get("completed_updates") != expected_updates:
        raise ValueError(f"L6 runtime完成步数错误：{stage_dir}")

    if not log_path.is_file():
        raise ValueError(f"L6训练日志缺失：{log_path}")
    log_every = int(config.get("log_every", 0))
    log_audit = audit_training_log(log_path, expected_updates=expected_updates, log_every=log_every)

    if freeze.get("run_id") != stage_dir.name:
        raise ValueError(f"L6 checkpoint freeze run_id错误：{stage_dir}")
    _assert_false_flags(freeze, ("test_set_accessed", "test_set_used"), f"checkpoint freeze {stage_dir}")
    if dict(freeze) != dict(expected_freeze_record):
        raise ValueError(f"外层矩阵与stage checkpoint freeze记录不一致：{stage_dir}")
    checkpoint_relative = freeze.get("checkpoint")
    if checkpoint_relative != "checkpoints/best.pt":
        raise ValueError(f"L6 checkpoint freeze未指向best.pt：{stage_dir}")
    checkpoint_path = stage_dir / checkpoint_relative
    if not checkpoint_path.is_file() or checkpoint_path.stat().st_size == 0:
        raise ValueError(f"L6 checkpoint缺失或为空：{checkpoint_path}")

    checkpoint_hash = sha256(checkpoint_path)
    config_hash = sha256(config_path)
    manifest_hash = sha256(manifest_path)
    if checkpoint_hash != freeze.get("checkpoint_sha256"):
        raise ValueError(f"L6 checkpoint内容hash错误：{stage_dir}")
    if config_hash != freeze.get("config_sha256") or config_hash != manifest.get("config_sha256"):
        raise ValueError(f"L6 stage config hash错误：{stage_dir}")
    if manifest_hash != freeze.get("manifest_sha256"):
        raise ValueError(f"L6 frozen stage manifest hash错误：{stage_dir}")
    return {
        "stage": stage_dir.name,
        "checkpoint_sha256": checkpoint_hash,
        "config_sha256": config_hash,
        "manifest_sha256": manifest_hash,
        "source_closure": closure,
        "completed_updates": expected_updates,
        "train_log_rows": log_audit["row_count"],
        "seed": expected_seed,
        "best_selection_psnr_db": float(runtime["best_selection_psnr_db"]),
    }


def audit_matrix(root: str | Path, *, allow_sealed_after_freeze: bool = False) -> dict[str, Any]:
    root = Path(root)
    manifest_path = root / "training_manifest.json"
    config_path = root / "training_config.json"
    manifest = _read_json(manifest_path)
    config_record = _read_json(config_path)
    protocol = l6.validate_protocol()
    protocol_hash = l6._sha256(l6.PROTOCOL_PATH)
    if manifest.get("status") not in {"training", "checkpoints_frozen"}:
        raise ValueError(f"不支持的L6矩阵状态：{manifest.get('status')}")
    if allow_sealed_after_freeze:
        if manifest.get("status") != "checkpoints_frozen":
            raise ValueError("允许sealed flags的审计只适用于已冻结矩阵")
        _assert_false_flags(manifest, ("test_set_accessed", "test_set_used"), "L6矩阵")
    else:
        _assert_false_flags(
            manifest,
            ("evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used"),
            "L6矩阵",
        )
    if manifest.get("protocol_sha256") != protocol_hash:
        raise ValueError("L6矩阵protocol hash与冻结文件不一致")
    if config_record.get("config_sha256") != manifest.get("config_sha256"):
        raise ValueError("L6矩阵config hash在manifest/config间不一致")
    config = config_record.get("config")
    if not isinstance(config, dict) or canonical_sha256(config) != config_record.get("config_sha256"):
        raise ValueError("L6矩阵config内容hash错误")
    methods = list(l6.METHOD_IDS)
    seeds = [int(seed) for seed in protocol["training"]["paired_seeds"]]
    if config.get("methods") != methods or config.get("paired_seeds") != seeds:
        raise ValueError("L6矩阵method/seed与冻结protocol不一致")
    if manifest.get("methods") != methods or manifest.get("paired_seeds") != seeds:
        raise ValueError("L6 manifest method/seed与冻结protocol不一致")
    if config.get("updates") != int(protocol["training"]["common_updates_per_method"]):
        raise ValueError("L6矩阵总update数与冻结protocol不一致")
    if config.get("batch_size") != 64 or config.get("device") != "cuda" or config.get("use_amp") is not True:
        raise ValueError("L6矩阵batch/device/AMP与正式run配置不一致")

    outer_current = l6._source_hashes()
    outer_saved = manifest.get("source_sha256", {})
    if outer_saved != outer_current or config.get("source_sha256") != outer_saved:
        raise ValueError("L6外层矩阵源码hash与当前源码/config不一致")
    expected_keys = {f"{method_id}_s{seed}" for method_id in methods for seed in seeds}
    completed = manifest.get("completed_runs", [])
    if len(completed) != len(set(completed)) or set(completed) != expected_keys:
        raise ValueError(f"L6完成run集合不完整或有重复：{len(completed)}/{len(expected_keys)}")
    run_records = manifest.get("runs")
    if not isinstance(run_records, dict) or set(run_records) != expected_keys:
        raise ValueError("L6外层run记录覆盖与冻结矩阵不一致")

    update_count = int(config["updates"])
    stage_updates = [int(x) for x in protocol["training"]["dn_sr_stage_updates"]]
    if sum(stage_updates) != update_count or len(stage_updates) != 2:
        raise ValueError("L6 DN→SR stage预算与矩阵总update数不一致")
    all_checkpoints: dict[str, list[dict[str, Any]]] = {}
    for method_id in methods:
        for seed in seeds:
            run_key = f"{method_id}_s{seed}"
            record = run_records[run_key]
            run_dir = l6._run_dir_for(root, method_id, seed)
            if record.get("status") != "complete" or record.get("method_id") != method_id or record.get("seed") != seed:
                raise ValueError(f"L6外层run身份/状态错误：{run_key}")
            if Path(record.get("run_dir", "")).resolve() != run_dir.resolve():
                raise ValueError(f"L6外层run目录绑定错误：{run_key}")
            result = record.get("training_result", record)
            if not isinstance(result, dict):
                raise ValueError(f"L6 run缺少training result：{run_key}")
            if method_id.startswith("dnsr_"):
                stage_names = ("stage1_denoiser", "stage2_super_resolution")
                freeze_names = ("stage1_checkpoint_freeze", "stage2_checkpoint_freeze")
                expected = stage_updates
            else:
                stage_names = ("",)
                freeze_names = ("checkpoint_freeze",)
                expected = [update_count]
            stage_records: list[dict[str, Any]] = []
            for index, (stage_name, freeze_name, updates) in enumerate(zip(stage_names, freeze_names, expected)):
                stage_dir = run_dir / stage_name if stage_name else run_dir
                matrix_freeze = result.get(freeze_name)
                if not isinstance(matrix_freeze, dict):
                    raise ValueError(f"L6外层run缺少checkpoint freeze记录：{run_key}/{freeze_name}")
                stage_records.append(_audit_stage(
                    stage_dir=stage_dir,
                    expected_seed=seed + index if method_id.startswith("dnsr_") else seed,
                    expected_updates=updates,
                    expected_batch_size=int(config["batch_size"]),
                    expected_learning_rate=float(config["learning_rate"]),
                    expected_freeze_record=matrix_freeze,
                    outer_sources=outer_saved,
                    current_outer_sources=outer_current,
                ))
            all_checkpoints[run_key] = stage_records

    selection_path = root / "development_selection_manifest.json"
    selection_manifest = _read_json(selection_path)
    if selection_manifest.get("role") != "development_l1_formal":
        raise ValueError("L6 development selection manifest role错误")
    if manifest.get("development_selection_manifest_sha256") != sha256(selection_path):
        raise ValueError("L6外层矩阵未绑定当前development selection manifest")
    _assert_false_flags(
        selection_manifest,
        ("evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used"),
        "development selection manifest",
    )
    if manifest.get("development_l1_formal_accessed") is not True:
        raise ValueError("L6 development selection access未在矩阵manifest登记")
    return {
        "run_count": len(expected_keys),
        "methods": methods,
        "paired_seeds": seeds,
        "all_checkpoints_sha256": all_checkpoints,
        "protocol_sha256": protocol_hash,
        "config_sha256": manifest["config_sha256"],
        "source_sha256": outer_saved,
        "training_manifest_sha256": sha256(manifest_path),
    }


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def audit_run_checkpoint_compatible(
    run_dir: Path, *, expected_source_hashes: Mapping[str, str]
) -> list[dict[str, Any]]:
    """供正式evaluator调用的兼容审计，修复仅在清单集合比较上的误拒。"""
    run_dir = Path(run_dir)
    stage_dirs = [run_dir]
    if (run_dir / "stage1_denoiser").is_dir() and (run_dir / "stage2_super_resolution").is_dir():
        stage_dirs = [run_dir / "stage1_denoiser", run_dir / "stage2_super_resolution"]
    records = []
    current_outer = l6._source_hashes()
    for stage_dir in stage_dirs:
        config = _read_json(stage_dir / "config.json")
        freeze = _read_json(stage_dir / "checkpoint_freeze.json")
        records.append(_audit_stage(
            stage_dir=stage_dir,
            expected_seed=int(config["seed"]),
            expected_updates=int(config["updates"]),
            expected_batch_size=int(config["batch_size"]),
            expected_learning_rate=float(config["learning_rate"]),
            expected_freeze_record=freeze,
            outer_sources=expected_source_hashes,
            current_outer_sources=current_outer,
        ))
    return records


def evaluate_matrix(
    root: str | Path, *, device: str = "cuda", batch_size: int = 64, resume: bool = False
) -> dict[str, Any]:
    root = Path(root)
    manifest = _read_json(root / "training_manifest.json")
    if manifest.get("status") != "checkpoints_frozen":
        raise ValueError("L6恢复评价要求训练矩阵已冻结")
    audit_path = root / AUDIT_NAME
    if not audit_path.is_file():
        raise ValueError("缺少独立checkpoint闭合审计，拒绝解封评价")
    saved_audit = _read_json(audit_path)
    if saved_audit.get("status") != "complete" or saved_audit.get("run_count") != 21:
        raise ValueError("独立checkpoint闭合审计未覆盖完整21-run矩阵")
    if all(manifest.get(key) is False for key in (
        "evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used"
    )) and saved_audit.get("final_training_manifest_sha256") != sha256(root / "training_manifest.json"):
        raise ValueError("尚未访问sealed cohort时，独立审计与冻结manifest hash不一致")
    audited = audit_matrix(root, allow_sealed_after_freeze=True)
    if audited["all_checkpoints_sha256"] != manifest.get("all_checkpoints_sha256"):
        raise ValueError("冻结矩阵登记的checkpoint hashes与独立复核不一致")
    if audited["all_checkpoints_sha256"] != saved_audit.get("all_checkpoints_sha256"):
        raise ValueError("独立审计中的checkpoint hashes与当前run不一致")

    l6._audit_run_checkpoint = audit_run_checkpoint_compatible
    return l6.evaluate_l6_formal(
        training_dir=root, device=device, batch_size=batch_size, resume=resume
    )


def finalize_matrix(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    manifest_path = root / "training_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    original_bytes = manifest_path.read_bytes()
    original = json.loads(original_bytes.decode("utf-8"))
    if original.get("status") == "checkpoints_frozen":
        audit_path = root / AUDIT_NAME
        if not audit_path.is_file():
            raise ValueError("L6已冻结但缺少独立checkpoint闭合审计")
        audit = _read_json(audit_path)
        if audit.get("final_training_manifest_sha256") != sha256(manifest_path):
            raise ValueError("L6恢复审计与当前冻结manifest hash不一致")
        return {"status": "checkpoints_frozen", "audit": str(audit_path)}
    if original.get("status") != "training":
        raise ValueError("仅允许从training状态恢复checkpoint freeze登记")

    audited = audit_matrix(root)
    seeds = audited["paired_seeds"]
    selection = l6._freeze_development_baseline_choice(root, seeds)
    selection_path = root / "development_baseline_selection.json"

    audit_path = root / AUDIT_NAME
    temporary_audit = audit_path.with_name(audit_path.name + ".part")
    existing_audit_path = audit_path if audit_path.exists() else temporary_audit if temporary_audit.exists() else None
    existing_audit = _read_json(existing_audit_path) if existing_audit_path is not None else None
    if existing_audit is not None and existing_audit.get("pre_freeze_training_manifest_sha256") != hashlib.sha256(original_bytes).hexdigest():
        raise ValueError("未完成的闭合审计对应另一份training manifest，拒绝续写")
    frozen_utc = (
        str(existing_audit["frozen_utc"])
        if existing_audit is not None and existing_audit.get("frozen_utc")
        else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    )

    backup_path = root / BACKUP_NAME
    if backup_path.exists():
        if backup_path.read_bytes() != original_bytes:
            raise ValueError("既有原始training manifest备份内容不同，拒绝覆盖")
    else:
        with backup_path.open("xb") as stream:
            stream.write(original_bytes)
            stream.flush()
            os.fsync(stream.fileno())

    updated = dict(original)
    updated.update({
        "status": "checkpoints_frozen",
        "all_checkpoints_sha256": audited["all_checkpoints_sha256"],
        "development_baseline_selection_sha256": sha256(selection_path),
        "frozen_utc": frozen_utc,
        "evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    })
    final_bytes = _json_bytes(updated)
    audit_record = {
        "status": "complete",
        "purpose": "独立恢复原L6 runner因源码清单集合比较而无法完成的checkpoint freeze登记",
        "source_closure_rule": "外层与各stage分别逐项匹配当前源码，并核对共同路径；不要求两份清单的职责范围完全相同。",
        "original_runner_audit_issue": "stage训练源码清单含外层矩阵未列出的依赖；saved hashes均匹配当前源码，但原runner要求所有stage键必须存在于外层清单。",
        "pre_freeze_training_manifest_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "preserved_training_manifest_backup": BACKUP_NAME,
        "frozen_utc": frozen_utc,
        "final_training_manifest_sha256": hashlib.sha256(final_bytes).hexdigest(),
        "protocol_sha256": audited["protocol_sha256"],
        "config_sha256": audited["config_sha256"],
        "method_count": len(audited["methods"]),
        "seed_count": len(audited["paired_seeds"]),
        "run_count": audited["run_count"],
        "all_checkpoints_sha256": audited["all_checkpoints_sha256"],
        "development_baseline_selection_sha256": sha256(selection_path),
        "sealed_flags": {
            "evaluation_accessed": False,
            "stress_accessed": False,
            "test_set_accessed": False,
            "test_set_used": False,
        },
    }
    audit_bytes = _json_bytes(audit_record)
    if existing_audit is not None:
        if _json_bytes(existing_audit) != audit_bytes:
            raise ValueError("未完成的闭合审计与当前实物checkpoint/config不一致")
        if existing_audit_path == temporary_audit:
            os.replace(temporary_audit, audit_path)
    else:
        with temporary_audit.open("xb") as stream:
            stream.write(audit_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_audit, audit_path)

    if manifest_path.read_bytes() != original_bytes:
        raise RuntimeError("训练manifest在审计期间发生变化；保留备份与审计，未冻结矩阵")
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".recovery.part")
    if temporary_manifest.exists():
        if temporary_manifest.read_bytes() != final_bytes:
            raise ValueError("未完成的临时freeze manifest与当前审计不同，拒绝覆盖")
    else:
        with temporary_manifest.open("xb") as stream:
            stream.write(final_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(temporary_manifest, manifest_path)
    return {
        "status": "checkpoints_frozen",
        "run_count": audited["run_count"],
        "training_manifest_sha256": sha256(manifest_path),
        "audit": str(audit_path),
        "baseline_method_id": selection["selected_method_id"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "finalize", "evaluate"))
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.command == "audit":
        result = audit_matrix(args.run_dir)
    elif args.command == "finalize":
        result = finalize_matrix(args.run_dir)
    else:
        result = evaluate_matrix(
            args.run_dir, device=args.device, batch_size=args.batch_size, resume=args.resume
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
