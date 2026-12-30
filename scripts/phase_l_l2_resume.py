"""恢复被中断的Phase L L2矩阵并继续剩余监督臂。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import torch
import numpy as np

from scripts.phase_l_models import build_phase_l_model
from scripts.phase_l_multireference_runner import _run_one, _write_json
from scripts.phase_l_runner import _dataset_role_manifest, _stage_training, array_sha256, build_phase_l_role_arrays
from scripts.phase_l_training import (
    _canonical_hash,
    _source_hashes,
    freeze_phase_l_checkpoint,
)

L2_PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l2_reference_screen_v1.json")


RUNS = (
    ("clean_reference", "single_reference", 1, True),
    ("single_reference", "single_reference", 1, False),
    ("fixed_reference_mean", "fixed_reference_mean", 2, False),
    ("dynamic_reference_mean", "dynamic_reference_mean", 2, False),
    ("fixed_reference_mean", "fixed_reference_mean", 4, False),
    ("dynamic_reference_mean", "dynamic_reference_mean", 4, False),
    ("fixed_reference_mean", "fixed_reference_mean", 8, False),
    ("dynamic_reference_mean", "dynamic_reference_mean", 8, False),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期JSON object：{path}")
    return value


def _matrix_arms(seed: int) -> list[dict[str, Any]]:
    output = []
    for condition, strategy, count, is_clean in RUNS:
        policy = "single" if strategy == "single_reference" else (
            "fixed" if strategy == "fixed_reference_mean" else "dynamic"
        )
        run_id = f"clean_m{count}_s{seed}" if is_clean else f"m{count}_{policy}_s{seed}"
        output.append({
            "condition_id": condition,
            "target_strategy": strategy,
            "reference_count": count,
            "is_clean": is_clean,
            "run_id": run_id,
            "target_role": "clean_hr_target" if is_clean else f"independent_noisy_hr_{strategy}_m{count}",
        })
    if len({item["run_id"] for item in output}) != len(output):
        raise ValueError("L2配置生成了重复run ID")
    return output


def _archive_and_trim_logs(run_dir: Path, *, durable_update: int) -> dict[str, Any]:
    """保留原CSV副本，并把续训活动日志截到checkpoint最后耐久步。"""
    log_names = ("train_log.csv", "selection_log.csv")
    originals: dict[str, bytes] = {}
    rows_by_name: dict[str, list[dict[str, str]]] = {}
    for name in log_names:
        path = run_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        originals[name] = path.read_bytes()
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or "update" not in reader.fieldnames:
                raise ValueError(f"{name}缺少update列")
            rows = list(reader)
        updates = [int(row["update"]) for row in rows]
        if updates != sorted(set(updates)):
            raise ValueError(f"{name}的update必须唯一且递增")
        rows_by_name[name] = rows

    removed = {
        name: [int(row["update"]) for row in rows if int(row["update"]) > durable_update]
        for name, rows in rows_by_name.items()
    }
    if not any(removed.values()):
        return {
            "durable_update": durable_update,
            "archived": False,
            "removed_updates": removed,
            "original_log_sha256": {name: hashlib.sha256(data).hexdigest()
                                    for name, data in originals.items()},
        }

    recovery_root = run_dir / "recovery_logs"
    recovery_root.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    archive_dir = recovery_root / f"resume_before_{durable_update}_{stamp}"
    archive_dir.mkdir(exist_ok=False)
    for name, data in originals.items():
        (archive_dir / name).write_bytes(data)

    active_hashes = {}
    for name, rows in rows_by_name.items():
        path = run_dir / name
        kept = [row for row in rows if int(row["update"]) <= durable_update]
        fields = list(kept[0]) if kept else list(rows[0]) if rows else []
        if not fields:
            raise ValueError(f"{name}无表头字段")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        active_hashes[name] = _sha256(path)
    return {
        "durable_update": durable_update,
        "archived": True,
        "archive_dir": str(archive_dir.relative_to(run_dir)),
        "removed_updates": removed,
        "original_log_sha256": {name: hashlib.sha256(data).hexdigest()
                                for name, data in originals.items()},
        "active_log_sha256": active_hashes,
    }


def _fingerprint(
    *,
    run_id: str,
    architecture: str,
    train: Mapping[str, Any],
    development: Mapping[str, Any],
    reference_bank: np.ndarray,
    training_pixel_mask: np.ndarray | None,
    development_role: str,
    reference_count: int,
) -> dict[str, Any]:
    return {
        "protocol": "Phase L multi-reference candidate v1",
        "architecture": architecture,
        "run_id": run_id,
        "development_role": development_role,
        "train_group_ids_sha256": array_sha256(train["group_ids"]),
        "development_group_ids_sha256": array_sha256(development["group_ids"]),
        "train_condition_vectors_sha256": train["array_sha256"]["condition_vectors"],
        "development_condition_vectors_sha256": development["array_sha256"]["condition_vectors"],
        "train_input_sha256": train["array_sha256"]["input_lr"],
        "development_input_sha256": development["array_sha256"]["input_lr"],
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "training_target_sha256": array_sha256(reference_bank),
        "training_pixel_mask_sha256": (
            array_sha256(training_pixel_mask) if training_pixel_mask is not None else None
        ),
        "test_set_accessed": False,
        "test_set_used": False,
        "reference_count": reference_count,
    }


def _resume_arm(
    *,
    run_dir: Path,
    arm: Mapping[str, Any],
    train: Mapping[str, Any],
    development: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    run_manifest_path = run_dir / "manifest.json"
    run_config_path = run_dir / "config.json"
    state_path = run_dir / "checkpoints/resume_state.pt"
    if not all(path.is_file() for path in (run_manifest_path, run_config_path, state_path)):
        raise FileNotFoundError(f"中断run缺少可恢复文件：{run_dir}")
    run_manifest = _read_json(run_manifest_path)
    run_config = _read_json(run_config_path)
    current_sources = _source_hashes()
    if run_manifest.get("source_sha256") != current_sources:
        raise ValueError("中断run训练源码哈希与当前源码不匹配")
    saved_state = torch.load(state_path, map_location="cpu", weights_only=False)
    durable_update = int(saved_state["completed_updates"])
    if durable_update >= int(config["updates"]):
        raise ValueError("resume state已完成全部updates但matrix manifest未complete")
    run_id = str(arm["run_id"])
    reference_bank = train["clean_hr"] if arm["is_clean"] else train["noisy_reference_hr"]
    fingerprint = _fingerprint(
        run_id=run_id,
        architecture=str(config["architecture"]),
        train=train,
        development=development,
        reference_bank=reference_bank,
        training_pixel_mask=None,
        development_role=str(config["development_role"]),
        reference_count=int(arm["reference_count"]),
    )
    expected_target_role = str(arm["target_role"])
    expected_config = {
        "seed": int(config["seed"]),
        "updates": int(config["updates"]),
        "batch_size": int(config["batch_size"]),
        "learning_rate": float(config["learning_rate"]),
        "scale_factor": 2,
        "loss": "MSE",
        "target_strategy": str(arm["target_strategy"]),
        "reference_count": int(arm["reference_count"]),
        "training_target_role": expected_target_role,
        "selection_target_role": f"clean_{config['development_role']}_hr",
        "selection_rule": "mean per-image PSNR on clean development reference",
        "selection_every": max(1, min(500, int(config["updates"]) // 10)),
        "checkpoint_every": max(1, min(500, int(config["updates"]) // 10)),
        "log_every": max(1, min(100, int(config["updates"]) // 100)),
        "device": str(config["device"]),
        "amp_enabled": bool(config.get("use_amp", True)),
        "amp_scaler_init_scale": 4096.0 if config.get("use_amp", True) else None,
        "amp_scaler_growth_interval": 1_000_000 if config.get("use_amp", True) else None,
        "allow_negative_inputs": False,
        "training_pixel_mask_sha256": None,
        "condition_dim": None,
        "train_condition_vectors_sha256": None,
        "selection_condition_vectors_sha256": None,
        "model_signature": run_config.get("model_signature"),
        "input_fingerprint_sha256": run_config.get("input_fingerprint_sha256"),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    if run_config != expected_config:
        raise ValueError("已保存config与L2冻结矩阵配置不匹配")
    if saved_state.get("source_sha256") != current_sources:
        raise ValueError("resume checkpoint源码哈希与当前源码不匹配")
    config_sha256 = _sha256(run_config_path)
    if saved_state.get("config_sha256") != config_sha256:
        raise ValueError("resume checkpoint config SHA256不匹配")
    hashed_fingerprint = dict(fingerprint)
    hashed_fingerprint["training_pixel_mask_sha256"] = None
    hashed_fingerprint["train_condition_vectors_sha256"] = None
    hashed_fingerprint["selection_condition_vectors_sha256"] = None
    expected_fingerprint_sha256 = _canonical_hash(hashed_fingerprint)
    if (
        saved_state.get("input_fingerprint_sha256") != expected_fingerprint_sha256
        or run_manifest.get("input_fingerprint_sha256") != expected_fingerprint_sha256
        or run_config.get("input_fingerprint_sha256") != expected_fingerprint_sha256
    ):
        raise ValueError("resume checkpoint/config输入指纹不匹配")

    recovery = _archive_and_trim_logs(run_dir, durable_update=durable_update)
    recovery.update({
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "run_id": run_id,
        "resume_state_sha256": _sha256(state_path),
        "prior_manifest_sha256": _sha256(run_manifest_path),
        "current_source_sha256": current_sources,
    })
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    recovery_path = run_dir / f"resume_recovery_{durable_update}_{stamp}.json"
    suffix = 1
    while recovery_path.exists():
        recovery_path = run_dir / f"resume_recovery_{durable_update}_{stamp}_{suffix}.json"
        suffix += 1
    _write_json(recovery_path, recovery)

    torch.manual_seed(int(config["seed"]))
    model = build_phase_l_model(
        str(config["architecture"]),
        features=int(config["features"]),
        blocks=int(config["blocks"]),
    )
    result = _stage_training(
        stage_dir=run_dir,
        model=model,
        train_inputs=train["input_lr"],
        reference_bank=reference_bank,
        selection_inputs=development["input_lr"],
        selection_targets=development["clean_hr"],
        seed=int(config["seed"]),
        updates=int(config["updates"]),
        batch_size=int(config["batch_size"]),
        learning_rate=float(config["learning_rate"]),
        scale_factor=2,
        target_strategy=str(arm["target_strategy"]),
        reference_count=int(arm["reference_count"]),
        training_target_role=expected_target_role,
        selection_target_role=f"clean_{config['development_role']}_hr",
        fingerprint=fingerprint,
        device=str(config["device"]),
        use_amp=bool(config.get("use_amp", True)),
        resume=True,
    )
    freeze = freeze_phase_l_checkpoint(run_dir)
    return {
        "run_id": run_id,
        "target_strategy": str(arm["target_strategy"]),
        "result": result,
        "checkpoint_freeze": freeze,
    }


def _completed_arm_result(
    *,
    run_dir: Path,
    arm: Mapping[str, Any],
    config: Mapping[str, Any],
    current_sources: Mapping[str, str],
) -> dict[str, Any]:
    run_manifest_path = run_dir / "manifest.json"
    run_config_path = run_dir / "config.json"
    runtime_path = run_dir / "runtime.json"
    checkpoint_path = run_dir / "checkpoints/best.pt"
    if not all(path.is_file() for path in (run_manifest_path, run_config_path, runtime_path, checkpoint_path)):
        raise FileNotFoundError(f"{arm['run_id']}完整run缺少manifest/config/runtime/checkpoint")
    manifest = _read_json(run_manifest_path)
    runtime = _read_json(runtime_path)
    if manifest.get("status") != "complete" or runtime.get("status") != "complete":
        raise ValueError(f"{arm['run_id']}完成状态不一致")
    if manifest.get("source_sha256") != current_sources:
        raise ValueError(f"{arm['run_id']}完整run源码SHA256不匹配")
    if manifest.get("configured_updates") != int(config["updates"]):
        raise ValueError(f"{arm['run_id']}完整run updates与矩阵配置不匹配")
    if manifest.get("completed_updates") != int(config["updates"]):
        raise ValueError(f"{arm['run_id']}完整run未达到共同updates预算")
    config_sha = _sha256(run_config_path)
    checkpoint_sha = _sha256(checkpoint_path)
    if manifest.get("config_sha256") != config_sha:
        raise ValueError(f"{arm['run_id']}完整run config SHA256不匹配")
    if manifest.get("checkpoint_sha256", {}).get("best.pt") != checkpoint_sha:
        raise ValueError(f"{arm['run_id']}best checkpoint SHA256不匹配")
    freeze_path = run_dir / "checkpoint_freeze.json"
    if not freeze_path.is_file():
        freeze_phase_l_checkpoint(run_dir)
    freeze = _read_json(freeze_path)
    if (
        freeze.get("checkpoint_sha256") != checkpoint_sha
        or freeze.get("config_sha256") != config_sha
        or freeze.get("manifest_sha256") != _sha256(run_manifest_path)
    ):
        raise ValueError(f"{arm['run_id']}checkpoint freeze SHA256不匹配")
    return {
        "run_id": str(arm["run_id"]),
        "target_strategy": str(arm["target_strategy"]),
        "result": runtime,
        "checkpoint_freeze": freeze,
    }


def resume_phase_l_l2_matrix(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    config_path = root / "matrix_config.json"
    dataset_path = root / "dataset_manifest.json"
    status_path = root / "matrix_status.json"
    if not all(path.is_file() for path in (config_path, dataset_path)):
        raise FileNotFoundError("现有L2矩阵缺少config或dataset manifest")
    config = _read_json(config_path)
    dataset = _read_json(dataset_path)
    if config.get("protocol") != "L2 reference count v1":
        raise ValueError("输出目录不属于冻结的L2 reference matrix")
    protocol = _read_json(L2_PROTOCOL_PATH)
    if protocol.get("status") != "frozen":
        raise ValueError("L2 reference protocol未冻结")
    expected_protocol_config = {
        "architecture": protocol["architecture"]["name"],
        "development_role": protocol["development_groups"]["role"],
        "seed": protocol["seed"],
        "updates": protocol["updates_per_arm"],
        "batch_size": protocol["batch_size"],
        "learning_rate": protocol["learning_rate"],
        "features": protocol["architecture"]["features"],
        "blocks": protocol["architecture"]["blocks"],
        "device": "cuda",
        "reference_counts": [1, 2, 4, 8],
        "training_conditions": {},
    }
    for field, value in expected_protocol_config.items():
        if config.get(field) != value:
            raise ValueError(f"L2矩阵config与冻结protocol不匹配：{field}")
    for field in ("test_set_accessed", "test_set_used"):
        if config.get(field) is not False or dataset.get(field) is not False:
            raise ValueError(f"L2 {field}必须为false")
    if str(config.get("device")) != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("当前无可见CUDA设备；未修改训练日志或checkpoint")
    if not root.is_dir():
        raise FileNotFoundError(root)

    dataset_roles = dataset.get("roles", {})
    train_manifest = dataset_roles.get("train", {})
    development_role = str(config["development_role"])
    development_manifest = dataset_roles.get(development_role, {})
    train_ids = train_manifest.get("group_ids", [])
    development_ids = development_manifest.get("group_ids", [])
    if not train_ids or not development_ids:
        raise ValueError("L2 dataset manifest缺少冻结group IDs")
    training_conditions = config.get("training_conditions", {})
    train = build_phase_l_role_arrays(
        "train", reference_count=8, group_ids=train_ids, conditions=training_conditions
    )
    development = build_phase_l_role_arrays(
        development_role, reference_count=1, group_ids=development_ids
    )
    if _dataset_role_manifest(train) != train_manifest:
        raise ValueError("重建train数组与dataset manifest不完全一致")
    if _dataset_role_manifest(development) != development_manifest:
        raise ValueError("重建development数组与dataset manifest不完全一致")
    arms = _matrix_arms(int(config["seed"]))
    current_sources = _source_hashes()
    completed_results: list[dict[str, Any]] = []
    completed_ids: list[str] = []
    for arm in arms:
        run_id = str(arm["run_id"])
        run_dir = root / "runs" / run_id
        run_manifest_path = run_dir / "manifest.json"
        _write_json(status_path, {
            "status": "running",
            "completed_runs": completed_ids,
            "current_run": run_id,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        })
        if run_manifest_path.is_file():
            run_manifest = _read_json(run_manifest_path)
            if run_manifest.get("status") == "complete":
                result = _completed_arm_result(
                    run_dir=run_dir,
                    arm=arm,
                    config=config,
                    current_sources=current_sources,
                )
                completed_results.append({**result, "condition_id": arm["condition_id"]})
                completed_ids.append(run_id)
                continue
        try:
            if run_dir.exists():
                result = _resume_arm(
                    run_dir=run_dir,
                    arm=arm,
                    train=train,
                    development=development,
                    config=config,
                )
            else:
                result = _run_one(
                    root=root,
                    run_id=run_id,
                    architecture=str(config["architecture"]),
                    train=train,
                    development=development,
                    reference_bank=train["clean_hr"] if arm["is_clean"] else train["noisy_reference_hr"],
                    target_strategy=str(arm["target_strategy"]),
                    reference_count=int(arm["reference_count"]),
                    target_role=str(arm["target_role"]),
                    selection_target_role=f"clean_{development_role}_hr",
                    seed=int(config["seed"]),
                    updates=int(config["updates"]),
                    batch_size=int(config["batch_size"]),
                    learning_rate=float(config["learning_rate"]),
                    features=int(config["features"]),
                    blocks=int(config["blocks"]),
                    device="cuda",
                    use_amp=bool(config.get("use_amp", True)),
                    extra_fingerprint={"reference_count": int(arm["reference_count"])},
                )
        except Exception as exc:
            _write_json(status_path, {
                "status": "failed",
                "completed_runs": completed_ids,
                "current_run": run_id,
                "exception_type": type(exc).__name__,
                "exception": str(exc),
                "test_set_accessed": False,
                "test_set_used": False,
                "evaluation_l4_accessed": False,
                "l6_evaluation_accessed": False,
                "stress_accessed": False,
            })
            raise
        completed_results.append({**result, "condition_id": arm["condition_id"]})
        completed_ids.append(run_id)
        _write_json(status_path, {
            "status": "running",
            "completed_runs": completed_ids,
            "current_run": None if len(completed_ids) == len(arms) else arms[len(completed_ids)]["run_id"],
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        })

    results_path = root / "matrix_results.json"
    _write_json(results_path, completed_results)
    final_status = {
        "status": "complete",
        "completed_runs": completed_ids,
        "matrix_results_sha256": _sha256(results_path),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(status_path, final_status)
    return final_status


def main() -> int:
    parser = argparse.ArgumentParser(description="恢复Phase L L2多参考监督矩阵")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = resume_phase_l_l2_matrix(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
