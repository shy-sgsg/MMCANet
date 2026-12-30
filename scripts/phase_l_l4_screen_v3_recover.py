"""从可验证的已完成臂与恢复检查点继续 L4 v3 screen。

恢复编排单独放置，保持被冻结的 phase_l_l4_screen_v3.py 内容不变，
以免改变既有 run 的源码指纹。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts import phase_l_l4_screen_v3 as l4
from scripts.phase_l_models import build_phase_l_conditioned_model, build_phase_l_model
from scripts.phase_l_training import load_phase_l_checkpoint


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期 JSON 对象：{path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    l4._write_json(path, value)


def _archive_partial_output(matrix: Path, source: Path, label: str) -> str:
    archive_root = matrix / "recovery_artifacts"
    archive_root.mkdir(exist_ok=True)
    archive = archive_root / (
        label + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    shutil.move(str(source), str(archive))
    if archive.is_dir():
        archived_files = {
            path.relative_to(archive).as_posix(): l4._sha256_file(path)
            for path in sorted(archive.rglob("*"))
            if path.is_file()
        }
        (archive / "recovery.json").write_text(
            json.dumps(
                {
                    "event": "preserved_partial_development_screen_output",
                    "archived_files_sha256": archived_files,
                    "test_set_accessed": False,
                    "test_set_used": False,
                    "evaluation_l4_accessed": False,
                    "l6_evaluation_accessed": False,
                    "stress_accessed": False,
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return archive.relative_to(matrix).as_posix()


def _load_completed_arm(matrix: Path, run_id: str, mode: str) -> dict[str, Any]:
    run_dir = matrix / "runs" / run_id
    runtime = _read_json(run_dir / "runtime.json")
    manifest = _read_json(run_dir / "manifest.json")
    freeze = _read_json(run_dir / "checkpoint_freeze.json")
    if runtime.get("status") != "complete" or runtime.get("completed_updates") != 10000:
        raise ValueError(f"训练臂尚未完整：{run_id}")
    if manifest.get("status") != "complete" or manifest.get("completed_updates") != 10000:
        raise ValueError(f"manifest 尚未完整：{run_id}")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError(f"test flags 异常：{run_id}")
    module_sha = l4._sha256_file(Path(l4.__file__).resolve())
    if manifest.get("input_fingerprint", {}).get("l4_screen_module_sha256") != module_sha:
        raise ValueError(f"L4 源码指纹不匹配：{run_id}")
    checkpoint = run_dir / freeze["checkpoint"]
    checkpoint_sha = l4._sha256_file(checkpoint)
    if checkpoint_sha != freeze.get("checkpoint_sha256"):
        raise ValueError(f"冻结 checkpoint 哈希不匹配：{run_id}")
    if checkpoint_sha != manifest.get("checkpoint_sha256", {}).get("best.pt"):
        raise ValueError(f"manifest checkpoint 哈希不匹配：{run_id}")
    model = (
        build_phase_l_conditioned_model("EDSR-Joint", features=32, blocks=8)
        if mode == "conditioned"
        else build_phase_l_model("EDSR-Joint", features=32, blocks=8)
    )
    load_phase_l_checkpoint(
        checkpoint,
        model,
        strict=True,
        expected_config_sha256=freeze.get("config_sha256"),
    )
    return {
        "model": model,
        "training": {
            "status": runtime["status"],
            "completed_updates": runtime["completed_updates"],
            "best_step": runtime["best_step"],
            "best_selection_psnr_db": runtime["best_selection_psnr_db"],
            "elapsed_s": runtime["elapsed_s"],
        },
        "checkpoint_freeze": freeze,
    }


def _train_arm_or_resume(
    *,
    matrix: Path,
    run_id: str,
    mode: str,
    factor: str | None,
    train_bank: dict[str, Any],
    selection_bank: dict[str, Any],
    protocol_sha256: str,
    seed: int,
) -> dict[str, Any]:
    run_dir = matrix / "runs" / run_id
    if run_dir.exists():
        if (run_dir / "runtime.json").is_file() and (run_dir / "checkpoint_freeze.json").is_file():
            return _load_completed_arm(matrix, run_id, mode)
        checkpoint_path = run_dir / "checkpoints" / "resume_state.pt"
        manifest_path = run_dir / "manifest.json"
        if not checkpoint_path.is_file() or not manifest_path.is_file():
            raise FileExistsError(f"缺少安全续跑所需的完整manifest/checkpoint：{run_dir}")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        manifest = _read_json(manifest_path)
        checkpoint_step = int(saved.get("completed_updates", -1))
        if (
            checkpoint_step < 0
            or checkpoint_step >= 10000
            or manifest.get("completed_updates") != checkpoint_step
            or manifest.get("checkpoint_sha256", {}).get("resume_state.pt")
            != l4._sha256_file(checkpoint_path)
        ):
            raise ValueError(f"resume_state/manifest不一致或恢复步数无效：{run_id}")
        recovery_dir = run_dir / (
            "recovery_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
        recovery_dir.mkdir(exist_ok=False)
        log_records: dict[str, Any] = {}
        for filename, step_field in (("train_log.csv", "update"), ("selection_log.csv", "update")):
            log_path = run_dir / filename
            if not log_path.is_file():
                raise FileNotFoundError(log_path)
            backup_path = recovery_dir / filename
            shutil.copy2(log_path, backup_path)
            with log_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            if not fieldnames or step_field not in fieldnames:
                raise ValueError(f"日志字段无效：{log_path}")
            steps = [int(row[step_field]) for row in rows]
            if len(steps) != len(set(steps)) or steps != sorted(steps):
                raise ValueError(f"日志步序存在重复或倒序：{log_path}")
            kept = [row for row in rows if int(row[step_field]) <= checkpoint_step]
            log_records[filename] = {
                "backup": backup_path.relative_to(run_dir).as_posix(),
                "backup_sha256": hashlib.sha256(backup_path.read_bytes()).hexdigest(),
                "logged_steps_after_checkpoint": [
                    step for step in steps if step > checkpoint_step
                ],
            }
            if len(kept) != len(rows):
                with log_path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(kept)
        (recovery_dir / "recovery.json").write_text(
            json.dumps(
                {
                    "event": "resume_after_external_process_termination",
                    "run_id": run_id,
                    "checkpoint_completed_updates": checkpoint_step,
                    "resume_state_sha256": l4._sha256_file(checkpoint_path),
                    "logs": log_records,
                    "test_set_accessed": False,
                    "test_set_used": False,
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        original_stage_training = l4._stage_training

        def _resume_stage_training(**kwargs: Any) -> dict[str, Any]:
            if Path(kwargs["stage_dir"]) != run_dir:
                raise ValueError("恢复目录与训练臂run_id不一致")
            return original_stage_training(**kwargs, resume=True)

        l4._stage_training = _resume_stage_training
        try:
            torch.manual_seed(seed)
            return l4._train_arm(
                run_dir=run_dir,
                mode=mode,
                factor=factor,
                train_bank=train_bank,
                selection_bank=selection_bank,
                protocol_sha256=protocol_sha256,
                seed=seed,
                updates=10000,
                batch_size=64,
                learning_rate=3e-4,
                features=32,
                blocks=8,
                device="cuda",
                use_amp=True,
            )
        finally:
            l4._stage_training = original_stage_training

    torch.manual_seed(seed)
    return l4._train_arm(
        run_dir=run_dir,
        mode=mode,
        factor=factor,
        train_bank=train_bank,
        selection_bank=selection_bank,
        protocol_sha256=protocol_sha256,
        seed=seed,
        updates=10000,
        batch_size=64,
        learning_rate=3e-4,
        features=32,
        blocks=8,
        device="cuda",
        use_amp=True,
    )


def continue_l4_screen_v3(matrix_dir: str | Path) -> dict[str, Any]:
    matrix = Path(matrix_dir).resolve()
    protocol = _read_json(l4.PROTOCOL_PATH)
    protocol_sha256 = l4._sha256_file(l4.PROTOCOL_PATH)
    config = _read_json(matrix / "matrix_config.json")
    status_path = matrix / "matrix_status.json"
    status = _read_json(status_path)
    dataset_path = matrix / "dataset_manifest.json"
    dataset = _read_json(dataset_path)
    expected_module_sha = l4._sha256_file(Path(l4.__file__).resolve())

    if protocol.get("status") != "FROZEN_BEFORE_L4_V3_SCREEN":
        raise ValueError("L4 v3 protocol 未冻结")
    if config.get("protocol_sha256") != protocol_sha256 or dataset.get("l4_screen_module_sha256") != expected_module_sha:
        raise ValueError("协议或源码指纹与现有矩阵不一致")
    if (config.get("seed"), config.get("updates_per_arm"), config.get("batch_size")) != (20261220, 10000, 64):
        raise ValueError("矩阵配置不是已冻结的 seed/update/batch")
    for key in ("test_set_accessed", "test_set_used", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed"):
        if status.get(key) is not False or dataset.get(key) is not False:
            raise ValueError(f"封存角色标志异常：{key}")

    screen_dir = matrix / "development_factor_screen"
    results_path = matrix / "matrix_results.json"
    if results_path.is_file():
        results_record = _read_json(results_path)
        metrics_path = matrix / str(results_record.get("development_per_group_metrics", ""))
        target_path = matrix / str(results_record.get("reference_target_diagnostics", ""))
        if (
            results_record.get("status") != "development_screen_complete_combination_unselected"
            or results_record.get("protocol_sha256") != protocol_sha256
            or len(results_record.get("arms", [])) != 25
            or results_record.get("development_per_group_metrics_sha256") != l4._sha256_file(metrics_path)
            or results_record.get("reference_target_diagnostics_sha256") != l4._sha256_file(target_path)
            or len(status.get("completed_arms", [])) != 25
            or any(
                results_record.get(key) is not False
                for key in ("test_set_accessed", "test_set_used", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed")
            )
        ):
            raise ValueError("已有matrix_results未通过完整性核验；拒绝覆盖")
        status.update({
            "status": results_record["status"],
            "development_factor_metrics_sha256": results_record["development_per_group_metrics_sha256"],
            "reference_target_diagnostics_sha256": results_record["reference_target_diagnostics_sha256"],
        })
        status.pop("current_run", None)
        _write_json(status_path, status)
        return status
    if status.get("status") not in {"running", "failed"}:
        raise ValueError(f"矩阵状态不允许恢复：{status.get('status')}")

    recovery_archives = list(status.get("recovery_archives", []))
    result_part = matrix / "matrix_results.json.part"
    if result_part.exists():
        recovery_archives.append(_archive_partial_output(matrix, result_part, "matrix_results_partial"))
    if screen_dir.exists() and any(screen_dir.iterdir()):
        recovery_archives.append(_archive_partial_output(matrix, screen_dir, "development_factor_screen_partial"))
        screen_dir.mkdir()
        status["recovery_archives"] = recovery_archives
        _write_json(status_path, status)

    train_ids = l4._ids_for_role("train", None)
    development_ids = l4._ids_for_role("development_l4", None)
    development_nominal = l4.build_l4_bank("development_l4", group_ids=development_ids)
    recorded_dev = dataset["selection_development_l4_nominal"]
    if l4._dataset_manifest(development_nominal) != recorded_dev:
        raise ValueError("重建的 development nominal bank 与冻结 manifest 不同")

    device = torch.device("cuda")
    all_modes: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    started = time.time()

    anchor_id = f"fixed_anchor_s20261220"
    anchor = _load_completed_arm(matrix, anchor_id, "fixed")
    all_modes["fixed_anchor"] = anchor
    results.append({
        "run_id": anchor_id,
        "mode": "fixed_anchor",
        "factor": None,
        "training": anchor["training"],
        "checkpoint_freeze": anchor["checkpoint_freeze"],
    })

    status["status"] = "running"
    status["recovery_runner_sha256"] = l4._sha256_file(Path(__file__).resolve())
    status.setdefault("completed_arms", [])
    if "fixed_anchor" not in status["completed_arms"]:
        status["completed_arms"].append("fixed_anchor")
    _write_json(status_path, status)

    target_diagnostic_rows: list[dict[str, Any]] = []
    for factor in l4.FACTOR_LEVELS:
        run_ids = [f"{mode}_{factor}_s20261220" for mode in ("random", "conditioned", "rrns")]
        need_training_data = any(
            not (
                (matrix / "runs" / run_id / "runtime.json").is_file()
                and (matrix / "runs" / run_id / "checkpoint_freeze.json").is_file()
            )
            for run_id in run_ids
        )
        randomized_train = None
        if need_training_data or factor in l4.REFERENCE_FACTORS:
            values = l4.balanced_factor_values("train", factor, seed=20261220, group_ids=train_ids)
            randomized_train = l4.build_l4_bank(
                "train", factor=factor, factor_values=values, group_ids=train_ids
            )
        if factor in l4.REFERENCE_FACTORS:
            assert randomized_train is not None
            target_diagnostic_rows.extend(l4._reference_target_diagnostics(randomized_train))

        for mode in ("random", "conditioned", "rrns"):
            run_id = f"{mode}_{factor}_s20261220"
            status["current_run"] = run_id
            _write_json(status_path, status)
            selection_for_mode = development_nominal
            if mode == "conditioned":
                selection_for_mode = dict(development_nominal)
                nominal_vector = l4._condition_vector(factor, l4.NOMINAL[factor])
                selection_for_mode["condition_vectors"] = np.repeat(
                    nominal_vector[None, :], len(development_ids), axis=0
                )
                selection_for_mode["array_sha256"] = dict(development_nominal["array_sha256"])
                selection_for_mode["array_sha256"]["condition_vectors"] = l4.array_sha256(
                    selection_for_mode["condition_vectors"]
                )

            trained = _train_arm_or_resume(
                matrix=matrix,
                run_id=run_id,
                mode=mode,
                factor=factor,
                train_bank=randomized_train,
                selection_bank=selection_for_mode,
                protocol_sha256=protocol_sha256,
                seed=20261220,
            )
            all_modes[run_id] = trained
            results.append({
                "run_id": run_id,
                "mode": mode,
                "factor": factor,
                "training": trained["training"],
                "checkpoint_freeze": trained["checkpoint_freeze"],
            })
            if run_id not in status["completed_arms"]:
                status["completed_arms"].append(run_id)
            status["current_run"] = run_id
            _write_json(status_path, status)
        if randomized_train is not None:
            del randomized_train

    if len(results) != 25 or len(all_modes) != 25:
        raise RuntimeError(f"预期25个已冻结训练臂，实际为 {len(results)}")
    if len(target_diagnostic_rows) == 0:
        raise RuntimeError("参考 target 污染诊断为空")

    metric_rows: list[dict[str, Any]] = []
    for factor, levels in l4.FACTOR_LEVELS.items():
        panel_levels: tuple[float | str, ...] = levels if factor in l4.INPUT_FACTORS else ("training_range",)
        for level in panel_levels:
            if factor in l4.INPUT_FACTORS:
                panel = l4.build_l4_bank(
                    "development_l4",
                    factor=factor,
                    factor_values=[float(level)] * len(development_ids),
                    group_ids=development_ids,
                )
            else:
                panel = development_nominal
            mode_keys = ["fixed_anchor"] + [
                f"{mode}_{factor}_s20261220" for mode in ("random", "conditioned", "rrns")
            ]
            for mode_key in mode_keys:
                record = all_modes[mode_key]
                mode_label = "fixed" if mode_key == "fixed_anchor" else mode_key.split("_")[0]
                metric_rows.extend(l4._metric_rows(
                    record["model"],
                    panel,
                    mode=mode_label,
                    factor=factor,
                    level=level if isinstance(level, str) else float(level),
                    batch_size=64,
                    device=device,
                ))
            level_slug = str(level).replace(".", "p")
            l4._write_json(screen_dir / f"{factor}_{level_slug}.json", {
                "factor": factor,
                "level": level if isinstance(level, str) else float(level),
                "group_ids_sha256": panel["array_sha256"]["group_ids"],
                "array_sha256": dict(panel["array_sha256"]),
                "conditions_per_group": panel["conditions_per_group"],
                "test_set_accessed": False,
                "evaluation_l4_accessed": False,
                "l6_evaluation_accessed": False,
                "stress_accessed": False,
            })
            if factor in l4.INPUT_FACTORS:
                del panel

    metrics_path = screen_dir / "per_group_metrics.csv"
    target_path = screen_dir / "reference_target_diagnostics.csv"
    l4._write_metrics_csv(metrics_path, metric_rows)
    l4._write_metrics_csv(target_path, target_diagnostic_rows)
    results_path = matrix / "matrix_results.json"
    _write_json(results_path, {
        "protocol_sha256": protocol_sha256,
        "status": "development_screen_complete_combination_unselected",
        "arms": [
            {
                "run_id": item["run_id"],
                "mode": item["mode"],
                "factor": item["factor"],
                "best_step": item["training"].get("best_step"),
                "best_selection_psnr_db": item["training"].get("best_selection_psnr_db"),
                "checkpoint_freeze": item["checkpoint_freeze"],
            }
            for item in results
        ],
        "development_per_group_metrics": str(metrics_path.relative_to(matrix)),
        "development_per_group_metrics_sha256": l4._sha256_file(metrics_path),
        "reference_target_diagnostics": str(target_path.relative_to(matrix)),
        "reference_target_diagnostics_sha256": l4._sha256_file(target_path),
        "wall_time_s": time.time() - (matrix / "command.json").stat().st_mtime,
        "wall_time_basis": "matrix command.json filesystem timestamp; includes original and resumed work",
        "recovery_runner_sha256": l4._sha256_file(Path(__file__).resolve()),
        "recovered_after_external_process_termination": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    status.update({
        "status": "development_screen_complete_combination_unselected",
        "completed_arms": ["fixed_anchor"] + [item["run_id"] for item in results[1:]],
        "development_factor_metrics_sha256": l4._sha256_file(metrics_path),
        "reference_target_diagnostics_sha256": l4._sha256_file(target_path),
        "recovered_after_external_process_termination": True,
        "continuation_wall_time_s": time.time() - started,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    status.pop("current_run", None)
    _write_json(status_path, status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="继续已存在的 L4 v3 单因素矩阵")
    parser.add_argument("--matrix-dir", required=True)
    args = parser.parse_args()
    result = continue_l4_screen_v3(args.matrix_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
