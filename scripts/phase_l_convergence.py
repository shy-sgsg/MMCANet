"""Phase L L1 development 曲线的预登记收敛判据。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts.phase_l_runner import L1_ARMS
from scripts.phase_l_training import _source_hashes


_SLOPE_THRESHOLD_DB_PER_1000 = 0.02
_MAX_UPDATES = 30_000
_EXTENSION_BLOCK = 5_000


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期 JSON object：{path}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _selection_slope(
    stage_dir: Path,
    *,
    configured_updates: int,
    expected_role: str,
    expected_training_target_role: str,
    expected_input_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    manifest_path = stage_dir / "manifest.json"
    config_path = stage_dir / "config.json"
    runtime_path = stage_dir / "runtime.json"
    freeze_path = stage_dir / "checkpoint_freeze.json"
    checkpoint_path = stage_dir / "checkpoints/best.pt"
    selection_path = stage_dir / "selection_log.csv"
    paths = (manifest_path, config_path, runtime_path, freeze_path, checkpoint_path, selection_path)
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError(f"收敛审查所需的 stage 文件不完整：{stage_dir}")

    manifest = _read_json(manifest_path)
    config = _read_json(config_path)
    runtime = _read_json(runtime_path)
    freeze = _read_json(freeze_path)
    if manifest.get("status") != "complete" or runtime.get("status") != "complete":
        raise ValueError(f"stage 尚未 complete：{stage_dir}")
    if any(manifest.get(flag) is not False for flag in ("test_set_accessed", "test_set_used")):
        raise ValueError(f"stage test flags 必须为 false：{stage_dir}")
    if config.get("updates") != configured_updates or manifest.get("configured_updates") != configured_updates:
        raise ValueError(f"stage updates 与矩阵预算不一致：{stage_dir}")
    if manifest.get("completed_updates") != configured_updates:
        raise ValueError(f"stage 未到达矩阵预算末尾：{stage_dir}")
    if config.get("selection_target_role") != expected_role or manifest.get("selection_target_role") != expected_role:
        raise ValueError(f"stage 选择目标必须是 {expected_role}：{stage_dir}")
    if config.get("training_target_role") != expected_training_target_role or manifest.get(
        "training_target_role"
    ) != expected_training_target_role:
        raise ValueError(f"stage 训练目标必须是 {expected_training_target_role}：{stage_dir}")
    if config.get("test_set_accessed") is not False or config.get("test_set_used") is not False:
        raise ValueError(f"stage config test flags 必须为 false：{stage_dir}")
    if config.get("condition_dim") is not None:
        raise ValueError(f"当前 L1 收敛审查只接受无条件模型：{stage_dir}")
    if any(
        manifest.get("input_fingerprint", {}).get(key) is not None
        for key in ("train_condition_vectors_sha256", "selection_condition_vectors_sha256")
    ):
        raise ValueError(f"当前 L1 收敛审查不接受训练中使用条件向量的阶段：{stage_dir}")
    if config.get("selection_every") != 500:
        raise ValueError(f"收敛审查要求每 500 updates 做一次 selection：{stage_dir}")
    if manifest.get("source_sha256") != _source_hashes():
        raise ValueError(f"stage 当前源码 SHA256 不匹配：{stage_dir}")
    input_fingerprint = manifest.get("input_fingerprint")
    missing_fingerprint_fields = [
        key
        for key, value in expected_input_fingerprint.items()
        if value is None and key != "train_condition_vectors_sha256"
    ]
    if missing_fingerprint_fields:
        raise ValueError(f"预期 L1 输入指纹字段缺失：{stage_dir}")
    if not isinstance(input_fingerprint, dict) or any(
        input_fingerprint.get(key) != value for key, value in expected_input_fingerprint.items()
    ):
        raise ValueError(f"stage 输入/目标指纹与 L1 train/development manifest 不匹配：{stage_dir}")

    config_sha = _sha256_file(config_path)
    manifest_sha = _sha256_file(manifest_path)
    checkpoint_sha = _sha256_file(checkpoint_path)
    if config_sha != manifest.get("config_sha256"):
        raise ValueError(f"stage config SHA256 不匹配：{stage_dir}")
    if checkpoint_sha != manifest.get("checkpoint_sha256", {}).get("best.pt"):
        raise ValueError(f"stage best checkpoint SHA256 不匹配：{stage_dir}")
    expected_freeze = {
        "run_id": stage_dir.name,
        "checkpoint": "checkpoints/best.pt",
        "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    if freeze != expected_freeze:
        raise ValueError(f"stage checkpoint freeze 与当前文件不匹配：{stage_dir}")

    with selection_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"update", "selection_psnr_db", "selection_target_role"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"selection log 缺少必要列：{stage_dir}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"selection log 没有数据行：{stage_dir}")

    updates: list[int] = []
    scores: list[float] = []
    for row in rows:
        try:
            update = int(row["update"])
            score = float(row["selection_psnr_db"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"selection log 数值无效：{stage_dir}") from exc
        if update < 1 or not math.isfinite(score) or row["selection_target_role"] != expected_role:
            raise ValueError(f"selection log 含非法值或角色：{stage_dir}")
        updates.append(update)
        scores.append(score)
    if updates != sorted(set(updates)) or updates[-1] != configured_updates:
        raise ValueError(f"selection updates 必须严格递增且终点等于配置预算：{stage_dir}")
    if updates != list(range(500, configured_updates + 1, 500)):
        raise ValueError(f"selection updates 必须每 500 步连续记录：{stage_dir}")

    start_of_window = configured_updates * 0.75
    tail = [(step, score) for step, score in zip(updates, scores) if step >= start_of_window]
    if len(tail) < 4:
        raise ValueError(f"最终 25% 曲线点少于 4 个：{stage_dir}")
    x = [float(item[0]) for item in tail]
    y = [float(item[1]) for item in tail]
    x_bar = sum(x) / len(x)
    y_bar = sum(y) / len(y)
    denominator = sum((value - x_bar) ** 2 for value in x)
    if denominator <= 0.0:
        raise ValueError(f"最终 25% 曲线的 update 无变化：{stage_dir}")
    slope = sum((step - x_bar) * (score - y_bar) for step, score in zip(x, y)) / denominator
    slope_per_1000 = slope * 1000.0
    return {
        "stage_run_id": stage_dir.name,
        "selection_target_role": expected_role,
        "configured_updates": configured_updates,
        "selection_row_count": len(rows),
        "fit_window_start_update": int(math.ceil(start_of_window)),
        "fit_window_points": len(tail),
        "ols_slope_db_per_1000_updates": slope_per_1000,
        "under_converged": slope_per_1000 > _SLOPE_THRESHOLD_DB_PER_1000,
        "selection_log_sha256": _sha256_file(selection_path),
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "best_checkpoint_sha256": checkpoint_sha,
        "checkpoint_freeze_sha256": _sha256_file(freeze_path),
    }


def analyze_l1_convergence(matrix_dir: str | Path, *, output_json: str | Path | None = None) -> dict[str, Any]:
    root = Path(matrix_dir)
    config_path = root / "matrix_config.json"
    dataset_path = root / "dataset_manifest.json"
    status_path = root / "matrix_status.json"
    results_path = root / "matrix_results.json"
    for path in (config_path, dataset_path, status_path, results_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 L1 矩阵文件：{path}")

    config = _read_json(config_path)
    dataset = _read_json(dataset_path)
    status = _read_json(status_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, list):
        raise ValueError("matrix_results.json 必须为 JSON list")
    if status.get("status") != "complete":
        raise ValueError("只有 complete 的 L1 矩阵可做收敛决策")
    if any(status.get(flag) is not False for flag in ("test_set_accessed", "test_set_used")):
        raise ValueError("matrix test flags 必须为 false")
    if any(dataset.get(flag) is not False for flag in ("test_set_accessed", "test_set_used")):
        raise ValueError("dataset manifest test flags 必须为 false")
    roles = dataset.get("roles", {})
    if set(roles) != {"train", "development"}:
        raise ValueError("收敛决策只接受 train/development 数据角色")
    if roles["train"].get("role") != "train" or roles["development"].get("role") != "development":
        raise ValueError("matrix dataset role namespace 不匹配")
    train_role = roles["train"]
    development_role = roles["development"]
    train_hashes = train_role.get("array_sha256", {})
    development_hashes = development_role.get("array_sha256", {})
    if config.get("training_conditions", {}) != {}:
        raise ValueError("当前 L1 收敛审查只接受空 training_conditions")
    for role_name, role in (("train", train_role), ("development", development_role)):
        conditions = role.get("conditions_per_group")
        if conditions != [{} for _ in role.get("group_ids", [])]:
            raise ValueError(f"L1 {role_name} 组存在条件退化，当前收敛审查仅接受无条件矩阵")
        if role.get("condition_vectors_sha256") != role.get("array_sha256", {}).get("condition_vectors"):
            raise ValueError(f"L1 {role_name} condition-vector 来源哈希与 dataset manifest 不匹配")
    expected_common_fingerprint = {
        "dataset_roles": {
            "train": len(train_role.get("group_ids", [])),
            "development": len(development_role.get("group_ids", [])),
        },
        "train_group_ids_sha256": train_role.get("group_ids_sha256"),
        "development_group_ids_sha256": development_role.get("group_ids_sha256"),
        # 当前六个 L1 模型都不消费条件向量；阶段指纹将该字段记为 None。
        # dataset_manifest 中的来源哈希仍单独校验并由其文件 SHA256 绑定。
        "train_condition_vectors_sha256": None,
        "development_condition_vectors_sha256": development_role.get("condition_vectors_sha256"),
        "train_input_sha256": train_hashes.get("input_lr"),
        "development_input_sha256": development_hashes.get("input_lr"),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    if any(expected_common_fingerprint.get(key) is None for key in (
        "train_group_ids_sha256",
        "development_group_ids_sha256",
        "train_input_sha256",
        "development_input_sha256",
    )) or expected_common_fingerprint["development_condition_vectors_sha256"] is None:
        raise ValueError("dataset manifest 缺少 L1 输入或组身份 SHA256")

    seed = config.get("seed")
    updates = config.get("updates_per_arm")
    arms = config.get("arms")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("matrix seed 必须为整数")
    if isinstance(updates, bool) or not isinstance(updates, int) or updates not in {20_000, 25_000, 30_000}:
        raise ValueError("L1 convergence 更新预算必须为 20k、25k 或 30k")
    if not isinstance(arms, list) or not arms or any(arm not in L1_ARMS for arm in arms):
        raise ValueError("matrix arms 无效")
    if status.get("completed_arms") != arms or [item.get("arm_id") for item in results] != arms:
        raise ValueError("矩阵 completed arms 与结果顺序不匹配")

    stage_reports: list[dict[str, Any]] = []
    for arm in arms:
        run_dir = root / "runs" / f"{arm.lower().replace('-', '_')}_s{seed}"
        architecture, supervision = L1_ARMS[arm]
        target_suffix = "clean" if supervision == "clean" else "noisy_reference"
        if architecture == "DN→SR":
            stage1_dir = run_dir / "stage1_denoiser"
            stage2_dir = run_dir / "stage2_super_resolution"
            stage1_updates = updates // 2
            stage2_updates = updates - stage1_updates
            stage1_manifest = _read_json(stage1_dir / "manifest.json")
            stage1_recorded_selection_hash = stage1_manifest.get("input_fingerprint", {}).get(
                "clean_development_target_sha256"
            )
            stage1_expected_selection_hash = development_hashes.get("clean_lr")
            stage1_legacy_inherited_hash = development_hashes.get("clean_hr")
            if stage1_recorded_selection_hash not in {
                stage1_expected_selection_hash,
                stage1_legacy_inherited_hash,
            }:
                raise ValueError(f"DN→SR stage1 selection target hash 与 development manifest 不符：{stage1_dir}")
            stage1_fingerprint = {
                **expected_common_fingerprint,
                # 早期 Phase L runner 的 stage1 指纹继承了 clean-HR hash，
                # 虽然训练/选择实际使用 clean-LR。允许该已知值并在报告中显式披露。
                "clean_development_target_sha256": stage1_recorded_selection_hash,
                "training_target_sha256": train_hashes.get(f"{target_suffix}_lr"),
                "stage": "LR denoiser",
            }
            report = _selection_slope(
                stage1_dir,
                configured_updates=stage1_updates,
                expected_role="clean_development_lr",
                expected_training_target_role=f"{supervision}_lr_reference",
                expected_input_fingerprint=stage1_fingerprint,
            )
            report["arm_id"] = arm
            report["selection_target_hash_audit"] = {
                "selection_target_role": "clean_development_lr",
                "dataset_target_sha256": stage1_expected_selection_hash,
                "recorded_input_fingerprint_sha256": stage1_recorded_selection_hash,
                "matches_dataset_target": stage1_recorded_selection_hash == stage1_expected_selection_hash,
                "known_legacy_inherited_clean_hr_hash": (
                    stage1_recorded_selection_hash == stage1_legacy_inherited_hash
                    and stage1_recorded_selection_hash != stage1_expected_selection_hash
                ),
            }
            stage_reports.append(report)
            stage1_checkpoint_sha = _sha256_file(stage1_dir / "checkpoints/best.pt")
            if stage1_manifest.get("checkpoint_sha256", {}).get("best.pt") != stage1_checkpoint_sha:
                raise ValueError(f"DN→SR stage1 checkpoint hash 与 manifest 不匹配：{stage1_dir}")
            stage2_fingerprint = {
                **expected_common_fingerprint,
                "clean_development_target_sha256": development_hashes.get("clean_hr"),
                "training_target_sha256": train_hashes.get(f"{target_suffix}_hr"),
                "stage": "HR super-resolution",
                "denoiser_best_checkpoint_sha256": stage1_checkpoint_sha,
            }
            report = _selection_slope(
                stage2_dir,
                configured_updates=stage2_updates,
                expected_role="clean_development_hr",
                expected_training_target_role=f"{supervision}_hr_reference_after_frozen_denoiser",
                expected_input_fingerprint=stage2_fingerprint,
            )
            report["arm_id"] = arm
            stage_reports.append(report)
        else:
            expected_fingerprint = {
                **expected_common_fingerprint,
                "clean_development_target_sha256": development_hashes.get("clean_hr"),
                "training_target_sha256": train_hashes.get(f"{target_suffix}_hr"),
            }
            report = _selection_slope(
                run_dir,
                configured_updates=updates,
                expected_role="clean_development_hr",
                expected_training_target_role=f"{supervision}_hr_target",
                expected_input_fingerprint=expected_fingerprint,
            )
            report["arm_id"] = arm
            stage_reports.append(report)

    any_under = any(row["under_converged"] for row in stage_reports)
    if any_under and updates < _MAX_UPDATES:
        next_budget = min(updates + _EXTENSION_BLOCK, _MAX_UPDATES)
        decision = "RERUN_ALL_PAIRED_ARMS_AT_NEXT_COMMON_BUDGET"
        next_updates: int | None = next_budget
    elif any_under:
        decision = "MAX_BUDGET_REACHED_STILL_UNDER_CONVERGED"
        next_updates = None
    else:
        decision = "CONVERGED_AT_CURRENT_COMMON_BUDGET"
        next_updates = None

    report = {
        "status": "complete",
        "decision": decision,
        "current_common_updates_per_arm": updates,
        "next_common_updates_per_arm": next_updates,
        "slope_threshold_db_per_1000_updates": _SLOPE_THRESHOLD_DB_PER_1000,
        "fit_rule": "OLS over selection points in the final 25% of each stage's configured clean-development update range",
        "stage_reports": stage_reports,
        "matrix_config_sha256": _sha256_file(config_path),
        "dataset_manifest_sha256": _sha256_file(dataset_path),
        "matrix_status_sha256": _sha256_file(status_path),
        "matrix_results_sha256": _sha256_file(results_path),
        "convergence_script_sha256": _sha256_file(Path(__file__)),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    if output_json is not None:
        output = Path(output_json)
        if output.exists():
            raise FileExistsError(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按冻结规则计算 Phase L L1 development 收敛斜率")
    parser.add_argument("--matrix-dir", required=True, help="complete 的 L1 matrix run 目录")
    parser.add_argument("--output-json", default=None, help="唯一收敛决策 JSON 路径")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    report = analyze_l1_convergence(args.matrix_dir, output_json=args.output_json)
    print(f"收敛决策：{report['decision']}")
    if report["next_common_updates_per_arm"] is not None:
        print(f"下一预算：每臂 {report['next_common_updates_per_arm']} updates")
    print(f"评估阶段数：{len(report['stage_reports'])}；test flags 均为 false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
