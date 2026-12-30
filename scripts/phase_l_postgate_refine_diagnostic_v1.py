"""冻结L6 checkpoint在全新合成development组上的post-gate诊断。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from scripts import phase_l_data
from scripts.phase_l_l6_formal_v1 import (
    METHOD_IDS,
    OUTPUT_DIR as DEFAULT_TRAINING_DIR,
    _audit_all_checkpoints,
    _evaluate_bundle,
    _l6_condition_vector,
    _load_model_bundle,
    _read_json,
    _sha256,
    _write_csv,
)
from scripts.phase_l_runner import array_sha256
from scripts.phase_l_training import _source_hashes as _training_source_hashes


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/phase_l/phase_l_postgate_refine_diagnostic_v1e.json"
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "experiments/phase_l_robust_noisy_supervision_20261216/"
    / "l6_postgate_diagnostic_20261230_v1e"
)
FROZEN_STATUS = "FROZEN_BEFORE_COMPLETING_MATRIX_AFTER_PARTIAL_BUNDLE_ACCESS"
ROLE = "development_l6_postgate"
ROLE_RANGE = (1_010_001_280, 1_010_001_536)
CONDITION_SPECS = (
    ("nominal", 4, 0.8, 1.0),
    ("looks_1", 1, 0.8, 1.0),
    ("scale_0p6", 4, 0.8, 0.6),
    ("looks_1_scale_0p6", 1, 0.8, 0.6),
)
PAIRED_SEEDS = (20261222, 20261223, 20261224)
BOOTSTRAP_SEED = 20261230
BOOTSTRAP_REPLICATES = 5000
FIXED_BATCH_SIZE = 64
SOURCE_PATHS = (
    "scripts/phase_l_postgate_refine_diagnostic_v1.py",
    "scripts/phase_l_data.py",
    "scripts/phase_l_l6_formal_v1.py",
    "scripts/phase_l_runner.py",
    "scripts/phase_l_training.py",
    "scripts/phase_l_models.py",
    "scripts/phase_l_metrics.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def source_sha256() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in SOURCE_PATHS}


def validate_parent_cohort_access(
    protocol: Mapping[str, Any], current_cohort: Mapping[str, Any]
) -> dict[str, str]:
    """确认当前栅格值与先前失败运行登记的队列逐条件一致。"""
    parent = protocol["prior_cohort_access"]
    parent_dir = ROOT / parent["output_directory"]
    expected_files = {
        "run_manifest.json": parent["run_manifest_sha256"],
        "checkpoint_preflight.json": parent["checkpoint_preflight_sha256"],
        "cohort_manifest.json": parent["cohort_manifest_sha256"],
    }
    if "baseline_per_group_metrics_sha256" in parent:
        expected_files["baseline_per_group_metrics.csv"] = parent[
            "baseline_per_group_metrics_sha256"
        ]
    if "partial_model_metrics_sha256" in parent:
        expected_files["per_group_metrics.csv"] = parent["partial_model_metrics_sha256"]
    for name, expected_hash in expected_files.items():
        path = parent_dir / name
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"parent v1b证据文件缺失或SHA异常：{name}")

    run_manifest = _read_json(parent_dir / "run_manifest.json")
    if (
        run_manifest.get("status") != "failed_resumable"
        or run_manifest.get("new_development_accessed") is not True
        or run_manifest.get("completed_bundles") != []
        or run_manifest.get("test_set_accessed") is not False
        or run_manifest.get("test_set_used") is not False
        or run_manifest.get("original_l6_evaluation_read_by_this_run") is not False
        or run_manifest.get("original_l6_stress_read_by_this_run") is not False
    ):
        raise ValueError("parent失败记录显示sealed flag或bundle状态异常")
    if "partial_bundle" in parent:
        failure = run_manifest.get("last_failure", {})
        if (
            run_manifest.get("model_prediction_started") is not True
            or failure.get("exception_type") != "ValueError"
            or "dict contains fields not in fieldnames" not in failure.get("message", "")
        ):
            raise ValueError("parent partial bundle的writer失败边界与协议不符")
        partial_rows = _read_csv(parent_dir / "per_group_metrics.csv")
        expected_partial = parent["partial_bundle"]
        if len(partial_rows) != int(expected_partial["persisted_row_count"]):
            raise ValueError("parent partial metrics row count与协议不符")
        for row in partial_rows:
            if (
                row.get("method_id") != expected_partial["method_id"]
                or int(row.get("seed", -1)) != int(expected_partial["seed"])
                or row.get("condition_id") != expected_partial["condition_id"]
                or int(row.get("group_id", -1)) != int(expected_partial["first_group_id"])
                or row.get("test_set_accessed", "").lower() != "false"
                or row.get("test_set_used", "").lower() != "false"
            ):
                raise ValueError("parent partial metrics metadata/test flags与协议不符")
    if "baseline_per_group_metrics_sha256" in parent:
        if run_manifest.get("baseline_per_group_metrics_sha256") != parent[
            "baseline_per_group_metrics_sha256"
        ]:
            raise ValueError("parent baseline CSV SHA未绑定到失败run manifest")
        baseline_rows = _read_csv(parent_dir / "baseline_per_group_metrics.csv")
        expected_conditions = {item["condition_id"] for item in protocol["conditions"]}
        if (
            len(baseline_rows) != (ROLE_RANGE[1] - ROLE_RANGE[0]) * len(expected_conditions) * 2
            or {row["method_id"] for row in baseline_rows} != {"bicubic", "lee_bicubic"}
            or {row["condition_id"] for row in baseline_rows} != expected_conditions
            or {int(row["group_id"]) for row in baseline_rows} != set(current_cohort["group_ids"])
            or any(
                row["test_set_accessed"].lower() != "false"
                or row["test_set_used"].lower() != "false"
                for row in baseline_rows
            )
        ):
            raise ValueError("parent baseline CSV覆盖或test flags异常")
    for name in parent["model_output_files_absent"]:
        if (parent_dir / name).exists():
            raise ValueError(f"parent v1b不应含模型/指标产物：{name}")

    parent_cohort = _read_json(parent_dir / "cohort_manifest.json")
    if (
        parent_cohort.get("role") != ROLE
        or parent_cohort.get("group_id_range") != list(ROLE_RANGE)
        or parent_cohort.get("group_count") != ROLE_RANGE[1] - ROLE_RANGE[0]
        or parent_cohort.get("group_ids") != current_cohort.get("group_ids")
        or parent_cohort.get("scene_type_counts") != current_cohort.get("scene_type_counts")
        or parent_cohort.get("source_generator_sha256")
        != current_cohort.get("source_generator_sha256")
        or parent_cohort.get("test_set_accessed") is not False
        or parent_cohort.get("test_set_used") is not False
    ):
        raise ValueError("parent cohort与当前cohort role/group/source不一致")
    parent_conditions = parent_cohort.get("conditions", {})
    current_conditions = current_cohort.get("conditions", {})
    if set(parent_conditions) != set(current_conditions):
        raise ValueError("parent与当前condition集合不一致")
    pixel_hash_mapping = parent.get(
        "array_hash_mapping",
        {
            "group_ids": "group_ids",
            "input_lr": "input_lr_pixel_values",
            "clean_hr": "clean_hr_pixel_values",
            "condition_vectors": "condition_vectors",
        },
    )
    for condition_id in current_conditions:
        previous = parent_conditions[condition_id]
        current = current_conditions[condition_id]
        previous_hashes = previous.get("array_sha256", {})
        current_hashes = current.get("array_sha256", {})
        if any(
            previous_hashes.get(old_key) != current_hashes.get(new_key)
            for old_key, new_key in pixel_hash_mapping.items()
        ):
            raise ValueError(f"当前重新生成像元值与parent cohort不一致：{condition_id}")
        if previous.get("conditions_per_group_sha256") != current.get("conditions_per_group_sha256"):
            raise ValueError(f"当前条件元数据与parent cohort不一致：{condition_id}")
    return {
        "parent_run_manifest_sha256": expected_files["run_manifest.json"],
        "parent_checkpoint_preflight_sha256": expected_files["checkpoint_preflight.json"],
        "parent_cohort_manifest_sha256": expected_files["cohort_manifest.json"],
        "parent_partial_model_metrics_sha256": expected_files.get("per_group_metrics.csv"),
    }


def register_postgate_role() -> tuple[int, ...]:
    """仅在当前进程扩展namespace，避免改写已冻结L6训练源码。"""
    start, stop = ROLE_RANGE
    ranges = phase_l_data.PHASE_L_GROUP_RANGES
    if ROLE in ranges and ranges[ROLE] != ROLE_RANGE:
        raise ValueError("post-gate role已注册为不同范围")
    for existing_role, (existing_start, existing_stop) in ranges.items():
        if existing_role == ROLE:
            continue
        if max(start, existing_start) < min(stop, existing_stop):
            raise ValueError(f"新development group range与{existing_role}重叠")
    ranges[ROLE] = ROLE_RANGE
    ids = phase_l_data.phase_l_group_ids(ROLE)
    if len(ids) != 256 or len(set(ids)) != len(ids):
        raise ValueError("post-gate development cohort必须为256个唯一group ID")
    if any(phase_l_data.phase_l_role(group_id) != ROLE for group_id in ids):
        raise ValueError("post-gate group role round-trip失败")
    return ids


def validate_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("status") != FROZEN_STATUS:
        raise ValueError("post-gate v1e writer修订未冻结在补齐矩阵前")
    data_role = protocol.get("data_role", {})
    if data_role.get("role") != ROLE or tuple(data_role.get("group_id_range", ())) != ROLE_RANGE:
        raise ValueError("post-gate role/range与runner不一致")
    if data_role.get("group_count") != ROLE_RANGE[1] - ROLE_RANGE[0]:
        raise ValueError("post-gate cohort规模与冻结协议不一致")
    if data_role.get("pixel_access_before_freeze") is not True:
        raise ValueError("v1d必须披露parent cohort与baseline已在先前尝试中访问")
    models = protocol.get("models", {})
    if tuple(models.get("method_ids", ())) != tuple(METHOD_IDS):
        raise ValueError("正式方法集合与L6 frozen matrix不一致")
    if tuple(models.get("paired_seeds", ())) != PAIRED_SEEDS:
        raise ValueError("paired seed集合与L6 frozen matrix不一致")
    observed_conditions = tuple(
        (
            str(item.get("condition_id")),
            int(item.get("looks", -1)),
            float(item.get("psf_sigma", -1.0)),
            float(item.get("intensity_scale", -1.0)),
        )
        for item in protocol.get("conditions", ())
    )
    if observed_conditions != CONDITION_SPECS:
        raise ValueError("post-gate四个诊断条件与源代码冻结定义不一致")
    execution = protocol.get("execution", {})
    if int(execution.get("batch_size", -1)) != FIXED_BATCH_SIZE:
        raise ValueError("post-gate batch size与源代码冻结定义不一致")
    analysis = protocol.get("analysis", {})
    if (
        int(analysis.get("bootstrap_seed", -1)) != BOOTSTRAP_SEED
        or int(analysis.get("bootstrap_replicates", -1)) != BOOTSTRAP_REPLICATES
        or analysis.get("paired_unit")
        != "先对同一group内三个paired seeds的差值等权平均，再按256个group有放回bootstrap。"
    ):
        raise ValueError("paired bootstrap设置与源代码冻结定义不一致")
    if analysis.get("formal_gate") is not None or analysis.get("model_selection") is not False:
        raise ValueError("post-gate诊断不得设置晋级门或模型选择")
    if protocol.get("l6_source_closure_rule") != (
        "外层与各stage分别逐项匹配当前源码，并核对共同路径；不要求两份清单的职责范围完全相同。"
    ):
        raise ValueError("L6源码闭合规则与已审计的分层source closure不一致")
    flags = protocol.get("sealed_flags", {})
    if any(flags.get(key) is not False for key in (
        "new_development_accessed",
        "original_l6_evaluation_read_by_this_run",
        "original_l6_stress_read_by_this_run",
        "test_set_accessed",
        "test_set_used",
    )):
        raise ValueError("post-gate协议sealed flags必须为false")
    if (
        flags.get("parent_cohort_accessed_by_v1b") is not True
        or flags.get("parent_baseline_evaluated_by_v1c") is not True
        or flags.get("parent_partial_bundle_accessed_by_v1d") is not True
    ):
        raise ValueError("v1e必须披露parent cohort、baseline和partial bundle访问")
    expected_sources = protocol.get("source_sha256")
    if expected_sources != source_sha256():
        raise ValueError("post-gate runner或其依赖源码SHA与冻结protocol不一致")
    return protocol


def build_diagnostic_banks(protocol: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """生成四个预登记条件；不写入输入或预测像元payload。"""
    ids = register_postgate_role()
    banks: dict[str, dict[str, Any]] = {}
    clean_hash: str | None = None
    for condition in protocol["conditions"]:
        raw = phase_l_data.make_phase_l_bank(
            ROLE,
            reference_count=1,
            group_ids=ids,
            looks=int(condition["looks"]),
            psf_sigma=float(condition["psf_sigma"]),
            intensity_scale=1.0,
        )
        clean_hr_pixels = np.ascontiguousarray(raw["clean_hr"], dtype=np.float32)
        current_clean_hash = array_sha256(clean_hr_pixels)
        if clean_hash is None:
            clean_hash = current_clean_hash
        elif current_clean_hash != clean_hash:
            raise ValueError("四个输入条件的clean synthetic target不一致")
        input_lr_pixels = np.ascontiguousarray(
            np.asarray(raw["input_lr"], dtype=np.float32) * np.float32(condition["intensity_scale"])
        )
        clean_hr = np.ascontiguousarray(clean_hr_pixels[:, None, :, :])
        input_lr = np.ascontiguousarray(input_lr_pixels[:, None, :, :])
        condition_vectors = np.stack(
            [
                _l6_condition_vector(
                    looks=int(condition["looks"]),
                    scale=float(condition["intensity_scale"]),
                )
                for _ in ids
            ],
            axis=0,
        ).astype(np.float32, copy=False)
        observed_reference_correlation = raw["reference_noise_correlation_observed"][0]
        observed_reference_correlation = (
            float(observed_reference_correlation)
            if np.isfinite(observed_reference_correlation)
            else None
        )
        conditions_per_group = [
            {
                "stratum_id": str(condition["condition_id"]),
                "condition_id": str(condition["condition_id"]),
                "looks": int(condition["looks"]),
                "psf_sigma": float(condition["psf_sigma"]),
                "intensity_scale": float(condition["intensity_scale"]),
                "input_noise_spatial_sigma": 0.0,
                "input_reference_noise_correlation": 0.0,
                "reference_noise_correlation": 0.0,
                "input_reference_noise_correlation_observed": float(
                    raw["input_reference_noise_correlation_observed"][0]
                ),
                "reference_noise_correlation_observed": observed_reference_correlation,
                "input_noise_spatial_lag1_observed": float(
                    raw["input_noise_spatial_lag1_observed"][0]
                ),
            }
            for _ in ids
        ]
        banks[str(condition["condition_id"])] = {
            "role": ROLE,
            "group_ids": np.asarray(ids, dtype=np.int64),
            "input_lr": input_lr,
            "clean_hr": clean_hr,
            "condition_vectors": np.ascontiguousarray(condition_vectors),
            "scene_types": np.asarray(raw["scene_types"]),
            "conditions_per_group": conditions_per_group,
            "array_sha256": {
                "group_ids": array_sha256(np.asarray(ids, dtype=np.int64)),
                "input_lr": array_sha256(input_lr),
                "clean_hr": array_sha256(clean_hr),
                "clean_hr_pixel_values": current_clean_hash,
                "condition_vectors": array_sha256(condition_vectors),
                "input_lr_pixel_values": array_sha256(input_lr_pixels),
            },
        }
        if input_lr.shape != (len(ids), 1, 64, 64) or clean_hr.shape != (len(ids), 1, 128, 128):
            raise ValueError("诊断模型bank必须显式包含单通道维和固定LR/HR尺寸")
        del raw
    return banks


def _append_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("拒绝追加空结果CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    incoming_fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in incoming_fields:
                incoming_fields.append(field)
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream), None)
        if not header:
            raise ValueError(f"现有CSV缺少header：{path}")
        fields = [*header, *(field for field in incoming_fields if field not in header)]
        if len(fields) != len(header):
            old_rows = _read_csv(path)
            temporary = path.with_name(path.name + ".part")
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                writer.writerows({field: row.get(field, "") for field in fields} for row in old_rows)
                writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            return
    else:
        fields = incoming_fields
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        if path.stat().st_size == 0:
            writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
        stream.flush()
        os.fsync(stream.fileno())


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_group_bootstrap(
    rows: Sequence[Mapping[str, Any]],
    *,
    method_a: str,
    method_b: str,
    condition_id: str,
    metric: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """先对每组的三个paired seeds等权平均，再按group bootstrap。"""
    values: dict[tuple[int, int, str], float] = {}
    for row in rows:
        if row["condition_id"] != condition_id or row["method_id"] not in {method_a, method_b}:
            continue
        key = (int(row["group_id"]), int(row["seed"]), str(row["method_id"]))
        value = float(row[metric])
        if not np.isfinite(value) or key in values:
            raise ValueError("paired diagnostic输入含重复键或非有限指标")
        values[key] = value
    group_ids = sorted({key[0] for key in values})
    paired_group_differences: list[float] = []
    for group_id in group_ids:
        seed_differences = []
        for paired_seed in PAIRED_SEEDS:
            key_a = (group_id, paired_seed, method_a)
            key_b = (group_id, paired_seed, method_b)
            if key_a not in values or key_b not in values:
                raise ValueError("paired diagnostic缺少method/seed/group配对")
            seed_differences.append(values[key_a] - values[key_b])
        paired_group_differences.append(float(np.mean(seed_differences, dtype=np.float64)))
    array = np.asarray(paired_group_differences, dtype=np.float64)
    if array.size != ROLE_RANGE[1] - ROLE_RANGE[0]:
        raise ValueError("paired bootstrap要求完整256个post-gate groups")
    point = float(array.mean(dtype=np.float64))
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(array, size=(replicates, array.size), replace=True).mean(axis=1)
    return {
        "method_a": method_a,
        "method_b": method_b,
        "condition_id": condition_id,
        "metric": metric,
        "paired_group_count": int(array.size),
        "paired_seed_count": 3,
        "point_estimate": point,
        "bootstrap_p05": float(np.quantile(bootstrap, 0.05)),
        "bootstrap_p95": float(np.quantile(bootstrap, 0.95)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
    }


def baseline_maps_from_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    condition_ids: Sequence[str],
    group_ids: Sequence[int],
) -> dict[str, dict[int, dict[str, float]]]:
    """从已hash固定的baseline CSV恢复模型评价所需的逐组指标映射。"""
    methods = ("bicubic", "lee_bicubic")
    expected_conditions = set(condition_ids)
    expected_group_ids = set(int(value) for value in group_ids)
    expected_keys = {
        (condition_id, group_id, method_id)
        for condition_id in expected_conditions
        for group_id in expected_group_ids
        for method_id in methods
    }
    if len(rows) != len(expected_keys):
        raise ValueError("复用baseline CSV的逐组行数不完整")
    metadata_fields = {
        "cohort", "group_id", "scene_type", "stratum_id", "looks", "psf_sigma",
        "intensity_scale", "input_noise_spatial_sigma", "input_reference_noise_correlation",
        "reference_noise_correlation", "seed", "test_set_accessed", "test_set_used",
        "method_id", "condition_id",
    }
    result: dict[str, dict[int, dict[str, float]]] = {
        condition_id: {} for condition_id in expected_conditions
    }
    seen: set[tuple[str, int, str]] = set()
    for row in rows:
        condition_id = str(row["condition_id"])
        group_id = int(row["group_id"])
        method_id = str(row["method_id"])
        key = (condition_id, group_id, method_id)
        if key not in expected_keys or key in seen:
            raise ValueError("复用baseline CSV含未知或重复group/method/condition键")
        if row["test_set_accessed"].lower() != "false" or row["test_set_used"].lower() != "false":
            raise ValueError("复用baseline CSV的test flags异常")
        seen.add(key)
        metrics: dict[str, float] = {}
        for metric_name, raw_value in row.items():
            if metric_name in metadata_fields or raw_value == "":
                continue
            try:
                value = float(raw_value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(value):
                raise ValueError("复用baseline CSV含非有限指标")
            metrics[f"{method_id}_{metric_name}"] = value
        if not metrics:
            raise ValueError("复用baseline CSV缺少数值指标")
        result[condition_id].setdefault(group_id, {}).update(metrics)

    if seen != expected_keys:
        raise ValueError("复用baseline CSV的group/method/condition覆盖不完整")
    for by_group in result.values():
        if set(by_group) != expected_group_ids:
            raise ValueError("复用baseline CSV的group覆盖不完整")
        for metrics in by_group.values():
            bicubic_names = {
                name.removeprefix("bicubic_")
                for name in metrics
                if name.startswith("bicubic_")
            }
            lee_names = {
                name.removeprefix("lee_bicubic_")
                for name in metrics
                if name.startswith("lee_bicubic_")
            }
            if not bicubic_names or bicubic_names != lee_names:
                raise ValueError("复用baseline CSV的两种baseline指标字段不对称")
    return result


def _summaries(rows: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conditions = [str(item["condition_id"]) for item in protocol["conditions"]]
    metrics = ("psnr_db", "ssim", "rmse", "mae")
    method_summaries: list[dict[str, Any]] = []
    for method_id in METHOD_IDS:
        for condition_id in conditions:
            selected = [
                row for row in rows
                if row["method_id"] == method_id and row["condition_id"] == condition_id
            ]
            if len(selected) != 256 * 3:
                raise ValueError(f"{method_id}/{condition_id}结果数不完整")
            item: dict[str, Any] = {
                "method_id": method_id,
                "condition_id": condition_id,
                "group_count": len({int(row["group_id"]) for row in selected}),
                "paired_seed_count": len({int(row["seed"]) for row in selected}),
            }
            for metric in metrics:
                values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("方法汇总遇到非有限指标")
                item[f"{metric}_mean"] = float(values.mean())
                item[f"{metric}_std"] = float(values.std(ddof=1))
            method_summaries.append(item)

    comparisons = (
        ("edsr_noisy_m1", "edsr_clean_m1"),
        ("dnsr_noisy_m1", "dnsr_clean_m1"),
        ("edsr_noisy_m8_randomized", "edsr_noisy_m8_fixed"),
        ("edsr_noisy_m8_conditioned", "edsr_noisy_m8_fixed"),
    )
    bootstrap_cfg = protocol["analysis"]
    paired: list[dict[str, Any]] = []
    sequence = 0
    for condition_id in conditions:
        for method_a, method_b in comparisons:
            paired.append(
                paired_group_bootstrap(
                    rows,
                    method_a=method_a,
                    method_b=method_b,
                    condition_id=condition_id,
                    metric="psnr_db",
                    seed=int(bootstrap_cfg["bootstrap_seed"]) + sequence,
                    replicates=int(bootstrap_cfg["bootstrap_replicates"]),
                )
            )
            sequence += 1
    return method_summaries, paired


def _draw_diagnostic_figure(
    output: Path,
    paired_rows: Sequence[Mapping[str, Any]],
    *,
    script_sha256: str,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    condition_order = ("nominal", "looks_1", "scale_0p6", "looks_1_scale_0p6")
    comparisons = (
        ("edsr_noisy_m1", "edsr_clean_m1", "EDSR noisy-M1 − clean-M1"),
        ("dnsr_noisy_m1", "dnsr_clean_m1", "DN→SR noisy-M1 − clean-M1"),
        ("edsr_noisy_m8_randomized", "edsr_noisy_m8_fixed", "M8 randomized − fixed"),
        ("edsr_noisy_m8_conditioned", "edsr_noisy_m8_fixed", "M8 conditioned − fixed"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    panels = ((axes[0], comparisons[:2]), (axes[1], comparisons[2:]))
    x = np.arange(len(condition_order), dtype=np.float64)
    for axis, panel_comparisons in panels:
        for method_a, method_b, label in panel_comparisons:
            selected = [
                next(
                    row for row in paired_rows
                    if row["method_a"] == method_a
                    and row["method_b"] == method_b
                    and row["condition_id"] == condition
                )
                for condition in condition_order
            ]
            means = np.asarray([float(row["point_estimate"]) for row in selected])
            lower = means - np.asarray([float(row["bootstrap_p05"]) for row in selected])
            upper = np.asarray([float(row["bootstrap_p95"]) for row in selected]) - means
            axis.errorbar(x, means, yerr=np.vstack([lower, upper]), marker="o", capsize=3, label=label)
        axis.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
        axis.set_xticks(x, ("nominal", "looks=1", "scale=0.6", "combined"))
        axis.set_ylabel("配对 ΔPSNR (dB)")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(fontsize=8)
    axes[0].set_title("单参考 noisy-M1")
    axes[1].set_title("多参考 M8")
    fig.suptitle("全新合成 development 组上的冻结 checkpoint 诊断")
    png = output / "paired_diagnostic.png"
    pdf = output / "paired_diagnostic.pdf"
    fig.savefig(png, dpi=180, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    return {
        "title_zh": "L6 post-gate新development诊断图",
        "interpretation_zh": "探索性bootstrap描述，不构成正式gate，也不用于模型选择。",
        "generator_sha256": script_sha256,
        "font_path": str(font_path) if font_path.is_file() else None,
        "font_sha256": sha256_file(font_path) if font_path.is_file() else None,
        "outputs": {png.name: sha256_file(png), pdf.name: sha256_file(pdf)},
        "test_set_accessed": False,
        "test_set_used": False,
    }


def _validate_resume(output: Path, protocol_hash: str, sources: Mapping[str, str]) -> dict[str, Any]:
    manifest = _read_json(output / "run_manifest.json")
    if manifest.get("protocol_sha256") != protocol_hash or manifest.get("source_sha256") != dict(sources):
        raise ValueError("resume protocol/source fingerprint与首次运行不一致")
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError("resume run manifest中的test flags异常")
    return manifest


def run_diagnostic(
    *,
    training_dir: str | Path = DEFAULT_TRAINING_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    device: str = "cuda",
    batch_size: int = 64,
    resume: bool = False,
) -> dict[str, Any]:
    protocol = validate_protocol()
    protocol_hash = sha256_file(PROTOCOL_PATH)
    sources = source_sha256()
    training_root = Path(training_dir)
    output = Path(output_dir)
    execution = protocol["execution"]
    if batch_size != int(execution["batch_size"]):
        raise ValueError("batch_size必须与冻结post-gate protocol一致")
    if not device.startswith(str(execution["device"]).lower()):
        raise ValueError("device必须符合冻结post-gate protocol")
    expected_training_root = ROOT / protocol["models"]["checkpoint_source"]
    expected_output = ROOT / execution["unique_output_directory"]
    if Path(training_dir).resolve() != expected_training_root.resolve():
        raise ValueError("training_dir与冻结L6 checkpoint路径不一致")
    if Path(output_dir).resolve() != expected_output.resolve():
        raise ValueError("output_dir与冻结唯一post-gate输出路径不一致")
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("冻结诊断请求CUDA但当前执行环境不可见")
    if device.startswith("cuda"):
        device_obj = torch.device(device)
        torch.cuda.set_device(device_obj)
    else:
        device_obj = torch.device(device)
    free_bytes = shutil.disk_usage(output.parent if output.parent.exists() else ROOT).free
    minimum_free = int(execution["minimum_free_disk_bytes"])
    if free_bytes < minimum_free:
        raise OSError(f"post-gate诊断要求至少{minimum_free} bytes空闲磁盘")

    output_exists = output.exists()
    if output_exists and not resume:
        raise FileExistsError(f"post-gate诊断输出已存在，拒绝覆盖：{output}")
    if not output_exists and resume:
        raise FileNotFoundError(f"找不到可恢复post-gate诊断目录：{output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    if resume:
        run_manifest = _validate_resume(output, protocol_hash, sources)
    else:
        if any(output.iterdir()):
            raise FileExistsError(f"post-gate诊断输出目录非空：{output}")
        run_manifest = {
            "protocol_sha256": protocol_hash,
            "source_sha256": dict(sources),
            "training_dir": str(training_root),
            "status": "checkpoint_preflight",
            "new_development_accessed": False,
            "model_evaluation_started": False,
            "model_prediction_started": False,
            "original_l6_evaluation_read_by_this_run": False,
            "original_l6_stress_read_by_this_run": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "completed_bundles": [],
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "device": str(device_obj),
                "gpu_name": torch.cuda.get_device_name(device_obj) if device_obj.type == "cuda" else None,
                "gpu_total_bytes": torch.cuda.get_device_properties(device_obj).total_memory
                if device_obj.type == "cuda" else None,
                "disk_free_bytes_before": int(free_bytes),
            },
            "command": sys.argv,
        }
        write_json(manifest_path, run_manifest)

    try:
        training_manifest = _read_json(training_root / "training_manifest.json")
        if training_manifest.get("status") != "checkpoints_frozen":
            raise ValueError("L6 training manifest不再是frozen状态")
        if training_manifest.get("test_set_accessed") is not False or training_manifest.get("test_set_used") is not False:
            raise ValueError("L6 original training manifest test flags异常")
        l6_protocol_path = ROOT / protocol["l6_protocol_path"]
        if (
            training_manifest.get("protocol_sha256") != protocol["l6_protocol_sha256"]
            or sha256_file(l6_protocol_path) != protocol["l6_protocol_sha256"]
        ):
            raise ValueError("L6正式协议SHA与post-gate协议不一致")
        outer_source_hashes = training_manifest.get("source_sha256")
        if not isinstance(outer_source_hashes, dict) or not outer_source_hashes:
            raise ValueError("L6外层矩阵source manifest缺失")
        for relative_path, expected_hash in outer_source_hashes.items():
            source_path = ROOT / relative_path
            if not source_path.is_file() or sha256_file(source_path) != expected_hash:
                raise ValueError(f"L6外层矩阵源码SHA不匹配：{relative_path}")
        closure = _read_json(training_root / "checkpoint_closure_audit.json")
        if closure.get("status") != "complete" or closure.get("run_count") != 21:
            raise ValueError("L6全矩阵closure audit未通过")
        if (
            closure.get("source_closure_rule") != protocol["l6_source_closure_rule"]
            or closure.get("original_runner_audit_issue")
            != protocol["l6_original_runner_audit_issue"]
        ):
            raise ValueError("L6 checkpoint audit的原runner问题/分层闭合规则与协议不一致")
        expected_l6_artifacts = protocol.get("l6_artifacts_sha256", {})
        actual_l6_artifacts = {
            "training_manifest.json": sha256_file(training_root / "training_manifest.json"),
            "checkpoint_closure_audit.json": sha256_file(
                training_root / "checkpoint_closure_audit.json"
            ),
        }
        if expected_l6_artifacts != actual_l6_artifacts:
            raise ValueError("L6冻结manifest/audit SHA与post-gate协议不一致")
        if closure.get("all_checkpoints_sha256") != training_manifest.get("all_checkpoints_sha256"):
            raise ValueError("独立closure audit与冻结training manifest checkpoint映射不一致")
        checkpoint_records = _audit_all_checkpoints(
            training_root,
            training_manifest,
            _training_source_hashes(),
        )
        expected_checkpoint_records = training_manifest.get("all_checkpoints_sha256", {})
        if len(checkpoint_records) != 21 or set(checkpoint_records) != set(expected_checkpoint_records):
            raise ValueError("L6 checkpoint preflight未覆盖21个run")
        stage_count = sum(len(stages) for stages in checkpoint_records.values())
        if stage_count != int(protocol["models"]["expected_stage_count"]):
            raise ValueError("L6 checkpoint preflight stage数量与冻结矩阵不一致")
        for run_key, actual_stages in checkpoint_records.items():
            expected_stages = expected_checkpoint_records[run_key]
            if len(actual_stages) != len(expected_stages):
                raise ValueError(f"L6 checkpoint stage数量与冻结映射不一致：{run_key}")
            for actual, expected in zip(actual_stages, expected_stages):
                if any(
                    actual.get(field) != expected.get(field)
                    for field in ("stage", "checkpoint_sha256", "config_sha256", "manifest_sha256")
                ):
                    raise ValueError(f"L6 checkpoint/config/manifest freeze与审计映射不一致：{run_key}")
        run_manifest["source_training_manifest_sha256"] = sha256_file(
            training_root / "training_manifest.json"
        )
        run_manifest["source_checkpoint_closure_audit_sha256"] = sha256_file(
            training_root / "checkpoint_closure_audit.json"
        )
        write_json(
            output / "checkpoint_preflight.json",
            {
                "status": "complete",
                "run_count": len(checkpoint_records),
                "checkpoint_records": checkpoint_records,
                "original_test_set_accessed": False,
                "original_test_set_used": False,
            },
        )

        run_manifest["status"] = "new_development_generation_started"
        run_manifest["new_development_accessed"] = True
        run_manifest["cohort_pixel_access_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write_json(manifest_path, run_manifest)
        banks = build_diagnostic_banks(protocol)
        cohort_manifest = {
            "role": ROLE,
            "group_id_range": list(ROLE_RANGE),
            "group_count": 256,
            "group_ids": list(range(*ROLE_RANGE)),
            "scene_type_counts": {
                str(name): int(count)
                for name, count in zip(
                    *np.unique(next(iter(banks.values()))["scene_types"], return_counts=True)
                )
            },
            "conditions": {
                condition_id: {
                    "array_sha256": bank["array_sha256"],
                    "conditions_per_group_sha256": hashlib.sha256(
                        json.dumps(
                            bank["conditions_per_group"],
                            sort_keys=True,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode("utf-8")
                    ).hexdigest(),
                }
                for condition_id, bank in banks.items()
            },
            "source_generator_sha256": sources["scripts/phase_l_data.py"],
            "test_set_accessed": False,
            "test_set_used": False,
        }
        parent_cohort_evidence = validate_parent_cohort_access(protocol, cohort_manifest)
        cohort_path = output / "cohort_manifest.json"
        if resume and cohort_path.exists():
            if _read_json(cohort_path) != cohort_manifest:
                raise ValueError("resume重生成cohort hash与首轮不同")
        else:
            write_json(cohort_path, cohort_manifest)
        run_manifest["cohort_manifest_sha256"] = sha256_file(cohort_path)
        run_manifest["parent_cohort_validation"] = parent_cohort_evidence
        write_json(manifest_path, run_manifest)

        metrics_path = output / "per_group_metrics.csv"
        runtime_path = output / "runtime_and_cost.csv"
        baseline_path = output / "baseline_per_group_metrics.csv"
        completed = set(run_manifest.get("completed_bundles", []))
        if resume:
            existing_metrics = _read_csv(metrics_path)
            counts: dict[str, int] = {}
            for row in existing_metrics:
                key = f"{row['method_id']}_s{row['seed']}:{row['condition_id']}"
                counts[key] = counts.get(key, 0) + 1
            if any(counts.get(key, 0) != 256 for key in completed):
                raise ValueError("resume completed bundle的逐组行数不完整")
            if any(key not in completed for key in counts):
                raise ValueError("resume逐组CSV含未登记/不完整bundle；保留失败证据并停止")
            existing_runtime = _read_csv(runtime_path)
            if len(existing_runtime) != len(completed):
                raise ValueError("resume runtime row count与completed bundle不同")

        parent_output = ROOT / protocol["prior_cohort_access"]["output_directory"]
        parent_baseline_path = parent_output / "baseline_per_group_metrics.csv"
        if resume and not baseline_path.exists():
            raise ValueError("resume诊断缺少已复制的baseline CSV；保留部分输出并停止")
        if baseline_path.exists():
            if run_manifest.get("baseline_per_group_metrics_sha256") != sha256_file(baseline_path):
                raise ValueError("resume baseline CSV SHA与manifest不一致")
        else:
            if sha256_file(parent_baseline_path) != protocol["prior_cohort_access"][
                "baseline_per_group_metrics_sha256"
            ]:
                raise ValueError("parent baseline CSV SHA与v1d协议不一致")
            shutil.copyfile(parent_baseline_path, baseline_path)
        baseline_rows = _read_csv(baseline_path)
        baseline_maps = baseline_maps_from_rows(
            baseline_rows,
            condition_ids=tuple(banks),
            group_ids=tuple(range(*ROLE_RANGE)),
        )
        run_manifest["baseline_source"] = {
            "parent_output_directory": protocol["prior_cohort_access"]["output_directory"],
            "parent_baseline_per_group_metrics_sha256": protocol["prior_cohort_access"][
                "baseline_per_group_metrics_sha256"
            ],
        }
        run_manifest["baseline_reused_from_parent"] = True
        run_manifest["baseline_per_group_metrics_sha256"] = sha256_file(baseline_path)
        write_json(manifest_path, run_manifest)

        conditions = [str(item["condition_id"]) for item in protocol["conditions"]]
        total_bundles = len(METHOD_IDS) * len(PAIRED_SEEDS) * len(conditions)
        for condition_id in conditions:
            bank = banks[condition_id]
            for method_id in METHOD_IDS:
                for seed in PAIRED_SEEDS:
                    bundle_key = f"{method_id}_s{seed}:{condition_id}"
                    if bundle_key in completed:
                        continue
                    bundle = _load_model_bundle(
                        training_root,
                        method_id,
                        seed,
                        device=device_obj,
                        source_hashes=_training_source_hashes(),
                        features=32,
                        blocks=8,
                    )
                    if run_manifest.get("model_prediction_started") is not True:
                        run_manifest["model_evaluation_started"] = True
                        run_manifest["model_evaluation_started_utc"] = time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        )
                        run_manifest["model_prediction_started"] = True
                        run_manifest["model_prediction_started_utc"] = time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        )
                        write_json(manifest_path, run_manifest)
                    rows, runtime, _ = _evaluate_bundle(
                        bundle=bundle,
                        data=bank,
                        method_id=method_id,
                        seed=seed,
                        batch_size=batch_size,
                        device=device_obj,
                        sample_positions=(),
                        baseline_metrics_by_group=baseline_maps[condition_id],
                    )
                    for row in rows:
                        row["condition_id"] = condition_id
                    runtime["condition_id"] = condition_id
                    _append_csv(metrics_path, rows)
                    _append_csv(runtime_path, [runtime])
                    completed.add(bundle_key)
                    run_manifest["status"] = "running"
                    run_manifest["completed_bundles"] = sorted(completed)
                    run_manifest["completed_bundle_count"] = len(completed)
                    run_manifest["per_group_row_count"] = len(completed) * 256
                    write_json(manifest_path, run_manifest)
                    print(
                        f"完成 {len(completed)}/{total_bundles} bundle：{bundle_key}",
                        flush=True,
                    )
                    del bundle
                    if device_obj.type == "cuda":
                        torch.cuda.empty_cache()

        metric_rows = _read_csv(metrics_path)
        if len(metric_rows) != total_bundles * 256:
            raise ValueError("最终逐组指标行数与冻结post-gate矩阵不匹配")
        if len(_read_csv(runtime_path)) != total_bundles:
            raise ValueError("最终runtime bundle行数与冻结矩阵不匹配")
        method_summaries, paired = _summaries(metric_rows, protocol)
        _write_csv(output / "method_condition_summary.csv", method_summaries)
        _write_csv(output / "paired_differences.csv", paired)
        summary = {
            "status": "complete",
            "purpose_zh": "观察L6失败模式在全新程序化development组上的表现；不复核原gate、不选模。",
            "formal_gate": None,
            "model_selection_performed": False,
            "model_evaluation_started": True,
            "model_prediction_started": True,
            "baseline_reused_from_parent": True,
            "method_count": len(METHOD_IDS),
            "paired_seed_count": 3,
            "group_count": 256,
            "condition_count": len(conditions),
            "bundle_count": total_bundles,
            "per_group_row_count": len(metric_rows),
            "conditions": conditions,
            "method_condition_summary": method_summaries,
            "paired_differences": paired,
            "interpretation_boundary_zh": (
                "该post-gate诊断只描述程序化normalized intensity与当前固定生成分布；"
                "不改变L6正式gate，不代表真实定标SAR或未见地理泛化。"
            ),
            "new_development_accessed": True,
            "original_l6_evaluation_read_by_this_run": False,
            "original_l6_stress_read_by_this_run": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "cohort_manifest_sha256": sha256_file(cohort_path),
            "parent_cohort_validation": parent_cohort_evidence,
            "per_group_metrics_sha256": sha256_file(metrics_path),
            "baseline_per_group_metrics_sha256": sha256_file(baseline_path),
            "runtime_and_cost_sha256": sha256_file(runtime_path),
        }
        write_json(output / "summary.json", summary)
        figure_manifest = _draw_diagnostic_figure(
            output,
            paired,
            script_sha256=sources["scripts/phase_l_postgate_refine_diagnostic_v1.py"],
        )
        write_json(output / "figure_manifest.json", figure_manifest)
        run_manifest["status"] = "complete"
        run_manifest["completed_bundles"] = sorted(completed)
        run_manifest["completed_bundle_count"] = len(completed)
        run_manifest["per_group_row_count"] = len(metric_rows)
        run_manifest["output_sha256"] = {
            "cohort_manifest.json": sha256_file(cohort_path),
            "per_group_metrics.csv": sha256_file(metrics_path),
            "baseline_per_group_metrics.csv": sha256_file(baseline_path),
            "runtime_and_cost.csv": sha256_file(runtime_path),
            "method_condition_summary.csv": sha256_file(output / "method_condition_summary.csv"),
            "paired_differences.csv": sha256_file(output / "paired_differences.csv"),
            "summary.json": sha256_file(output / "summary.json"),
            "figure_manifest.json": sha256_file(output / "figure_manifest.json"),
        }
        run_manifest["test_set_accessed"] = False
        run_manifest["test_set_used"] = False
        write_json(manifest_path, run_manifest)
        return summary
    except Exception as error:
        run_manifest["status"] = "failed_resumable"
        run_manifest["last_failure"] = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "exception_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(limit=12),
        }
        run_manifest["test_set_accessed"] = False
        run_manifest["test_set_used"] = False
        write_json(manifest_path, run_manifest)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run_diagnostic(
        training_dir=args.training_dir,
        output_dir=args.output_dir,
        device=args.device,
        batch_size=args.batch_size,
        resume=args.resume,
    )
    print("L6 post-gate diagnostic完成：" + json.dumps({
        "status": result["status"],
        "bundle_count": result["bundle_count"],
        "per_group_row_count": result["per_group_row_count"],
        "test_set_accessed": result["test_set_accessed"],
        "test_set_used": result["test_set_used"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
