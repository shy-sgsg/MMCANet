"""对唯一一次Phase K Screen的逐组CSV重复写行作严格、无损恢复。"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from scripts import run_phase_k as runner
from scripts.phase_k_screen_capture import CAPTURE_PER_SCENE, CAPTURE_ROOT, ROLE_NAMES, _selection_indices
from scripts.phase_k_screen_integrity import expected_group_metadata, verify_capture_chain
from scripts.phase_k_screen_validation import validate_screen_rows


EXPERIMENT_ROOT = runner.EXPERIMENT_ROOT
RAW_CSV = EXPERIMENT_ROOT / "screen_per_group_metrics.csv"
RECOVERED_CSV_PART = EXPERIMENT_ROOT / "screen_per_group_metrics_recovered_v1.csv.part"
CAPTURE_MANIFEST = CAPTURE_ROOT / "capture_manifest.json"
RECOVERY_MANIFEST = EXPERIMENT_ROOT / "diagnostics/phase_k_screen_csv_recovery_20261215.json"
RECOVERY_MANIFEST_PART = RECOVERY_MANIFEST.with_suffix(".json.part")
COMPLETION_PATH = EXPERIMENT_ROOT / "screen_access_completed.json"
RAW_ARCHIVE = EXPERIMENT_ROOT / "diagnostics/screen_per_group_metrics_failed_raw_20261215.csv.gz"
RAW_ARCHIVE_PART = RAW_ARCHIVE.with_suffix(RAW_ARCHIVE.suffix + ".part")
CAPTURE_MANIFEST_PART = CAPTURE_MANIFEST.with_suffix(".json.part")

KEY_FIELDS = ("method_id", "seed", "cohort", "group_id")
NON_NUMERIC_FIELDS = {
    "method_id", "base_method_id", "robustness_condition", "seed", "cohort", "group_id",
    "scene_type", "looks", "psf_sigma", "noise_correlation_scale",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


class ExactDuplicateFilter:
    """只剔除逐字段完全相同、身份键重复的CSV行；冲突时立即失败。"""

    def __init__(self, fieldnames: Iterable[str]) -> None:
        self.fieldnames = tuple(fieldnames)
        if not set(KEY_FIELDS).issubset(self.fieldnames):
            raise ValueError("Screen CSV缺少去重身份字段")
        self.values_by_key: dict[tuple[str, int, str, int], tuple[str, ...]] = {}
        self.counts: Counter[tuple[str, int, str, int]] = Counter()
        self.input_rows = 0

    def accept(self, row: dict[str, str]) -> bool:
        self.input_rows += 1
        try:
            key = (
                str(row["method_id"]), int(row["seed"]), str(row["cohort"]), int(row["group_id"]),
            )
            signature = tuple(str(row[field]) for field in self.fieldnames)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Screen CSV行缺少字段或身份字段无效") from error
        previous = self.values_by_key.get(key)
        if previous is None:
            self.values_by_key[key] = signature
            self.counts[key] = 1
            return True
        if previous != signature:
            raise ValueError(f"重复Screen身份键的指标字段不完全一致，拒绝恢复：{key}")
        self.counts[key] += 1
        return False

    def multiplicity_histogram(self) -> dict[str, int]:
        return {str(count): number for count, number in sorted(Counter(self.counts.values()).items())}


def _check_finite_metrics(row: dict[str, str], fieldnames: list[str]) -> None:
    for field in fieldnames:
        if field in NON_NUMERIC_FIELDS or row.get(field, "") in {"", "None"}:
            continue
        try:
            value = float(row[field])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Screen指标列无法解析为数字：{field}={row.get(field)!r}") from error
        if not math.isfinite(value):
            raise ValueError(f"Screen指标包含非有限值：{field}={value}")


def _load_cohorts() -> tuple[dict[str, dict[str, Any]], dict[str, dict[int, dict[str, Any]]]]:
    cohort_manifests: dict[str, dict[str, Any]] = {}
    capture_cohorts: dict[str, dict[str, Any]] = {}
    for role in ROLE_NAMES:
        manifest_path = runner.MANIFESTS_ROOT / f"{role}_clean_rho0_spatialauto_r1.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"缺少本次Screen生成的cohort manifest：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        count = int(manifest.get("count", -1))
        if count != int(runner._load_protocol()[0]["data"]["roles"][role]["count"]):
            raise ValueError(f"{role} cohort manifest样本数与冻结协议不符")
        group_ids = np.arange(int(manifest["group_id_start"]), int(manifest["group_id_stop_exclusive"]), dtype=np.int64)
        scene_types = [str(value) for value in manifest["scene_types"]]
        looks = np.asarray(manifest["looks"], dtype=np.int16)
        psf_sigmas = np.asarray(manifest["psf_sigmas"], dtype=np.float32)
        correlations = np.asarray(manifest["noise_correlation_scales"], dtype=np.float32)
        if any(len(values) != count for values in (group_ids, scene_types, looks, psf_sigmas, correlations)):
            raise ValueError(f"{role} cohort manifest元数据长度不一致")
        indices = _selection_indices(group_ids, scene_types)
        if len(indices) != len(set(indices)) or len(indices) != len(set(scene_types)) * CAPTURE_PER_SCENE:
            raise ValueError(f"{role}固定定性样本选择数量不符")

        capture_path = CAPTURE_ROOT / "cohorts" / f"{role}.npz"
        if not capture_path.is_file():
            raise FileNotFoundError(f"缺少本次Screen已保存的固定cohort捕获：{capture_path}")
        with np.load(capture_path, allow_pickle=False) as archive:
            captured = {name: archive[name].copy() for name in archive.files}
        expected_group_ids = group_ids[indices]
        if not np.array_equal(captured.get("group_ids"), expected_group_ids):
            raise ValueError(f"{role} cohort捕获group IDs与冻结元数据选择不符")
        checks = (
            ("scene_types", np.asarray([scene_types[i] for i in indices], dtype="U32")),
            ("looks", looks[indices]),
            ("psf_sigmas", psf_sigmas[indices]),
            ("noise_correlation_scales", correlations[indices]),
        )
        for name, expected in checks:
            actual = captured.get(name)
            if actual is None or not np.array_equal(actual, expected):
                raise ValueError(f"{role} cohort捕获字段与固定元数据不符：{name}")
        if captured.get("references", np.empty(0)).shape != (len(indices), 128, 128):
            raise ValueError(f"{role} cohort reference捕获尺寸不符")
        if captured.get("inputs", np.empty(0)).shape != (len(indices), 64, 64):
            raise ValueError(f"{role} cohort input捕获尺寸不符")
        if not np.isfinite(captured["references"]).all() or not np.isfinite(captured["inputs"]).all():
            raise ValueError(f"{role} cohort捕获存在非有限值")

        relative_capture_path = str(capture_path.relative_to(runner.ROOT))
        manifest_relative = str(manifest_path.relative_to(runner.ROOT))
        manifest_sha = sha256_file(manifest_path)
        cohort_manifests[role] = {
            "manifest": manifest,
            "path": manifest_relative,
            "sha256": manifest_sha,
        }
        capture_cohorts[role] = {
            "source_manifest_sha256": manifest_sha,
            "selection_rule": f"每类按group_id升序取前 {CAPTURE_PER_SCENE} 组",
            "cohort_indices": indices,
            "group_ids": captured["group_ids"].astype(int).tolist(),
            "scene_types": captured["scene_types"].astype(str).tolist(),
            "looks": captured["looks"].astype(int).tolist(),
            "psf_sigmas": captured["psf_sigmas"].astype(float).tolist(),
            "noise_correlation_scales": captured["noise_correlation_scales"].astype(float).tolist(),
            "capture_file": relative_capture_path,
            "capture_file_sha256": sha256_file(capture_path),
        }
    return cohort_manifests, capture_cohorts


def _build_capture_manifest(freeze: dict[str, Any], cohort_records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    prediction_files: dict[str, dict[str, Any]] = {}
    expected_runs: set[tuple[str, int]] = set()
    for entry in freeze["checkpoints"]:
        variant_id = str(entry["variant_id"])
        seed = int(entry["seed"])
        run_id = f"{_safe_name(variant_id)}_s{seed}"
        if run_id in runs:
            raise ValueError(f"freeze包含重复capture run ID：{run_id}")
        expected_runs.add((variant_id, seed))
        runs[run_id] = {
            "method_id": entry["method_id"],
            "variant_id": variant_id,
            "seed": seed,
            "robustness_name": entry.get("robustness_name", ""),
            "run_dir": entry["run_dir"],
        }
        prediction_files[run_id] = {}
        for role in ROLE_NAMES:
            record = cohort_records[role]
            path = CAPTURE_ROOT / "predictions" / run_id / f"{role}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"缺少本次Screen固定样本预测：{run_id}/{role}")
            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            expected_indices = [int(value) for value in record["cohort_indices"]]
            expected_ids = [int(value) for value in record["group_ids"]]
            if arrays.get("indices", np.empty(0)).astype(int).tolist() != expected_indices:
                raise ValueError(f"定性预测固定indices不完整：{run_id}/{role}")
            if arrays.get("group_ids", np.empty(0)).astype(int).tolist() != expected_ids:
                raise ValueError(f"定性预测group IDs与固定cohort不符：{run_id}/{role}")
            if arrays.get("predictions", np.empty(0)).shape != (len(expected_ids), 128, 128):
                raise ValueError(f"定性prediction数组尺寸不符：{run_id}/{role}")
            if not np.isfinite(arrays["predictions"]).all():
                raise ValueError(f"定性prediction包含非有限值：{run_id}/{role}")
            if entry["method_id"] == "K-A3-C2":
                if arrays.get("coarse", np.empty(0)).shape != (len(expected_ids), 64, 64):
                    raise ValueError(f"CSD coarse捕获尺寸不符：{run_id}/{role}")
                if arrays.get("proportions", np.empty(0)).shape != (len(expected_ids), 4, 64, 64):
                    raise ValueError(f"CSD proportions捕获尺寸不符：{run_id}/{role}")
                if not np.isfinite(arrays["coarse"]).all() or not np.isfinite(arrays["proportions"]).all():
                    raise ValueError(f"CSD分解捕获包含非有限值：{run_id}/{role}")
            relative = str(path.relative_to(runner.ROOT))
            prediction_files[run_id][role] = {
                "path": relative,
                "sha256": sha256_file(path),
                "indices": expected_indices,
                "group_ids": expected_ids,
            }
    if len(runs) != len(freeze["checkpoints"]) or len(prediction_files) != 26:
        raise ValueError("固定预测capture run覆盖不等于26项")
    if expected_runs != {
        (str(entry["variant_id"]), int(entry["seed"])) for entry in freeze["checkpoints"]
    }:
        raise ValueError("capture method/seed集合与freeze不符")
    return {
        "capture_id": "phase-k-screen-qualitative-v1",
        "capture_rule": f"Screen-A/B/C 每种场景类型按 group_id 升序取前 {CAPTURE_PER_SCENE} 组；固定元数据选择，不使用模型指标",
        "qualitative_protocol": "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json",
        "qualitative_protocol_sha256": sha256_file(runner.ROOT / "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json"),
        "qualitative_figure_rule": "误差图覆盖每个 cohort 的全部32个固定 group；Screen-A比较示例、分解与剖面按每类group_id最小值固定选择，不按指标筛选。",
        "screen_access_count": 1,
        "cohorts": cohort_records,
        "runs": runs,
        "prediction_files": prediction_files,
        "run_role_coverage": {run_id: True for run_id in sorted(runs)},
        "script_sha256": sha256_file(runner.ROOT / "scripts/phase_k_screen_capture.py"),
        "screen_validator_source": "scripts/phase_k_screen_validation.py",
        "screen_validator_source_sha256": sha256_file(runner.ROOT / "scripts/phase_k_screen_validation.py"),
        "recovery_note": "从同一次Screen进程已写出的cohort与prediction NPZ重建capture manifest；未重新推理或生成Screen cohort。",
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }


def _deduplicate_csv(expected_runs: set[tuple[str, int]], cohort_manifests: dict[str, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    if not RAW_CSV.is_file():
        raise FileNotFoundError(f"缺少原始失败Screen CSV：{RAW_CSV}")
    if RECOVERED_CSV_PART.exists():
        raise FileExistsError(f"拒绝覆盖既有恢复CSV临时文件：{RECOVERED_CSV_PART}")
    with RAW_CSV.open("r", newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        if not fieldnames or len(fieldnames) != len(set(fieldnames)):
            raise ValueError("原始Screen CSV字段为空或重复")
        duplicate_filter = ExactDuplicateFilter(fieldnames)
        with RECOVERED_CSV_PART.open("x", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=fieldnames)
            writer.writeheader()
            for row in reader:
                if duplicate_filter.accept(row):
                    _check_finite_metrics(row, fieldnames)
                    writer.writerow(row)
            destination.flush()
            os.fsync(destination.fileno())

    protocol, _ = runner._load_protocol()
    expected_group_count = int(protocol["data"]["roles"]["screen_a"]["count"])
    expected_unique_rows = len(expected_runs) * len(ROLE_NAMES) * expected_group_count
    if len(duplicate_filter.counts) != expected_unique_rows:
        raise ValueError(f"去重后唯一Screen行数不符：{len(duplicate_filter.counts)} != {expected_unique_rows}")
    if duplicate_filter.input_rows < expected_unique_rows:
        raise ValueError("原始Screen CSV行数少于冻结协议覆盖")

    expected_metadata = expected_group_metadata(cohort_manifests)
    with RECOVERED_CSV_PART.open("r", newline="", encoding="utf-8") as recovered:
        unique_rows = list(csv.DictReader(recovered))
    validate_screen_rows(
        unique_rows,
        expected_runs,
        expected_groups_per_cohort=expected_group_count,
        expected_group_metadata=expected_metadata,
    )
    return len(unique_rows), {
        "raw_row_count": duplicate_filter.input_rows,
        "unique_row_count": len(unique_rows),
        "removed_exact_duplicate_rows": duplicate_filter.input_rows - len(unique_rows),
        "unique_identity_key_count": len(duplicate_filter.counts),
        "duplicate_multiplicity_histogram": duplicate_filter.multiplicity_histogram(),
        "all_repeated_rows_fieldwise_identical": True,
        "group_validation": "PASS",
    }


def _archive_raw_csv(raw_sha256: str) -> dict[str, Any]:
    if RAW_ARCHIVE.exists() or RAW_ARCHIVE_PART.exists():
        raise FileExistsError("原始CSV压缩归档路径已存在，拒绝覆盖")
    with RAW_CSV.open("rb") as source, RAW_ARCHIVE_PART.open("xb") as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
            shutil.copyfileobj(source, compressed, length=1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    digest = hashlib.sha256()
    uncompressed_bytes = 0
    with gzip.open(RAW_ARCHIVE_PART, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            uncompressed_bytes += len(chunk)
    if digest.hexdigest() != raw_sha256:
        raise ValueError("原始Screen CSV gzip归档解压SHA256不匹配")
    return {
        "path": str(RAW_ARCHIVE.relative_to(runner.ROOT)),
        "compressed_sha256": sha256_file(RAW_ARCHIVE_PART),
        "compressed_bytes": RAW_ARCHIVE_PART.stat().st_size,
        "uncompressed_sha256": raw_sha256,
        "uncompressed_bytes": uncompressed_bytes,
        "decompression_verified": True,
    }


def _write_json_part(path: Path, value: dict[str, Any]) -> bytes:
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return payload


def recover_once() -> dict[str, Any]:
    if not RAW_CSV.is_file():
        raise FileNotFoundError(f"缺少失败Screen CSV：{RAW_CSV}")
    for path in (COMPLETION_PATH, RECOVERY_MANIFEST, RECOVERY_MANIFEST_PART, CAPTURE_MANIFEST, CAPTURE_MANIFEST_PART):
        if path.exists():
            raise FileExistsError(f"恢复输出路径已存在，拒绝覆盖：{path}")
    if RAW_ARCHIVE.exists() or RAW_ARCHIVE_PART.exists():
        raise FileExistsError("原始Screen CSV归档已存在，拒绝重复恢复")

    started_path = EXPERIMENT_ROOT / "screen_access_started.json"
    freeze_path = EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"
    started = json.loads(started_path.read_text(encoding="utf-8"))
    if int(started.get("screen_access_count", 0)) != 1 or started.get("test_set_accessed") or started.get("test_set_used"):
        raise ValueError("Screen开始标记不符合单次访问/test隔离合同")
    for name, expected_sha in started.get("evaluator_source_sha256", {}).items():
        if sha256_file(runner.ROOT / "scripts" / name) != expected_sha:
            raise ValueError(f"Screen后评价源码发生变化：{name}")

    freeze, frozen_runs = runner._load_frozen_runs()
    protocol, protocol_sha = runner._load_protocol()
    if freeze.get("screen_access_started") is not False or freeze.get("screen_access_count") != 0:
        raise ValueError("checkpoint freeze的初始Screen状态不正确")
    selected_csd = json.loads((EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8"))["selected_csd_model"]
    required = runner._required_checkpoint_keys(protocol, selected_csd)
    if len(frozen_runs) != 26 or len(freeze["checkpoints"]) != 26:
        raise ValueError("freeze checkpoint覆盖不是26项")
    if {runner._coverage_key(entry) for entry in freeze["checkpoints"]} != required:
        raise ValueError("freeze覆盖与冻结协议不完全一致")
    cohort_manifests, cohort_records = _load_cohorts()
    capture_manifest = _build_capture_manifest(freeze, cohort_records)
    expected_runs = {
        (str(entry["variant_id"]), int(entry["seed"])) for entry in freeze["checkpoints"]
    }

    raw_sha = sha256_file(RAW_CSV)
    _, row_summary = _deduplicate_csv(expected_runs, cohort_manifests)
    recovered_sha = sha256_file(RECOVERED_CSV_PART)
    raw_archive_record = _archive_raw_csv(raw_sha)
    capture_payload = _write_json_part(CAPTURE_MANIFEST_PART, capture_manifest)
    capture_sha = hashlib.sha256(capture_payload).hexdigest()

    # 先准备完整捕获链并验证，再将无损结果固定到原始分析器所要求的canonical路径。
    os.replace(CAPTURE_MANIFEST_PART, CAPTURE_MANIFEST)
    recovered_relative_part = str(RECOVERED_CSV_PART.relative_to(runner.ROOT))
    completion_for_validation = {
        "screen_access_count": 1,
        "test_set_accessed": False,
        "test_set_used": False,
        "cohort_manifests": cohort_manifests,
        "result_csv": recovered_relative_part,
        "result_csv_sha256": recovered_sha,
        "qualitative_capture_manifest": str(CAPTURE_MANIFEST.relative_to(runner.ROOT)),
        "qualitative_capture_manifest_sha256": capture_sha,
        "qualitative_capture_script_sha256": capture_manifest["script_sha256"],
        "screen_validator_source_sha256": capture_manifest["screen_validator_source_sha256"],
    }
    _, _, verified_capture_inputs = verify_capture_chain(
        runner.ROOT, completion_for_validation, completion_path=COMPLETION_PATH
    )

    raw_backup = RAW_CSV.with_name("screen_per_group_metrics_original_failed_20261215.csv")
    if raw_backup.exists():
        raise FileExistsError(f"原始CSV临时备份路径已存在：{raw_backup}")
    os.replace(RAW_CSV, raw_backup)
    os.replace(RAW_ARCHIVE_PART, RAW_ARCHIVE)
    if sha256_file(RAW_ARCHIVE) != raw_archive_record["compressed_sha256"]:
        raise ValueError("原始Screen CSV压缩归档SHA256不匹配")
    raw_backup.unlink()
    os.replace(RECOVERED_CSV_PART, RAW_CSV)
    if sha256_file(RAW_CSV) != recovered_sha:
        raise ValueError("canonical恢复CSV在移动后SHA256不匹配")

    recovery_payload: dict[str, Any] = {
        "recovery_id": "phase-k-screen-csv-lossless-exact-dedup-v1",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "status": "complete",
        "recovery_method": "remove repeated rows only when the complete CSV row is byte-for-byte field-identical for the same method_id/seed/cohort/group_id key",
        "screen_access_count": 1,
        "original_screen_evaluation_validation_failed": True,
        "original_failure_record": "experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_screen_writer_duplicate_failure_20261215.json",
        "raw_csv_archive": raw_archive_record,
        "recovered_csv_path": str(RAW_CSV.relative_to(runner.ROOT)),
        "recovered_csv_sha256": recovered_sha,
        "capture_manifest_path": str(CAPTURE_MANIFEST.relative_to(runner.ROOT)),
        "capture_manifest_sha256": capture_sha,
        "checkpoint_freeze_sha256": sha256_file(freeze_path),
        "protocol_sha256": protocol_sha,
        "screen_access_started_sha256": sha256_file(started_path),
        "screen_access_started_test_flags": {
            "test_set_accessed": False,
            "test_set_used": False,
        },
        "row_recovery": row_summary,
        "verified_capture_chain_sha256": verified_capture_inputs,
        "recovery_script_sha256": sha256_file(Path(__file__)),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    recovery_bytes = _write_json_part(RECOVERY_MANIFEST_PART, recovery_payload)
    os.replace(RECOVERY_MANIFEST_PART, RECOVERY_MANIFEST)

    completed = {
        "status": "complete",
        "completion_kind": "lossless_postrun_duplicate_recovery",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "screen_access_count": 1,
        "screen_access_started_sha256": sha256_file(started_path),
        "cohort_manifests": cohort_manifests,
        "result_csv": str(RAW_CSV.relative_to(runner.ROOT)),
        "result_csv_sha256": recovered_sha,
        "checkpoint_freeze_sha256": sha256_file(freeze_path),
        "qualitative_capture_manifest": str(CAPTURE_MANIFEST.relative_to(runner.ROOT)),
        "qualitative_capture_manifest_sha256": capture_sha,
        "qualitative_capture_script_sha256": capture_manifest["script_sha256"],
        "screen_validator_source_sha256": capture_manifest["screen_validator_source_sha256"],
        "recovery_manifest": str(RECOVERY_MANIFEST.relative_to(runner.ROOT)),
        "recovery_manifest_sha256": hashlib.sha256(recovery_bytes).hexdigest(),
        "original_csv_sha256": raw_sha,
        "original_csv_path_after_lossless_compression": raw_archive_record["path"],
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    payload = json.dumps(completed, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with COMPLETION_PATH.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return completed


def main() -> int:
    completed = recover_once()
    print(
        f"已从唯一Screen输出完成无损行恢复：CSV={completed['result_csv']}；"
        f"恢复清单SHA256={completed['recovery_manifest_sha256']}；Screen访问次数=1。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
