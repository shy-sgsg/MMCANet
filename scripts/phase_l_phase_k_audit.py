"""独立复核 Phase K 冻结产物与 Route B 统计；仅读取 CSV、JSON、日志 ZIP 和 checkpoint 哈希。"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


_COHORTS = ("screen_a", "screen_b", "screen_c")
_ID_FIELDS = ("method_id", "seed", "cohort", "group_id")
_METADATA_FIELDS = {
    "method_id",
    "base_method_id",
    "robustness_condition",
    "seed",
    "cohort",
    "group_id",
    "scene_type",
    "looks",
    "psf_sigma",
    "noise_correlation_scale",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gzip_sha256(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    with gzip.open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            count += len(chunk)
    return digest.hexdigest(), count


def _row_digest(row: Mapping[str, str], fieldnames: Sequence[str]) -> str:
    payload = json.dumps(
        [row.get(field, "") for field in fieldnames],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _row_key(row: Mapping[str, str]) -> tuple[str, int, str, int]:
    try:
        return (
            str(row["method_id"]),
            int(row["seed"]),
            str(row["cohort"]),
            int(row["group_id"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"CSV 行缺少有效配对身份键：{exc}") from exc


def verify_lossless_dedup(
    canonical_path: str | Path,
    failed_raw_path: str | Path,
    *,
    expected_raw_rows: int | None = None,
    expected_unique_rows: int | None = None,
    expected_histogram: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """逐字段独立验证旧 Screen 原始行只包含可无损去除的完全重复项。"""
    canonical_path = Path(canonical_path)
    failed_raw_path = Path(failed_raw_path)
    canonical_rows: dict[tuple[str, int, str, int], str] = {}
    with gzip.open(canonical_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        if not set(_ID_FIELDS).issubset(fieldnames):
            raise ValueError("canonical CSV 缺少配对身份键字段")
        for row in reader:
            key = _row_key(row)
            if key in canonical_rows:
                raise ValueError(f"canonical CSV 含重复身份键：{key}")
            canonical_rows[key] = _row_digest(row, fieldnames)

    raw_rows = 0
    raw_digests: dict[tuple[str, int, str, int], str] = {}
    multiplicities: Counter[tuple[str, int, str, int]] = Counter()
    with gzip.open(failed_raw_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        raw_fields = reader.fieldnames or []
        if raw_fields != fieldnames:
            raise ValueError("原始与恢复 CSV 的字段顺序不一致")
        for row in reader:
            raw_rows += 1
            key = _row_key(row)
            digest = _row_digest(row, raw_fields)
            if key in raw_digests and raw_digests[key] != digest:
                raise ValueError(f"重复身份键对应不同字段值：{key}")
            raw_digests.setdefault(key, digest)
            multiplicities[key] += 1

    if set(raw_digests) != set(canonical_rows):
        missing = len(set(raw_digests) - set(canonical_rows))
        extra = len(set(canonical_rows) - set(raw_digests))
        raise ValueError(f"原始与恢复 CSV 的唯一身份集合不一致：恢复缺 {missing}，原始缺 {extra}")
    for key, digest in raw_digests.items():
        if canonical_rows[key] != digest:
            raise ValueError(f"恢复 CSV 与原始唯一行字段不一致：{key}")

    histogram = Counter(str(count) for count in multiplicities.values())
    histogram_result = {key: histogram[key] for key in sorted(histogram, key=int)}
    if expected_raw_rows is not None and raw_rows != expected_raw_rows:
        raise ValueError(f"原始 CSV 行数不符：{raw_rows} != {expected_raw_rows}")
    if expected_unique_rows is not None and len(raw_digests) != expected_unique_rows:
        raise ValueError(f"唯一 CSV 行数不符：{len(raw_digests)} != {expected_unique_rows}")
    if expected_histogram is not None:
        expected = {str(key): int(value) for key, value in expected_histogram.items()}
        if histogram_result != expected:
            raise ValueError(f"重复行 multiplicity histogram 不符：{histogram_result} != {expected}")
    return {
        "raw_row_count": raw_rows,
        "unique_row_count": len(raw_digests),
        "removed_exact_duplicate_rows": raw_rows - len(raw_digests),
        "duplicate_multiplicity_histogram": histogram_result,
        "all_repeated_rows_exact": True,
    }


def paired_group_bootstrap(
    paired_differences: Any,
    *,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
    null_value: float = 0.0,
) -> dict[str, float]:
    """独立实现按 seed 与独立 group 两层有放回抽样的百分位 bootstrap。"""
    values = np.asarray(paired_differences, dtype=np.float64)
    if values.ndim != 2 or min(values.shape, default=0) < 1:
        raise ValueError("paired_differences 必须是非空 [seed,group] 矩阵")
    if not np.isfinite(values).all():
        raise ValueError("paired_differences 必须全部 finite")
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or n_boot < 100:
        raise ValueError("n_boot 必须是至少 100 的整数")
    if not math.isfinite(alpha) or not 0.0 < alpha < 0.5:
        raise ValueError("alpha 必须位于 (0,0.5)")
    if not math.isfinite(null_value):
        raise ValueError("null_value 必须为 finite")

    seed_count, group_count = values.shape
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_boot), dtype=np.float64)
    for replicate in range(int(n_boot)):
        seed_indices = rng.integers(0, seed_count, size=seed_count)
        group_indices = rng.integers(0, group_count, size=group_count)
        draws[replicate] = values[np.ix_(seed_indices, group_indices)].mean(dtype=np.float64)
    point = float(values.mean(dtype=np.float64))
    lower = float(np.quantile(draws, alpha))
    upper = float(np.quantile(draws, 1.0 - alpha))
    null_centered = draws - point + float(null_value)
    p_value = float((1 + np.count_nonzero(null_centered >= point)) / (len(draws) + 1))
    return {
        "point_estimate": point,
        "lower": lower,
        "upper": upper,
        "alpha": float(alpha),
        "null_value": float(null_value),
        "p_one_sided_improvement": p_value,
        "seed_count": float(seed_count),
        "group_count": float(group_count),
        "bootstrap_replicates": float(n_boot),
        "two_sided_interval_level": 1.0 - 2.0 * alpha,
        "one_sided_lower_bound_level": 1.0 - alpha,
    }


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON 根对象必须是 object：{path}")
    return value


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_hash(path: Path, expected: str, label: str, checks: list[dict[str, str]]) -> str:
    actual = sha256_file(path)
    _check(actual == expected, f"{label} SHA256 不匹配：{actual} != {expected}")
    checks.append({"项目": label, "状态": "PASS", "sha256": actual})
    return actual


def _as_finite(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _same_number(actual: object, expected: float, label: str, checks: list[dict[str, Any]]) -> None:
    value = _as_finite(actual)
    _check(value is not None and math.isclose(value, expected, rel_tol=0.0, abs_tol=1e-8),
           f"{label} 不匹配：记录={actual!r}，独立复算={expected:.15g}")
    checks.append({"项目": label, "状态": "PASS", "复算值": expected})


def _transform_pair(base: float, candidate: float, transform: str) -> float:
    if transform == "difference":
        return candidate - base
    if transform == "absolute_magnitude_difference":
        return abs(candidate) - abs(base)
    if transform == "relative_change":
        return (candidate - base) / max(abs(base), 1e-8)
    if transform == "relative_reduction":
        return (base - candidate) / max(abs(base), 1e-8)
    raise ValueError(f"未知统计变换：{transform}")


def _paired_matrix(
    rows_by_method: Mapping[str, Mapping[tuple[int, int], Mapping[str, str]]],
    *,
    cohort: str,
    metric: str,
    transform: str,
) -> tuple[np.ndarray, list[int], list[int]]:
    baseline = rows_by_method.get("K-B1", {})
    candidate = rows_by_method.get("K-B3", {})
    _check(bool(baseline) and baseline.keys() == candidate.keys(),
           f"{cohort} K-B1/K-B3 配对身份集合不一致")
    seeds = sorted({seed for seed, _ in baseline})
    groups = sorted({group for _, group in baseline})
    expected_keys = {(seed, group) for seed in seeds for group in groups}
    _check(set(baseline) == expected_keys, f"{cohort} 配对矩阵缺少 seed×group 单元")
    values = np.full((len(seeds), len(groups)), np.nan, dtype=np.float64)
    for i, seed in enumerate(seeds):
        for j, group in enumerate(groups):
            base_value = _as_finite(baseline[(seed, group)].get(metric))
            candidate_value = _as_finite(candidate[(seed, group)].get(metric))
            if base_value is not None and candidate_value is not None:
                values[i, j] = _transform_pair(base_value, candidate_value, transform)
    return values, seeds, groups


def _compare_bootstrap(
    observed: Mapping[str, Any],
    calculated: Mapping[str, float],
    *,
    label: str,
    checks: list[dict[str, Any]],
    fields: Sequence[str] = ("point_estimate", "lower", "upper", "p_one_sided_improvement"),
) -> None:
    for field in fields:
        if field in observed:
            _same_number(observed[field], float(calculated[field]), f"{label}.{field}", checks)


def _run_independent_guardrails(
    rows_by_method: Mapping[str, Mapping[tuple[int, int], Mapping[str, str]]],
    *,
    cohort: str,
    policy: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    specifications = list(policy["comparisons"])
    suite_alpha = float(policy["familywise_alpha"])
    per_test_alpha = suite_alpha / len(specifications)
    results: dict[str, Any] = {}
    for offset, item in enumerate(specifications):
        differences, _, groups = _paired_matrix(
            rows_by_method,
            cohort=cohort,
            metric=str(item["metric"]),
            transform=str(item["transform"]),
        )
        valid_groups = np.isfinite(differences).all(axis=0)
        valid_count = int(valid_groups.sum())
        total_count = int(differences.shape[1])
        enough = (
            valid_count >= int(policy["minimum_valid_groups"])
            and valid_count / total_count >= float(policy["minimum_valid_fraction"])
        )
        result: dict[str, Any] = {
            "direction": str(item["direction"]),
            "margin": float(item["margin"]),
            "familywise_alpha": suite_alpha,
            "alpha": per_test_alpha,
            "valid_group_count": valid_count,
            "total_group_count": total_count,
            "valid_group_fraction": valid_count / total_count,
            "passes_guardrail": False,
        }
        if enough:
            estimate = paired_group_bootstrap(
                differences[:, valid_groups],
                n_boot=int(policy["bootstrap_replicates"]),
                seed=seed + offset,
                alpha=per_test_alpha,
                null_value=float(item["margin"]),
            )
            result.update(estimate)
            result["passes_guardrail"] = bool(
                estimate["upper"] < float(item["margin"])
                if item["direction"] == "upper"
                else estimate["lower"] > float(item["margin"])
            )
        results[str(item["name"])] = result
    return {
        "familywise_alpha": suite_alpha,
        "per_guardrail_alpha": per_test_alpha,
        "guardrail_count": len(specifications),
        "passes_all": all(row["passes_guardrail"] for row in results.values()),
        "per_guardrail": results,
    }


def _verify_guardrail_recorded(
    observed_suite: Mapping[str, Any],
    calculated_suite: Mapping[str, Any],
    *,
    label: str,
    checks: list[dict[str, Any]],
) -> None:
    _check(
        observed_suite.get("passes_all") is calculated_suite["passes_all"],
        f"{label} 总护栏裁决不一致",
    )
    _check(
        int(observed_suite.get("guardrail_count", -1)) == calculated_suite["guardrail_count"],
        f"{label} 护栏数量不一致",
    )
    for name, calculated in calculated_suite["per_guardrail"].items():
        observed = observed_suite["per_guardrail"][name]
        _check(
            int(observed["valid_group_count"]) == calculated["valid_group_count"],
            f"{label}.{name} 有效配对组数不一致",
        )
        _check(
            observed.get("passes_guardrail") is calculated["passes_guardrail"],
            f"{label}.{name} 护栏裁决不一致",
        )
        for field in ("point_estimate", "lower", "upper"):
            if field in calculated:
                _same_number(observed[field], float(calculated[field]), f"{label}.{name}.{field}", checks)


def _verify_summary(
    repo_root: Path,
    exp_root: Path,
    screen_fields: Sequence[str],
    aggregates: Mapping[tuple[str, str, str, int, str], Mapping[str, tuple[float, int]]],
    group_counts: Mapping[tuple[str, str, str, int, str], int],
    checks: list[dict[str, Any]],
) -> dict[str, Any]:
    summary_path = exp_root / "screen_seed_summary.csv"
    summary_manifest_path = exp_root / "screen_seed_summary_manifest.json"
    manifest = _load_json(summary_manifest_path)
    summary_sha = _check_hash(summary_path, str(manifest["summary_csv_sha256"]), "seed 摘要 CSV", checks)
    _check(manifest.get("test_set_accessed") is False and manifest.get("test_set_used") is False,
           "seed 摘要 manifest 越过 test 隔离标记")
    _check(int(manifest["source_group_rows"]) == 39_936, "seed 摘要来源行数不等于冻结 Screen 行数")
    _check(str(manifest["summary_csv"]) == "experiments/phase_k_synthetic_20261211_v5/screen_seed_summary.csv",
           "seed 摘要 manifest 路径与冻结 Phase K 产物不一致")
    _check(str(manifest["summary_csv_sha256"]) == summary_sha, "seed 摘要 manifest hash 与文件不一致")

    with summary_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        mean_fields = [field for field in fields if field.endswith("_mean")]
        _check(bool(mean_fields), "seed 摘要缺少 *_mean 字段")
        for field in mean_fields:
            metric = field[: -len("_mean")]
            _check(metric in screen_fields, f"seed 摘要指标不在逐组 CSV 中：{metric}")
            _check(f"{metric}_valid_count" in fields, f"seed 摘要缺少有效数：{metric}")
        expected_keys = set(aggregates)
        seen: set[tuple[str, str, str, int, str]] = set()
        rows = 0
        for row in reader:
            rows += 1
            key = (
                row["method_id"],
                row["base_method_id"],
                row["robustness_condition"],
                int(row["seed"]),
                row["cohort"],
            )
            _check(key in expected_keys, f"seed 摘要出现额外或未知分组：{key}")
            _check(key not in seen, f"seed 摘要分组重复：{key}")
            seen.add(key)
            _check(int(row["group_count"]) == group_counts[key], f"seed 摘要 group_count 不一致：{key}")
            for field in mean_fields:
                metric = field[: -len("_mean")]
                total, count = aggregates[key].get(metric, (0.0, 0))
                observed_count = int(row[f"{metric}_valid_count"])
                _check(observed_count == count, f"seed 摘要 {metric} valid_count 不一致：{key}")
                observed_mean = _as_finite(row[field])
                if count == 0:
                    _check(observed_mean is None, f"seed 摘要 {metric} 空值被错误填补：{key}")
                else:
                    _check(observed_mean is not None, f"seed 摘要 {metric} 丢失有效均值：{key}")
                    _check(
                        math.isclose(observed_mean, total / count, rel_tol=0.0, abs_tol=1e-8),
                        f"seed 摘要 {metric} 均值与逐组 CSV 不符：{key}",
                    )
        _check(rows == int(manifest["summary_rows"]) == 78, f"seed 摘要行数不符：{rows}")
        _check(seen == expected_keys, "seed 摘要没有完整覆盖逐组 CSV 分组")
    checks.append({"项目": "seed 摘要按逐组 CSV 独立重算", "状态": "PASS", "行数": rows})
    return {"rows": rows, "sha256": summary_sha}


def _read_screen_rows(
    csv_path: Path,
    *,
    expected_runs: set[tuple[str, int]],
    groups_per_cohort: int,
    checks: list[dict[str, Any]],
) -> tuple[
    list[str],
    dict[tuple[str, str, str, int, str], int],
    dict[tuple[str, str, str, int, str], dict[str, tuple[float, int]]],
    dict[str, dict[str, dict[tuple[int, int], dict[str, str]]]],
    dict[str, set[int]],
    int,
]:
    aggregates: dict[tuple[str, str, str, int, str], dict[str, tuple[float, int]]] = {}
    group_counts: dict[tuple[str, str, str, int, str], int] = Counter()
    group_ids_by_run: dict[tuple[str, str, str, int, str], set[int]] = {}
    route_b_rows: dict[str, dict[str, dict[tuple[int, int], dict[str, str]]]] = {
        cohort: {"K-B1": {}, "K-B3": {}} for cohort in _COHORTS
    }
    groups_by_cohort: dict[str, set[int]] = {cohort: set() for cohort in _COHORTS}
    expected_summary_keys: set[tuple[str, str, str, int, str]] = set()
    identities: set[tuple[str, int, str, int]] = set()
    row_count = 0
    with gzip.open(csv_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        _check(set(_ID_FIELDS).issubset(fields), "逐组 CSV 缺少配对身份键")
        for row in reader:
            row_count += 1
            key = _row_key(row)
            method, seed, cohort, group_id = key
            _check(cohort in _COHORTS, f"逐组 CSV 含未知 cohort：{cohort}")
            _check((method, seed) in expected_runs, f"逐组 CSV 含冻结 run 之外的方法/seed：{method}/{seed}")
            _check(key not in identities, f"逐组 CSV 身份键重复：{key}")
            identities.add(key)
            groups_by_cohort[cohort].add(group_id)
            run_key = (method, row["base_method_id"], row["robustness_condition"], seed, cohort)
            expected_summary_keys.add(run_key)
            group_counts[run_key] = int(group_counts.get(run_key, 0)) + 1
            group_ids_by_run.setdefault(run_key, set()).add(group_id)
            metric_sums = aggregates.setdefault(run_key, {})
            for metric in fields:
                if metric in _METADATA_FIELDS:
                    continue
                value = _as_finite(row.get(metric))
                if value is None:
                    continue
                total, count = metric_sums.get(metric, (0.0, 0))
                metric_sums[metric] = (total + value, count + 1)
            if method in {"K-B1", "K-B3"}:
                pair_key = (seed, group_id)
                _check(pair_key not in route_b_rows[cohort][method],
                       f"Route B 配对行重复：{cohort}/{method}/{pair_key}")
                route_b_rows[cohort][method][pair_key] = row

    _check(row_count > 0, "逐组 CSV 为空")
    expected_count = len(expected_runs) * len(_COHORTS) * groups_per_cohort
    _check(row_count == expected_count, f"逐组 CSV 行数不符：{row_count} != {expected_count}")
    _check(len(identities) == row_count, "逐组 CSV 存在重复身份")
    for cohort in _COHORTS:
        _check(len(groups_by_cohort[cohort]) == groups_per_cohort,
               f"{cohort} 唯一 group 数不符：{len(groups_by_cohort[cohort])}")
    for run_key, group_ids in group_ids_by_run.items():
        _check(len(group_ids) == groups_per_cohort, f"run cohort 组数不符：{run_key}")
        cohort = run_key[4]
        _check(group_ids == groups_by_cohort[cohort], f"run cohort group 集合不一致：{run_key}")
    _check(len(expected_summary_keys) == len(expected_runs) * len(_COHORTS),
           "逐组 CSV method/seed/cohort 分组覆盖不完整")
    checks.append({"项目": "逐组 CSV 身份键与冻结覆盖", "状态": "PASS", "行数": row_count})
    return (
        fields,
        group_counts,
        aggregates,
        route_b_rows,
        groups_by_cohort,
        row_count,
    )


def audit_phase_k(phase_k_worktree: str | Path) -> dict[str, Any]:
    repo_root = Path(phase_k_worktree).resolve()
    exp_root = repo_root / "experiments/phase_k_synthetic_20261211_v5"
    checks: list[dict[str, Any]] = []

    protocol_path = repo_root / "protocols/phase_k/phase_k_protocol_v5.json"
    protocol = _load_json(protocol_path)
    protocol_sha = sha256_file(protocol_path)
    freeze_path = exp_root / "checkpoint_freeze_v2.json"
    freeze = _load_json(freeze_path)
    freeze_sha = sha256_file(freeze_path)
    _check(freeze.get("protocol_sha256") == protocol_sha, "checkpoint freeze protocol SHA256 不符")
    _check(protocol_sha == "453ed78dbadc7a28c97006115e1deccf9911c04defd4ee68fcf48d2af5886da4",
           "Phase K v5 协议字节与冻结基线不符")
    _check(freeze_sha == "0057e7952a2236697abfdf7f4fb4cf425a604cfc429f3a3c3c7334882d7b9bf2",
           "Phase K checkpoint freeze 字节与冻结基线不符")
    _check(len(freeze.get("checkpoints", [])) == 26, "checkpoint freeze 项数不为 26")
    _check(freeze.get("test_set_accessed") is False and freeze.get("test_set_used") is False,
           "checkpoint freeze test 标记为 true")
    checks.extend([
        {"项目": "Phase K v5 冻结协议", "状态": "PASS", "sha256": protocol_sha},
        {"项目": "Phase K checkpoint freeze", "状态": "PASS", "sha256": freeze_sha, "条目": 26},
    ])

    access_started_path = exp_root / "screen_access_started.json"
    access_completed_path = exp_root / "screen_access_completed.json"
    analysis_path = exp_root / "screen_analysis.json"
    analysis_completed_path = exp_root / "screen_analysis_completed.json"
    recovery_path = exp_root / "diagnostics/phase_k_screen_csv_recovery_20261215.json"
    log_manifest_path = exp_root / "diagnostics/phase_k_run_csv_logs.manifest.json"
    failure_record_path = exp_root / "diagnostics/phase_k_screen_writer_duplicate_failure_20261215.json"
    closure_path = exp_root / "diagnostics/phase_k_final_training_closure_20261215.json"

    access_started = _load_json(access_started_path)
    access_completed = _load_json(access_completed_path)
    analysis = _load_json(analysis_path)
    analysis_completed = _load_json(analysis_completed_path)
    recovery = _load_json(recovery_path)
    log_manifest = _load_json(log_manifest_path)
    failure_record = _load_json(failure_record_path)
    closure = _load_json(closure_path)

    for label, record in (
        ("Screen 开始标记", access_started),
        ("Screen 完成标记", access_completed),
        ("Screen 分析完成记录", analysis_completed),
        ("Screen CSV 恢复记录", recovery),
        ("seed 摘要 test flags", _load_json(exp_root / "screen_seed_summary_manifest.json")),
        ("checkpoint freeze test flags", freeze),
    ):
        _check(record.get("test_set_accessed") is False and record.get("test_set_used") is False,
               f"{label} 标记 test 已访问或使用")
    for label, record in (("Screen 开始标记", access_started), ("Screen 完成标记", access_completed),
                          ("分析完成记录", analysis_completed), ("恢复记录", recovery)):
        _check(int(record.get("screen_access_count", -1)) == 1, f"{label} Screen 访问计数不为 1")
    _check(recovery.get("historical_confirmation_accessed") is False
           and recovery.get("historical_jr6_screen_accessed") is False,
           "恢复记录越过历史 confirmation/JR6 Screen 边界")
    checks.append({"项目": "Phase K Screen/test 访问标记", "状态": "PASS", "Screen 访问次数": 1})

    capture_path = repo_root / "experiments/phase_k_synthetic_20261211_v5/screen_qualitative_capture/capture_manifest.json"
    capture_sha = _check_hash(
        capture_path,
        str(analysis_completed["capture_manifest_sha256"]),
        "Screen 捕获 manifest（不读取 NPZ）",
        checks,
    )
    _check(analysis_completed.get("checkpoint_freeze_sha256") == freeze_sha,
           "Screen 分析完成记录未绑定当前 checkpoint freeze")
    _check(analysis_completed.get("analysis_sha256") == sha256_file(analysis_path),
           "screen_analysis.json 与完成记录 SHA256 不符")
    _check(analysis_completed.get("screen_access_started_sha256") == sha256_file(access_started_path),
           "Screen 开始标记 SHA256 与完成记录不符")
    _check(analysis_completed.get("screen_access_completed_sha256") == sha256_file(access_completed_path),
           "Screen 完成标记 SHA256 不符")
    _check(analysis_completed.get("route_a_primary_gate_status") == "NOT_EVALUABLE",
           "Phase K Route A 历史门槛状态发生变化")
    _check(analysis_completed.get("status") == "complete", "Phase K Screen 分析状态不是 complete")
    _check(analysis_completed.get("screen_analysis_sha256", analysis_completed["analysis_sha256"])
           == analysis_completed["analysis_sha256"], "Phase K 分析 SHA 字段不一致")
    _check(analysis.get("analysis_status") == "COMPLETE_WITH_ROUTE_A_PRIMARY_NOT_EVALUABLE",
           "Phase K 分析原始状态发生变化")

    recovery_csv = recovery["recovered_csv_path"]
    screen_csv_path = repo_root / "experiments/phase_k_synthetic_20261211_v5/screen_per_group_metrics.csv.gz"
    screen_sha, screen_bytes = _gzip_sha256(screen_csv_path)
    _check(screen_sha == recovery["recovered_csv_sha256"], "恢复 Screen CSV 解压 SHA256 不符")
    _check(screen_sha == analysis_completed["screen_csv_sha256"], "Screen 完成记录 CSV SHA256 不符")
    summary_manifest = _load_json(exp_root / "screen_seed_summary_manifest.json")
    _check(screen_sha == summary_manifest["source_csv_sha256"], "seed 摘要来源 SHA256 不符")
    _check(recovery.get("status") == "complete", "Screen CSV 恢复记录状态非 complete")
    _check(recovery.get("original_screen_evaluation_validation_failed") is True,
           "恢复记录未保留原 Screen writer 验证失败事实")
    checks.append({"项目": "恢复 Screen CSV 解压 SHA256", "状态": "PASS", "sha256": screen_sha,
                   "解压字节": screen_bytes})

    raw_archive_meta = recovery["raw_csv_archive"]
    raw_archive_path = repo_root / raw_archive_meta["path"]
    raw_archive_sha = _check_hash(raw_archive_path, str(raw_archive_meta["compressed_sha256"]),
                                  "Screen writer 原始失败 CSV gzip", checks)
    _check(raw_archive_path.stat().st_size == int(raw_archive_meta["compressed_bytes"]),
           "Screen writer 原始失败 CSV gzip 字节数不符")
    raw_uncompressed_sha, raw_uncompressed_bytes = _gzip_sha256(raw_archive_path)
    _check(raw_uncompressed_sha == raw_archive_meta["uncompressed_sha256"],
           "Screen writer 原始失败 CSV 解压 SHA256 不符")
    _check(raw_uncompressed_bytes == int(raw_archive_meta["uncompressed_bytes"]),
           "Screen writer 原始失败 CSV 解压字节数不符")
    failure_raw = failure_record.get("raw_csv", {})
    _check(failure_raw.get("sha256") == raw_uncompressed_sha,
           "原始失败记录与恢复记录解压 SHA 不一致")
    _check(int(failure_raw.get("bytes", -1)) == raw_uncompressed_bytes,
           "原始失败记录与恢复记录解压字节数不一致")

    log_archive_path = repo_root / log_manifest["archive"]
    _check_hash(log_archive_path, str(log_manifest["archive_sha256"]), "训练日志 ZIP", checks)
    _check(log_archive_path.stat().st_size == int(log_manifest["archive_bytes"]), "训练日志 ZIP 字节数不符")
    _check(int(log_manifest["file_count"]) == len(log_manifest["files"]) == 82,
           "训练日志 ZIP manifest 文件数不为 82")
    manifest_by_path = {entry["path"]: entry for entry in log_manifest["files"]}
    _check(len(manifest_by_path) == len(log_manifest["files"]), "训练日志 manifest 含重复路径")
    with zipfile.ZipFile(log_archive_path) as archive:
        members = archive.namelist()
        _check(len(members) == len(set(members)) and set(members) == set(manifest_by_path),
               "训练日志 ZIP 成员集合与 manifest 不一致")
        zip_hashes: dict[str, str] = {}
        for name in members:
            digest = hashlib.sha256()
            byte_count = 0
            with archive.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                    byte_count += len(chunk)
            entry = manifest_by_path[name]
            _check(byte_count == int(entry["bytes"]), f"训练日志 ZIP 成员字节数不符：{name}")
            _check(digest.hexdigest() == entry["sha256"], f"训练日志 ZIP 成员 SHA256 不符：{name}")
            zip_hashes[name] = digest.hexdigest()
    checks.append({"项目": "训练日志 ZIP 全部成员", "状态": "PASS", "成员数": len(zip_hashes)})

    expected_runs: set[tuple[str, int]] = set()
    for entry in freeze["checkpoints"]:
        method = str(entry["variant_id"])
        seed = int(entry["seed"])
        key = (method, seed)
        _check(key not in expected_runs, f"checkpoint freeze 含重复 run 身份：{key}")
        expected_runs.add(key)
        run_dir = repo_root / entry["run_dir"]
        manifest_path = run_dir / "manifest.json"
        manifest = _load_json(manifest_path)
        fingerprint = manifest.get("input_fingerprint", {})
        _check_hash(run_dir / "best.pt", str(entry["best_checkpoint_sha256"]), f"{method}/{seed} best.pt", checks)
        _check_hash(manifest_path, str(entry["run_manifest_sha256"]), f"{method}/{seed} manifest.json", checks)
        _check_hash(run_dir / "config.json", str(entry["config_sha256"]), f"{method}/{seed} config.json", checks)
        _check_hash(run_dir / "environment.json", str(entry["environment_sha256"]),
                    f"{method}/{seed} environment.json", checks)
        _check(manifest.get("status") == "complete", f"冻结 run 未完成：{method}/{seed}")
        _check(manifest.get("test_set_accessed") is False and manifest.get("test_set_used") is False,
               f"冻结 run test 标记异常：{method}/{seed}")
        _check(str(fingerprint.get("method_id")) == str(entry["method_id"])
               and int(manifest["seed"]) == seed, f"冻结 run 身份与 manifest 不符：{method}/{seed}")
        condition = fingerprint.get("robustness_condition", {}) or {}
        variant = f"{entry['method_id']}@{condition.get('name')}" if condition.get("name") else str(entry["method_id"])
        _check(variant == method and str(entry.get("robustness_name") or "") == str(condition.get("name") or ""),
               f"冻结 run robustness variant 与 manifest 不符：{method}/{seed}")
        _check(manifest.get("config_sha256") == entry["config_sha256"]
               and manifest.get("input_fingerprint_sha256") == entry["input_fingerprint_sha256"]
               and manifest.get("training_source_sha256") == entry["training_source_sha256"]
               and fingerprint.get("phase_k_source_sha256", {}) == entry["phase_k_source_sha256"],
               f"冻结 run 的配置、输入或源码摘要不一致：{method}/{seed}")
        run_prefix = str(entry["run_dir"]).rstrip("/")
        for log_name, freeze_field in (
            ("train_log.csv", "train_log_sha256"),
            ("selection_log.csv", "selection_log_sha256"),
        ):
            member = f"{run_prefix}/{log_name}"
            _check(member in zip_hashes, f"冻结 run 日志不在原始 ZIP：{member}")
            _check(zip_hashes[member] == entry[freeze_field], f"冻结 run 日志 SHA 与 freeze 不符：{member}")
    _check(len(expected_runs) == 26, "checkpoint freeze 唯一 method/seed run 数不为 26")
    checks.append({"项目": "冻结 checkpoint 与日志/manifest 绑定", "状态": "PASS", "run 数": len(expected_runs)})

    closure_summary_path = repo_root / closure["run_manifest_summary_path"]
    _check_hash(closure_summary_path, str(closure["run_manifest_summary_sha256"]),
                "Phase K 最终训练闭合摘要", checks)
    for key in ("source_closure_before_b5_path",):
        if closure.get(key):
            source_path = repo_root / closure[key]
            _check_hash(source_path, str(closure["source_closure_before_b5_sha256"]),
                        "Phase K 训练源码闭合记录", checks)
    _check(closure.get("screen_accessed") is False and closure.get("test_or_confirmation_accessed") is False,
           "Phase K 最终训练闭合记录越过 Screen/test 边界")
    closure_runs = closure.get("runs", [])
    _check(len(closure_runs) == 4, "Phase K 最终闭合运行数不为 4")
    for run in closure_runs:
        _check(run.get("test_set_accessed") is False and run.get("test_set_used") is False,
               f"最终闭合 run test 标记异常：{run.get('run_id')}")
        run_manifest_path = repo_root / run["manifest_path"]
        _check_hash(run_manifest_path, str(run["manifest_sha256"]),
                    f"{run['run_id']} 闭合 manifest", checks)
        for checkpoint_name, expected in run["checkpoint_sha256"].items():
            _check_hash(run_manifest_path.parent / checkpoint_name, str(expected),
                        f"{run['run_id']} {checkpoint_name}", checks)

    groups_per_cohort = int(protocol["data"]["roles"]["screen_a"]["count"])
    (
        screen_fields,
        group_counts,
        aggregates,
        route_b_rows,
        groups_by_cohort,
        row_count,
    ) = _read_screen_rows(
        screen_csv_path,
        expected_runs=expected_runs,
        groups_per_cohort=groups_per_cohort,
        checks=checks,
    )
    summary_result = _verify_summary(
        repo_root, exp_root, screen_fields, aggregates, group_counts, checks
    )
    dedup_result = verify_lossless_dedup(
        screen_csv_path,
        raw_archive_path,
        expected_raw_rows=int(recovery["row_recovery"]["raw_row_count"]),
        expected_unique_rows=int(recovery["row_recovery"]["unique_identity_key_count"]),
        expected_histogram=recovery["row_recovery"]["duplicate_multiplicity_histogram"],
    )
    _check(dedup_result["removed_exact_duplicate_rows"]
           == int(recovery["row_recovery"]["removed_exact_duplicate_rows"]),
           "原始 Screen CSV 被移除的重复行数与恢复记录不一致")
    _check(dedup_result["all_repeated_rows_exact"] is True
           and recovery["row_recovery"]["all_repeated_rows_fieldwise_identical"] is True,
           "Screen CSV 恢复未满足逐字段完全相同")
    checks.append({"项目": "原始 Screen CSV 精确去重恢复", "状态": "PASS",
                   "原始行": dedup_result["raw_row_count"],
                   "唯一行": dedup_result["unique_row_count"],
                   "移除完全重复行": dedup_result["removed_exact_duplicate_rows"]})

    for cohort in _COHORTS:
        _check(len(groups_by_cohort[cohort]) == groups_per_cohort,
               f"{cohort} group 数在独立审计时改变")

    margin_db = float(protocol["route_b"]["noninferiority"]["margin_db"])
    ni_results: dict[str, Any] = {}
    for cohort in _COHORTS:
        matrix, _, _ = _paired_matrix(
            route_b_rows[cohort],
            cohort=cohort,
            metric="psnr_db",
            transform="difference",
        )
        estimate = paired_group_bootstrap(
            matrix,
            n_boot=int(protocol["statistics"]["route_b_guardrails"]["bootstrap_replicates"]),
            seed=2026122999,
            alpha=1.0 - float(protocol["route_b"]["noninferiority"]["confidence"]),
            null_value=margin_db,
        )
        estimate["noninferiority_margin_db"] = margin_db
        estimate["passes_noninferiority"] = estimate["lower"] > margin_db
        recorded = analysis["route_b"]["per_cohort_noninferiority"][cohort]
        _compare_bootstrap(recorded, estimate, label=f"Route B {cohort} 非劣", checks=checks)
        _check(int(recorded["group_count"]) == int(estimate["group_count"]),
               f"Route B {cohort} bootstrap 组数不一致")
        _check(recorded.get("passes_noninferiority") is estimate["passes_noninferiority"],
               f"Route B {cohort} 非劣裁决不一致")
        ni_results[cohort] = estimate

    policy = protocol["statistics"]["route_b_guardrails"]
    guardrail_results: dict[str, Any] = {}
    for offset, cohort in enumerate(("screen_a", "screen_b")):
        suite = _run_independent_guardrails(
            route_b_rows[cohort],
            cohort=cohort,
            policy=policy,
            seed=2026122199 + offset * 100,
        )
        _verify_guardrail_recorded(
            analysis["route_b"]["guardrails_screen_a_b"][cohort],
            suite,
            label=f"Route B {cohort} 13 项护栏",
            checks=checks,
        )
        guardrail_results[cohort] = suite

    screen_c_differences = _paired_matrix(
        route_b_rows["screen_c"],
        cohort="screen_c",
        metric="psnr_db",
        transform="difference",
    )[0]
    screen_c_delta = float(screen_c_differences.mean(dtype=np.float64))
    screen_c_floor = float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"])
    screen_c_passes = screen_c_delta >= screen_c_floor
    recorded_route_b = analysis["route_b"]
    _same_number(recorded_route_b["screen_c_mean_psnr_delta_db"], screen_c_delta,
                 "Route B Screen-C PSNR 点差", checks)
    _same_number(recorded_route_b["screen_c_minimum_point_delta_db"], screen_c_floor,
                 "Route B Screen-C 冻结点差底线", checks)
    _check(recorded_route_b.get("screen_c_stress_guardrail_passes") is screen_c_passes,
           "Route B Screen-C 压力底线裁决不一致")
    ab_pass = all(ni_results[c]["passes_noninferiority"] for c in ("screen_a", "screen_b")) and all(
        guardrail_results[c]["passes_all"] for c in ("screen_a", "screen_b")
    )
    overall = ab_pass and screen_c_passes
    _check(recorded_route_b.get("passes_screen_a_and_b") is ab_pass,
           "Route B A/B 总裁决不一致")
    _check(recorded_route_b.get("overall_route_b_gate_passes") is overall,
           "Route B 冻结总体 gate 与独立重算不一致")
    _check(analysis_completed.get("route_b_overall_gate_passes") is overall,
           "Screen 分析完成记录 Route B gate 不一致")
    checks.append({"项目": "Route B 非劣、13 项护栏与 Screen-C gate", "状态": "PASS",
                   "Screen-C 点差": screen_c_delta, "总体 gate": overall})

    provenance = analysis.get("provenance", {})
    _check(provenance.get("protocol_sha256") == protocol_sha
           and provenance.get("checkpoint_freeze_sha256") == freeze_sha
           and provenance.get("screen_csv_sha256") == screen_sha
           and provenance.get("screen_access_started_sha256") == sha256_file(access_started_path)
           and provenance.get("screen_access_completed_sha256") == sha256_file(access_completed_path),
           "screen_analysis provenance 与冻结产物不一致")
    _check(capture_sha == analysis_completed["capture_manifest_sha256"],
           "capture manifest hash 来源不一致")

    return {
        "audit_status": "PASS",
        "phase_k_worktree": str(repo_root),
        "protocol_sha256": protocol_sha,
        "checkpoint_freeze_sha256": freeze_sha,
        "screen_rows": row_count,
        "screen_unique_keys": row_count,
        "screen_cohorts": {key: len(value) for key, value in groups_by_cohort.items()},
        "raw_recovery": dedup_result,
        "seed_summary": summary_result,
        "checkpoint_run_count": len(expected_runs),
        "training_log_zip_member_count": len(zip_hashes),
        "route_b": {
            "per_cohort_noninferiority": ni_results,
            "guardrails_screen_a_b": guardrail_results,
            "screen_c_mean_psnr_delta_db": screen_c_delta,
            "screen_c_point_floor_db": screen_c_floor,
            "screen_c_stress_passes": screen_c_passes,
            "overall_gate_passes": overall,
        },
        "confidence_wording": {
            "route_b_interval": "q05–q95 是双侧中央 90% 分位 bootstrap 区间；q05 同时为单侧 95% 下置信界。",
            "route_b_noninferiority_margin_db": margin_db,
        },
        "phase_k_historical_decisions": {
            "route_a_primary": "NOT_EVALUABLE",
            "route_b": "PASS" if overall else "FAIL",
            "historical_test_or_confirmation_opened": False,
        },
        "checks": checks,
        "screen_capture_arrays_read": False,
        "test_or_confirmation_payloads_read": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立复核 Phase K CSV、manifest、日志、checkpoint 哈希及 Route B 统计")
    parser.add_argument("--phase-k-worktree", required=True, help="Phase K 冻结工作树路径")
    parser.add_argument("--output", help="新审计 JSON 输出路径；默认只打印摘要")
    args = parser.parse_args(argv)
    try:
        result = audit_phase_k(args.phase_k_worktree)
        encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                stream.write(encoded)
            print(f"Phase K 独立审计通过；报告写入 {output}。")
        else:
            print(encoded, end="")
        return 0
    except Exception as exc:
        print(f"Phase K 独立审计失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
