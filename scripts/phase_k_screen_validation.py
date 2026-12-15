"""Phase K一次性 Screen 逐组结果的 cohort 内完整性校验。"""
from __future__ import annotations

from typing import Any


def validate_screen_rows(
    rows: list[dict[str, Any]],
    expected_runs: set[tuple[str, int]],
    *,
    expected_groups_per_cohort: int,
    expected_group_metadata: dict[str, dict[int, dict[str, Any]]] | None = None,
) -> None:
    """每个 cohort 使用自己的 group ID namespace，禁止跨 cohort 比 ID。"""
    if not rows:
        raise ValueError("Screen 逐组结果为空")
    seen: set[tuple[str, int, str, int]] = set()
    groups_by_cohort: dict[str, set[int]] = {}
    runs_by_cohort: dict[str, set[tuple[str, int]]] = {}
    groups_by_run: dict[tuple[str, int, str], set[int]] = {}
    for row in rows:
        key = (str(row["method_id"]), int(row["seed"]), str(row["cohort"]), int(row["group_id"]))
        if key in seen:
            raise ValueError(f"Screen 存在重复方法、seed、cohort、group 行：{key}")
        seen.add(key)
        method_seed = (key[0], key[1])
        cohort = key[2]
        runs_by_cohort.setdefault(cohort, set()).add(method_seed)
        groups_by_cohort.setdefault(cohort, set()).add(key[3])
        groups_by_run.setdefault((key[0], key[1], cohort), set()).add(key[3])

    expected_cohorts = {"screen_a", "screen_b", "screen_c"}
    if set(runs_by_cohort) != expected_cohorts:
        raise ValueError("Screen cohort 集合必须恰为 A/B/C")
    for cohort in sorted(expected_cohorts):
        reference_groups = groups_by_cohort[cohort]
        if len(reference_groups) != expected_groups_per_cohort:
            raise ValueError(f"{cohort} 样本数与冻结协议不符")
        expected_metadata = None if expected_group_metadata is None else expected_group_metadata.get(cohort)
        if expected_metadata is not None and reference_groups != set(expected_metadata):
            raise ValueError(f"{cohort} group_id 集合与冻结 cohort 清单不符")
        if runs_by_cohort[cohort] != expected_runs:
            raise ValueError(f"{cohort} 方法/seed 覆盖与冻结 checkpoint 不符")
        if expected_metadata is not None:
            for row in rows:
                if str(row["cohort"]) != cohort:
                    continue
                metadata = expected_metadata[int(row["group_id"])]
                for field in ("scene_type", "looks", "psf_sigma", "noise_correlation_scale"):
                    if field not in row or field not in metadata:
                        raise ValueError(f"{cohort} Screen 行缺少冻结元数据字段：{field}")
                    actual = row[field]
                    expected = metadata[field]
                    if field in {"psf_sigma", "noise_correlation_scale"}:
                        try:
                            matches = abs(float(actual) - float(expected)) <= 1e-6
                        except (TypeError, ValueError):
                            matches = False
                    elif field == "looks":
                        try:
                            matches = int(actual) == int(expected)
                        except (TypeError, ValueError):
                            matches = False
                    else:
                        matches = str(actual) == str(expected)
                    if not matches:
                        raise ValueError(
                            f"{cohort} group_id={row['group_id']} 的 {field} 与冻结清单不符："
                            f"{actual!r} != {expected!r}"
                        )
        for method, seed in expected_runs:
            if groups_by_run.get((method, seed, cohort)) != reference_groups:
                raise ValueError(f"{cohort} {method} seed={seed} 的样本集合不完整")
        expected_row_count = len(expected_runs) * expected_groups_per_cohort
        actual_row_count = sum(1 for row in rows if row["cohort"] == cohort)
        if actual_row_count != expected_row_count:
            raise ValueError(f"{cohort} 样本数不完整：{actual_row_count} != {expected_row_count}")
