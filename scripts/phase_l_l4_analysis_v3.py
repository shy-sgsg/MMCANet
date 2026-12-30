"""Phase L L4 v3 development筛选统计与因素选择。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from scripts.phase_l_l4_screen_v3 import FACTOR_LEVELS, INPUT_FACTORS, NOMINAL, REFERENCE_FACTORS
from scripts.phase_l_data import derive_seed


METHODS = ("fixed", "random", "conditioned", "rrns")
BOOTSTRAP_REPLICATES = 2_000
BOOTSTRAP_SEED = 20261221
FONT_FAMILY = "WenQuanYi Zen Hei"
FONT_PATH = Path(font_manager.findfont(FONT_FAMILY, fallback_to_default=False))
METHOD_LABELS = {"fixed": "固定退化", "random": "随机退化", "conditioned": "条件感知", "rrns": "RRNS"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(row: Mapping[str, Any], field: str) -> float | None:
    value = row.get(field)
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _finite(values: Sequence[float | None]) -> np.ndarray:
    return np.asarray([value for value in values if value is not None and math.isfinite(value)], dtype=np.float64)


def _bootstrap_ci(values: Sequence[float | None], *, seed: int) -> tuple[float | None, float | None, int]:
    array = _finite(values)
    if array.size < 2:
        return None, None, int(array.size)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, array.size, size=(BOOTSTRAP_REPLICATES, array.size))
    means = array[draws].mean(axis=1, dtype=np.float64)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high), int(array.size)


def _mean(values: Sequence[float | None]) -> float | None:
    array = _finite(values)
    return float(np.mean(array, dtype=np.float64)) if array.size else None


def _max_optional(values: Sequence[float | None]) -> float | None:
    array = _finite(values)
    return float(np.max(array)) if array.size else None


def _group_map(rows: Sequence[Mapping[str, Any]], *, field: str) -> dict[int, float | None]:
    result: dict[int, float | None] = {}
    for row in rows:
        group_id = int(row["group_id"])
        if group_id in result:
            raise ValueError(f"group {group_id} 在指定方法/level重复")
        result[group_id] = _number(row, field)
    return result


def _paired_change(
    reference_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
    *,
    field: str,
    direction: str,
) -> dict[str, Any]:
    reference = _group_map(reference_rows, field=field)
    comparison = _group_map(comparison_rows, field=field)
    if set(reference) != set(comparison):
        raise ValueError(f"{field}配对group IDs不一致")
    deltas: list[float | None] = []
    for group_id in sorted(reference):
        a, b = reference[group_id], comparison[group_id]
        if a is None or b is None:
            deltas.append(None)
        elif direction == "reference_minus_comparison":
            deltas.append(a - b)
        elif direction == "comparison_minus_reference":
            deltas.append(b - a)
        elif direction == "abs_comparison_minus_abs_reference":
            deltas.append(abs(b) - abs(a))
        else:
            raise ValueError(f"未知paired direction：{direction}")
    low, high, count = _bootstrap_ci(
        deltas,
        seed=BOOTSTRAP_SEED + derive_seed(f"phase-l-l4-v3-bootstrap:{field}:{direction}") % 100_000,
    )
    return {"mean": _mean(deltas), "ci95_low": low, "ci95_high": high, "paired_group_count": count,
            "paired_deltas": deltas}


def _rows_for(
    rows: Sequence[Mapping[str, str]],
    *,
    factor: str,
    mode: str,
    level: float | str,
) -> list[dict[str, str]]:
    selected = [row for row in rows if row["factor"] == factor and row["mode"] == mode]
    if isinstance(level, str):
        return [row for row in selected if row["factor_level"] == level]
    return [row for row in selected if math.isclose(float(row["factor_level"]), float(level), abs_tol=1e-9)]


def _comparison_summary(
    fixed_rows: Sequence[Mapping[str, str]],
    method_rows: Sequence[Mapping[str, str]],
) -> dict[str, dict[str, Any]]:
    rules = {
        "psnr_db": "reference_minus_comparison",
        "ssim": "reference_minus_comparison",
        "radiometric_bias": "abs_comparison_minus_abs_reference",
        "bright_integral_relative_error": "comparison_minus_reference",
        "edge_amplitude_mae": "comparison_minus_reference",
    }
    return {field: _paired_change(fixed_rows, method_rows, field=field, direction=direction)
            for field, direction in rules.items()}


def _paired_response_summary(
    fixed_rows: Sequence[Mapping[str, str]],
    level_rows: Sequence[Mapping[str, str]],
) -> dict[str, Any]:
    nominal_map = _group_map(fixed_rows, field="psnr_db")
    level_map = _group_map(level_rows, field="psnr_db")
    if set(nominal_map) != set(level_map):
        raise ValueError("输入退化level与nominal必须使用同一development group集合")
    dpsnr = [
        None if nominal_map[group] is None or level_map[group] is None
        else nominal_map[group] - level_map[group]
        for group in sorted(nominal_map)
    ]
    nominal_ssim = _group_map(fixed_rows, field="ssim")
    level_ssim = _group_map(level_rows, field="ssim")
    dssim = [
        None if nominal_ssim[group] is None or level_ssim[group] is None
        else nominal_ssim[group] - level_ssim[group]
        for group in sorted(nominal_ssim)
    ]
    result: dict[str, Any] = {
        "psnr_drop_db": _mean(dpsnr),
        "psnr_drop_ci95": list(_bootstrap_ci(dpsnr, seed=BOOTSTRAP_SEED + 1)[:2]),
        "ssim_drop": _mean(dssim),
        "ssim_drop_ci95": list(_bootstrap_ci(dssim, seed=BOOTSTRAP_SEED + 2)[:2]),
    }
    comparisons = _comparison_summary(fixed_rows, level_rows)
    for field in ("radiometric_bias", "bright_integral_relative_error", "edge_amplitude_mae"):
        values = comparisons[field]
        result[f"{field}_increase"] = values["mean"]
        result[f"{field}_increase_ci95"] = [values["ci95_low"], values["ci95_high"]]
        result[f"{field}_paired_group_count"] = values["paired_group_count"]
    return result


def _summary_by_level(rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault((row["factor"], row["factor_level"], row["mode"]), []).append(dict(row))
    result = []
    for (factor, level, mode), selected in grouped.items():
        record: dict[str, Any] = {"factor": factor, "factor_level": level, "mode": mode,
                                  "group_count": len(selected)}
        for index, field in enumerate(("psnr_db", "ssim", "radiometric_bias", "rmse", "mae",
                                       "homogeneous_residual_std", "edge_amplitude_mae",
                                       "bright_integral_relative_error")):
            values = [_number(row, field) for row in selected]
            record[f"{field}_mean"] = _mean(values)
            if field in {"psnr_db", "ssim"}:
                low, high, _ = _bootstrap_ci(values, seed=BOOTSTRAP_SEED + index)
                record[f"{field}_ci95_low"] = low
                record[f"{field}_ci95_high"] = high
            if field == "edge_amplitude_mae":
                record["edge_amplitude_mae_n"] = int(_finite(values).size)
        result.append(record)
    return result


def _target_level_summary(target_rows: Sequence[Mapping[str, str]], factor: str) -> list[dict[str, Any]]:
    levels = sorted({float(row["factor_level"]) for row in target_rows if row["factor"] == factor})
    output = []
    for level in levels:
        selected = [row for row in target_rows if row["factor"] == factor
                    and math.isclose(float(row["factor_level"]), level, abs_tol=1e-9)]
        record: dict[str, Any] = {"factor": factor, "factor_level": level, "group_count": len(selected)}
        for field in ("equal_mean_bias", "equal_mean_mae", "equal_mean_rmse", "between_reference_variance",
                      "rrns_target_bias", "rrns_target_mae", "rrns_target_rmse", "rrns_masked_fraction"):
            record[f"{field}_mean"] = _mean([_number(row, field) for row in selected])
        output.append(record)
    return output


def _factor_effects(rows: Sequence[Mapping[str, str]], target_rows: Sequence[Mapping[str, str]]) -> list[dict[str, Any]]:
    effects: list[dict[str, Any]] = []
    for factor in FACTOR_LEVELS:
        if factor in INPUT_FACTORS:
            nominal = NOMINAL[factor]
            fixed_nominal = _rows_for(rows, factor=factor, mode="fixed", level=nominal)
            if not fixed_nominal:
                raise ValueError(f"缺少{factor} fixed anchor nominal rows")
            per_level: list[tuple[float, dict[str, Any]]] = []
            level_rows_by_value: dict[float, list[dict[str, str]]] = {}
            for level in FACTOR_LEVELS[factor]:
                fixed_level = _rows_for(rows, factor=factor, mode="fixed", level=level)
                if len(fixed_level) != len(fixed_nominal):
                    raise ValueError(f"{factor}@{level} group coverage不完整")
                summary = _paired_response_summary(fixed_nominal, fixed_level)
                level_rows_by_value[float(level)] = fixed_level
                per_level.append((float(level), summary))
            worst_level, worst_summary = max(per_level, key=lambda item: (item[1]["psnr_drop_db"], item[0]))
            guard_values = {
                "psnr": max(item[1]["psnr_drop_db"] for item in per_level),
                "ssim": max(item[1]["ssim_drop"] for item in per_level),
                "radiometric_bias": _max_optional(item[1]["radiometric_bias_increase"] for item in per_level),
                "bright_integral_relative_error": _max_optional(
                    item[1]["bright_integral_relative_error_increase"] for item in per_level
                ),
                "edge_amplitude_mae": _max_optional(
                    item[1]["edge_amplitude_mae_increase"] for item in per_level
                ),
            }
            target_level = worst_level
            estimation = "paired_fixed_anchor_input_response"
            response_details = {str(level): summary for level, summary in per_level}
        else:
            fixed_nominal = _rows_for(rows, factor=factor, mode="fixed", level="training_range")
            random_nominal = _rows_for(rows, factor=factor, mode="random", level="training_range")
            if len(fixed_nominal) != len(random_nominal) or not fixed_nominal:
                raise ValueError(f"{factor}参考污染的nominal input group rows缺失")
            comparison = _comparison_summary(fixed_nominal, random_nominal)
            guard_values = {
                "psnr": comparison["psnr_db"]["mean"],
                "ssim": comparison["ssim"]["mean"],
                "radiometric_bias": comparison["radiometric_bias"]["mean"],
                "bright_integral_relative_error": comparison["bright_integral_relative_error"]["mean"],
                "edge_amplitude_mae": comparison["edge_amplitude_mae"]["mean"],
            }
            per_level = _target_level_summary(target_rows, factor)
            if not per_level:
                raise ValueError(f"{factor}缺少按level target污染诊断")
            worst_target = max(
                per_level,
                key=lambda item: (item["equal_mean_rmse_mean"], abs(item["equal_mean_bias_mean"]),
                                  float(item["factor_level"])),
            )
            target_level = float(worst_target["factor_level"])
            worst_summary = {
                "psnr_drop_db": comparison["psnr_db"]["mean"],
                "psnr_drop_ci95": [comparison["psnr_db"]["ci95_low"], comparison["psnr_db"]["ci95_high"]],
                "ssim_drop": comparison["ssim"]["mean"],
                "ssim_drop_ci95": [comparison["ssim"]["ci95_low"], comparison["ssim"]["ci95_high"]],
                "radiometric_bias_increase": comparison["radiometric_bias"]["mean"],
                "bright_integral_relative_error_increase": comparison["bright_integral_relative_error"]["mean"],
                "edge_amplitude_mae_increase": comparison["edge_amplitude_mae"]["mean"],
            }
            estimation = "random_reference_distribution_vs_fixed_anchor_on_nominal_input"
            response_details = {"training_range": comparison}

        thresholds = {
            "psnr": worst_summary.get("psnr_drop_db", 0.0) >= 0.5,
            "ssim": guard_values["ssim"] is not None and guard_values["ssim"] >= 0.01,
            "radiometric_bias": guard_values["radiometric_bias"] is not None
            and guard_values["radiometric_bias"] >= 0.02,
            "bright_integral_relative_error": guard_values["bright_integral_relative_error"] is not None
            and guard_values["bright_integral_relative_error"] >= 0.1,
            "edge_amplitude_mae": guard_values["edge_amplitude_mae"] is not None
            and guard_values["edge_amplitude_mae"] >= 0.02,
        }
        effects.append({
            "factor": factor,
            "side": "input" if factor in INPUT_FACTORS else "reference_supervision",
            "estimand": estimation,
            "severity_psnr_drop_db": worst_summary.get("psnr_drop_db"),
            "selected_level": target_level,
            "qualifies_for_combination": any(thresholds.values()),
            "thresholds_met": thresholds,
            "screen_summary": worst_summary,
            "guardrail_increases": guard_values,
            "response_by_level": response_details,
            "reference_target_diagnostics_by_level": per_level if factor in REFERENCE_FACTORS else None,
        })
    return effects


def _combination_feasible(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """只允许满足输入—参考—参考协方差约束的联合参考噪声条件。"""
    selected = {str(first["factor"]): float(first["selected_level"]),
                str(second["factor"]): float(second["selected_level"])}
    if "input_reference_noise_correlation" not in selected:
        return True
    rho_input_reference = selected["input_reference_noise_correlation"]
    rho_reference_pair = selected.get("reference_noise_correlation", 0.36)
    return rho_input_reference * rho_input_reference <= rho_reference_pair + 1e-12


def _select_combination_effects(
    effects: Sequence[Mapping[str, Any]],
    *,
    factor_order: Mapping[str, int],
) -> list[Mapping[str, Any]]:
    qualified = [item for item in effects if item["qualifies_for_combination"]]
    ranked = sorted(
        qualified or list(effects),
        key=lambda item: (-float(item["severity_psnr_drop_db"]), factor_order[str(item["factor"])]),
    )
    if not qualified:
        return ranked[:1]
    selected: list[Mapping[str, Any]] = []
    for candidate in ranked:
        if not selected or all(_combination_feasible(candidate, current) for current in selected):
            selected.append(candidate)
        if len(selected) == 2:
            break
    return selected or ranked[:1]


def _plot_input_responses(summary_rows: Sequence[Mapping[str, Any]], output: Path) -> None:
    factors = tuple(factor for factor in FACTOR_LEVELS if factor in INPUT_FACTORS)
    plt.rcParams.update({"font.family": FONT_FAMILY, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    colors = {"fixed": "#333333", "random": "#1764ab", "conditioned": "#e87500", "rrns": "#2b8a3e"}
    for axis, factor in zip(axes.flat, factors):
        for mode in METHODS:
            selected = [row for row in summary_rows if row["factor"] == factor and row["mode"] == mode]
            selected.sort(key=lambda row: float(row["factor_level"]))
            axis.plot([float(row["factor_level"]) for row in selected],
                      [row["psnr_db_mean"] for row in selected], marker="o", linewidth=1.7,
                      label=METHOD_LABELS[mode], color=colors[mode])
            axis.fill_between([float(row["factor_level"]) for row in selected],
                              [row["psnr_db_ci95_low"] for row in selected],
                              [row["psnr_db_ci95_high"] for row in selected],
                              color=colors[mode], alpha=0.12, linewidth=0)
        axis.set_title(factor)
        axis.set_xlabel(factor)
        axis.set_ylabel("开发集 clean-HR PSNR (dB)")
        axis.grid(True, alpha=0.22)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("L4 输入退化下的开发集恢复响应")
    fig.savefig(output, dpi=180, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def _plot_target_diagnostics(target_summary: Sequence[Mapping[str, Any]], output: Path) -> None:
    factors = tuple(factor for factor in FACTOR_LEVELS if factor in REFERENCE_FACTORS)
    plt.rcParams.update({"font.family": FONT_FAMILY, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for axis, factor in zip(axes.flat, factors):
        selected = sorted((row for row in target_summary if row["factor"] == factor),
                          key=lambda row: float(row["factor_level"]))
        levels = [float(row["factor_level"]) for row in selected]
        axis.plot(levels, [row["equal_mean_rmse_mean"] for row in selected], marker="o",
                  linewidth=1.8, label="8参考等权均值")
        axis.plot(levels, [row["rrns_target_rmse_mean"] for row in selected], marker="s",
                  linewidth=1.8, label="RRNS目标")
        axis.set_title(factor)
        axis.set_xlabel(factor)
        axis.set_ylabel("监督目标相对clean HR的RMSE")
        axis.grid(True, alpha=0.22)
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("L4 参考监督目标污染统计")
    fig.savefig(output, dpi=180, facecolor="white")
    fig.savefig(output.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def analyze_phase_l_l4_v3(*, matrix_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    matrix = Path(matrix_dir)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    status_path = matrix / "matrix_status.json"
    result_path = matrix / "matrix_results.json"
    dataset_path = matrix / "dataset_manifest.json"
    metrics_path = matrix / "development_factor_screen/per_group_metrics.csv"
    target_path = matrix / "development_factor_screen/reference_target_diagnostics.csv"
    if not all(path.is_file() for path in (status_path, result_path, dataset_path, metrics_path, target_path)):
        raise FileNotFoundError("L4分析所需的冻结screen结果文件不完整")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    results = json.loads(result_path.read_text(encoding="utf-8"))
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    if status.get("status") != "development_screen_complete_combination_unselected":
        raise ValueError("L4单因素screen必须完整，且尚未选择组合因素")
    for flags in (status, results, dataset):
        if any(flags.get(name) is not False for name in
               ("test_set_accessed", "test_set_used", "evaluation_l4_accessed", "l6_evaluation_accessed", "stress_accessed")):
            raise ValueError("L4 screen flags必须显式为false")
    if _sha256(metrics_path) != results.get("development_per_group_metrics_sha256"):
        raise ValueError("L4 development per-group metrics SHA256不匹配")
    if _sha256(target_path) != results.get("reference_target_diagnostics_sha256"):
        raise ValueError("L4 reference target diagnostics SHA256不匹配")
    protocol_path = Path(__file__).resolve().parents[1] / "protocols/phase_l/phase_l_l4_screen_v3.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha = _sha256(protocol_path)
    if protocol_sha != results.get("protocol_sha256"):
        raise ValueError("L4结果绑定的protocol SHA256与当前v3协议不一致")
    rows = _read_csv(metrics_path)
    target_rows = _read_csv(target_path)
    if not rows or not target_rows:
        raise ValueError("L4 metrics CSV不得为空")
    unique_keys = [(row["mode"], row["factor"], row["factor_level"], row["group_id"]) for row in rows]
    if len(set(unique_keys)) != len(unique_keys):
        raise ValueError("L4 metrics含重复method/factor/level/group行")
    development_ids = set(int(value) for value in dataset["selection_development_l4_nominal"]["group_ids"])
    if not development_ids:
        raise ValueError("development_l4 group manifest为空")
    for factor in FACTOR_LEVELS:
        levels: Sequence[float | str] = FACTOR_LEVELS[factor] if factor in INPUT_FACTORS else ("training_range",)
        for level in levels:
            for method in METHODS:
                selected = _rows_for(rows, factor=factor, mode=method, level=level)
                ids = {int(row["group_id"]) for row in selected}
                if ids != development_ids:
                    raise ValueError(f"{factor}/{method}/{level} development group coverage不一致")
    for factor in REFERENCE_FACTORS:
        if not any(row["factor"] == factor for row in target_rows):
            raise ValueError(f"{factor}缺少参考target污染诊断")

    summary_rows = _summary_by_level(rows)
    target_summary = [row for factor in REFERENCE_FACTORS for row in _target_level_summary(target_rows, factor)]
    effects = _factor_effects(rows, target_rows)
    factor_order = {factor: index for index, factor in enumerate(FACTOR_LEVELS)}
    qualified = [item for item in effects if item["qualifies_for_combination"]]
    selected_effects = _select_combination_effects(effects, factor_order=factor_order)
    selected_factors = [{"factor": item["factor"], "side": item["side"], "level": item["selected_level"],
                         "qualifies_for_combination": item["qualifies_for_combination"]}
                        for item in selected_effects]
    output.mkdir(parents=True, exist_ok=False)
    summary_csv = output / "factor_response_summary.csv"
    target_csv = output / "reference_target_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = list(summary_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    with target_csv.open("w", encoding="utf-8", newline="") as stream:
        fieldnames = list(target_summary[0])
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(target_summary)
    _plot_input_responses(summary_rows, output / "l4_input_degradation_response.png")
    _plot_target_diagnostics(target_summary, output / "l4_reference_target_contamination.png")
    decision = {
        "status": "development_factor_selection_complete",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha,
        "matrix_dir": str(matrix.resolve()),
        "matrix_results_sha256": _sha256(result_path),
        "development_metrics_sha256": _sha256(metrics_path),
        "reference_target_diagnostics_sha256": _sha256(target_path),
        "analysis_code_sha256": _sha256(Path(__file__).resolve()),
        "development_group_count": len(development_ids),
        "factor_effects": effects,
        "selection_rule": "qualified factors ranked by predeclared PSNR drop; at most two covariance-feasible factors; if none qualify, select the greatest exploratory PSNR drop factor",
        "combination_feasibility_rule": "rho_input_reference^2 <= rho_reference_pair; when input-reference correlation is selected without a reference-pair factor, rho_reference_pair=0.36",
        "selected_factors": selected_factors,
        "selected_factor_count": len(selected_factors),
        "qualified_factor_count": len(qualified),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    _write_json(output / "l4_factor_decision.json", decision)
    _write_json(output / "analysis_manifest.json", {
        "status": "complete",
        "input_hashes": {
            "matrix_status_sha256": _sha256(status_path),
            "matrix_results_sha256": _sha256(result_path),
            "dataset_manifest_sha256": _sha256(dataset_path),
            "per_group_metrics_sha256": _sha256(metrics_path),
            "reference_target_diagnostics_sha256": _sha256(target_path),
            "protocol_sha256": protocol_sha,
            "font_sha256": _sha256(FONT_PATH),
        },
        "outputs": {
            path.name: _sha256(path) for path in (summary_csv, target_csv,
                output / "l4_input_degradation_response.png",
                output / "l4_input_degradation_response.pdf",
                output / "l4_reference_target_contamination.png",
                output / "l4_reference_target_contamination.pdf",
                output / "l4_factor_decision.json")
        },
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(description="分析Phase L L4 v3单因素development screen")
    parser.add_argument("--matrix-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = analyze_phase_l_l4_v3(matrix_dir=args.matrix_dir, output_dir=args.output_dir)
    print(json.dumps({"status": result["status"], "selected_factors": result["selected_factors"]},
                     ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
