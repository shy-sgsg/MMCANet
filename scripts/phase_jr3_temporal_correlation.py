"""JR3：检验时间中心化与参考共享误差造成的残差相关。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from phase_j_statistics import gamma_speckle
from phase_jr2_texture_speckle import texture_field


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr3_temporal_correlation_v1_20261204.json"
DEFAULT_OUTPUT = ROOT / "experiments/phase_jr3_temporal_correlation_20261204_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def centered_residuals(values: np.ndarray) -> np.ndarray:
    series = np.asarray(values, dtype=np.float64)
    if series.ndim < 2 or series.shape[0] < 2 or not np.isfinite(series).all() or np.any(series <= 0):
        raise ValueError("C0 输入必须是至少两期、有限、正值的时序数组")
    temporal_mean = series.mean(axis=0, keepdims=True)
    if np.any(temporal_mean <= 0):
        raise ValueError("C0 时间均值必须为正")
    return series / temporal_mean - 1.0


def mean_pairwise_correlation(residuals: np.ndarray) -> float:
    values = np.asarray(residuals, dtype=np.float64)
    if values.ndim < 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("相关性输入必须是至少两期有限数组")
    flattened = values.reshape(values.shape[0], -1)
    centered = flattened - flattened.mean(axis=1, keepdims=True)
    scales = centered.std(axis=1)
    if np.any(scales <= 1e-12):
        raise ValueError("至少一期残差的空间方差为零")
    correlation = np.corrcoef(centered)
    upper = correlation[np.triu_indices(values.shape[0], k=1)]
    return float(np.mean(upper))


def all_pair_correlation_target(rho: float, time_count: int) -> float:
    """AR(1) 下无序全部时间对相关系数的平均目标。"""
    rho = float(rho)
    if not np.isfinite(rho) or abs(rho) >= 1.0 or isinstance(time_count, bool) or int(time_count) < 2:
        raise ValueError("rho 必须有限且绝对值小于 1；time_count 至少为 2")
    time_count = int(time_count)
    pair_count = time_count * (time_count - 1) / 2
    return float(sum((time_count - lag) * rho**lag for lag in range(1, time_count)) / pair_count)


def independent_reference_residuals(observations: np.ndarray, reference: np.ndarray) -> np.ndarray:
    series = np.asarray(observations, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    if ref.ndim == 3:
        ref = ref.mean(axis=0)
    if series.ndim != 3 or ref.shape != series.shape[1:] or np.any(series <= 0) or np.any(ref <= 0):
        raise ValueError("C1 需要 [T,H,W] 正观测与同网格正参考")
    return series / ref[None] - 1.0


def crossfit_reference_residuals(observations: np.ndarray) -> np.ndarray:
    series = np.asarray(observations, dtype=np.float64)
    if series.ndim != 3 or series.shape[0] < 4 or series.shape[0] % 2 or np.any(series <= 0):
        raise ValueError("C2 需要至少 4 期偶数长度正观测")
    residuals = np.empty_like(series)
    indices = np.arange(series.shape[0])
    for parity in (0, 1):
        target_indices = indices[indices % 2 == parity]
        reference_indices = indices[indices % 2 != parity]
        reference = series[reference_indices].mean(axis=0)
        residuals[target_indices] = series[target_indices] / reference[None] - 1.0
    return residuals


def estimate_rho_from_differences(normalized_residuals: np.ndarray) -> float:
    residuals = np.asarray(normalized_residuals, dtype=np.float64)
    if residuals.ndim < 2 or residuals.shape[0] < 2 or not np.isfinite(residuals).all():
        raise ValueError("C3 需要至少两期有限残差")
    denominator = float(np.mean(residuals[:-1] ** 2))
    if denominator <= 1e-12:
        raise ValueError("C3 残差方差过小，相关性未定义")
    difference_variance = float(np.mean(np.diff(residuals, axis=0) ** 2))
    return float(1.0 - 0.5 * difference_variance / denominator)


def _reference_lengths(time_count: int) -> list[int]:
    candidates = [max(1, time_count // 4), max(2, time_count // 2), time_count]
    return list(dict.fromkeys(candidates))


def _change_factors(name: str, time_count: int) -> np.ndarray:
    if name == "stable":
        return np.ones(time_count, dtype=np.float64)
    if name == "step_10":
        return np.where(np.arange(time_count) >= time_count // 2, 1.10, 1.0)
    if name == "linear_10":
        return np.linspace(1.0, 1.10, time_count, dtype=np.float64)
    raise ValueError(f"未知场景变化：{name}")


def simulate(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    config = protocol["simulation"]
    height, width = map(int, config["image_shape"])
    base_seed = int(config["seed_base"])
    looks = int(config["n_looks"])
    rows: list[dict[str, Any]] = []
    cell_index = 0
    for time_count in map(int, config["time_counts"]):
        reference_lengths = _reference_lengths(time_count)
        for rho in map(float, config["true_temporal_power_correlation"]):
            for cv_index, texture_cv in enumerate(map(float, config["texture_cv"])):
                for change_index, change in enumerate(config["scene_changes"]):
                    for replicate in range(int(config["replicates_per_cell"])):
                        cell_index += 1
                        seed = base_seed + time_count * 100_000_000 + int(rho * 10) * 10_000_000 + cv_index * 100_000 + change_index * 10_000 + replicate
                        rng = np.random.default_rng(seed)
                        texture = texture_field(
                            (height, width),
                            texture_cv,
                            np.random.default_rng(seed + 500_000_003),
                            smooth_sigma=2.0,
                        )
                        factors = _change_factors(str(change["name"]), time_count)
                        truth_series = texture[None] * factors[:, None, None]
                        speckle = gamma_speckle(
                            looks,
                            (time_count, height, width),
                            rng,
                            temporal_power_correlation=rho,
                            day_numbers=np.arange(time_count, dtype=np.float64),
                        ).astype(np.float64)
                        observations = truth_series * speckle
                        c0 = centered_residuals(observations)
                        c0_error = float(np.max(np.abs(c0.sum(axis=0))))
                        c0_estimate = mean_pairwise_correlation(c0)
                        c3_truth_normalized = observations / truth_series - 1.0
                        c3_estimate = estimate_rho_from_differences(c3_truth_normalized)
                        c2_residuals = crossfit_reference_residuals(observations)
                        c2_estimate = mean_pairwise_correlation(c2_residuals)
                        reference_noise = gamma_speckle(
                            looks,
                            (max(reference_lengths), height, width),
                            np.random.default_rng(seed + 900_000_007),
                            temporal_power_correlation=rho,
                            day_numbers=np.arange(max(reference_lengths), dtype=np.float64),
                        ).astype(np.float64)
                        common = {
                            "time_count": time_count,
                            "true_rho": rho,
                            "texture_cv_configured": texture_cv,
                            "texture_cv_realized": float(texture.std() / texture.mean()),
                            "scene_change": str(change["name"]),
                            "replicate": replicate,
                            "seed": seed,
                            "n_looks": looks,
                            "centered_residual_sum_max_abs": c0_error,
                        }
                        rows.append({
                            **common,
                            "method": "C0",
                            "reference_length": "self_mean",
                            "estimated_rho": c0_estimate,
                            "correlation_bias": c0_estimate - rho,
                        })
                        rows.append({
                            **common,
                            "method": "C2",
                            "reference_length": time_count // 2,
                            "estimated_rho": c2_estimate,
                            "correlation_bias": c2_estimate - rho,
                        })
                        rows.append({
                            **common,
                            "method": "C3",
                            "reference_length": "truth_normalized_difference",
                            "estimated_rho": c3_estimate,
                            "correlation_bias": c3_estimate - rho,
                        })
                        for periods in reference_lengths:
                            reference = texture * reference_noise[:periods].mean(axis=0)
                            c1_residuals = independent_reference_residuals(observations, reference)
                            c1_estimate = mean_pairwise_correlation(c1_residuals)
                            rows.append({
                                **common,
                                "method": "C1",
                                "reference_length": periods,
                                "estimated_rho": c1_estimate,
                                "correlation_bias": c1_estimate - rho,
                            })
    return rows


def run(output_root: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "PHASE-JR3-TEMPORAL-CORRELATION-V1":
        raise ValueError("JR3 protocol ID mismatch")
    output_root = Path(output_root)
    if not output_root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JR3 结果必须保存在 JDSR 工作区内")
    if output_root.exists():
        raise FileExistsError(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows = simulate(protocol)
    csv_path = output_root / "jr3_temporal_correlation_metrics.csv"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries: dict[str, Any] = {}
    for method in ("C0", "C1", "C2", "C3"):
        method_rows = [row for row in rows if row["method"] == method and row["scene_change"] == "stable" and row["texture_cv_configured"] == 0.0]
        errors = np.asarray([float(row["correlation_bias"]) for row in method_rows], dtype=np.float64)
        summaries[method] = {
            "rows_stable_cv0": len(method_rows),
            "mean_bias_stable_cv0": float(errors.mean()),
            "rmse_stable_cv0": float(np.sqrt(np.mean(errors**2))),
        }
    c0_by_t: dict[str, Any] = {}
    for time_count in map(int, protocol["simulation"]["time_counts"]):
        selected = [row for row in rows if row["method"] == "C0" and row["time_count"] == time_count and row["true_rho"] == 0.0 and row["texture_cv_configured"] == 0.0 and row["scene_change"] == "stable"]
        estimated = float(np.mean([row["estimated_rho"] for row in selected]))
        theoretical = -1.0 / (time_count - 1)
        c0_by_t[str(time_count)] = {
            "mean_estimated_pair_correlation": estimated,
            "exchangeable_centering_value": theoretical,
            "difference_from_centering_value": estimated - theoretical,
            "historical_development_value": float(protocol["historical_comparison"]["development_reported_centered_correlation"]),
            "replicates": len(selected),
        }
    change_summary: dict[str, Any] = {}
    for change in ("stable", "step_10", "linear_10"):
        change_summary[change] = {}
        for method in ("C0", "C1", "C2", "C3"):
            selected = [row for row in rows if row["method"] == method and row["scene_change"] == change]
            change_summary[change][method] = {
                "mean_estimated_rho": float(np.mean([row["estimated_rho"] for row in selected])),
                "mean_absolute_bias": float(np.mean([abs(row["correlation_bias"]) for row in selected])),
                "rmse": float(np.sqrt(np.mean([row["correlation_bias"] ** 2 for row in selected]))),
                "rows": len(selected),
            }
    elapsed = time.perf_counter() - started
    summary = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "source_sha256": _sha256(Path(__file__)),
        "jr2_texture_source_sha256": _sha256(SCRIPT_DIR / "phase_jr2_texture_speckle.py"),
        "phase_j_statistics_source_sha256": _sha256(SCRIPT_DIR / "phase_j_statistics.py"),
        "row_count": len(rows),
        "C0_zero_sum_max_abs": float(max(row["centered_residual_sum_max_abs"] for row in rows)),
        "C0_rho0_stable_cv0_by_time_count": c0_by_t,
        "method_summary_stable_cv0": summaries,
        "scene_change_sensitivity": change_summary,
        "outputs": [csv_path.name],
        "elapsed_seconds": elapsed,
        "real_data_accessed": False,
        "S23E015_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "GLS_started": False,
    }
    summary_path = output_root / "jr3_temporal_correlation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": summary["protocol_sha256"],
        "source_sha256": summary["source_sha256"],
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "output_files": {path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)} for path in sorted(output_root.iterdir()) if path.is_file()},
        "row_count": len(rows),
        "elapsed_seconds": elapsed,
        "real_data_accessed": False,
        "S23E015_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "GLS_started": False,
    }
    (output_root / "jr3_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JR3 时间相关性估计模拟")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    summary = run(args.output_root)
    print(f"JR3 模拟完成：{summary['row_count']} 条方法记录，C0 中心化和最大误差 {summary['C0_zero_sum_max_abs']:.3g}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
