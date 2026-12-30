"""用独立同质校准像元估计 looks 权重的 CPU 机制 Monte Carlo。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def estimate_look_weights(calibration: np.ndarray) -> np.ndarray:
    """从独立校准数据估计每参考 looks，并返回归一化逆变异数权重。

    calibration 形状为 [B,R,N]。每个参考都要求至少两个有限、正值校准样本。
    对 Gamma(L, rate=L/x)，CV²=1/L，因此 mean²/sample_variance 是 L 的矩估计。
    """
    values = np.asarray(calibration, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] < 1 or values.shape[2] < 2:
        raise ValueError("calibration 必须为 [B,R,N] 且 N 至少为 2")
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("calibration 必须全部为有限正值")
    means = values.mean(axis=2)
    variances = values.var(axis=2, ddof=1)
    if not np.isfinite(variances).all() or np.any(variances <= 0.0):
        raise ValueError("校准样本方差必须为有限正值")
    estimated_looks = np.square(means) / variances
    weight_sums = estimated_looks.sum(axis=1, keepdims=True)
    if not np.isfinite(weight_sums).all() or np.any(weight_sums <= 0.0):
        raise ValueError("估计 looks 权重总和必须为有限正值")
    return estimated_looks / weight_sums


def _summarize_errors(errors: np.ndarray, intensity: float) -> dict[str, Any]:
    scaled_errors = errors * intensity
    bias = float(scaled_errors.mean())
    bias_mcse = float(scaled_errors.std(ddof=1) / np.sqrt(scaled_errors.size))
    squared_errors = np.square(scaled_errors)
    return {
        "bias": bias,
        "bias_mc_standard_error": bias_mcse,
        "five_se_bias_check": bool(abs(bias) <= 5.0 * bias_mcse),
        "mse": float(squared_errors.mean()),
        "mse_mc_standard_error": float(squared_errors.std(ddof=1) / np.sqrt(squared_errors.size)),
    }


def _simulate(protocol: dict[str, Any], *, chunk_size: int = 64) -> dict[str, Any]:
    design = protocol["design"]
    looks = np.asarray(design["true_looks"], dtype=np.float64)
    intensities = [float(value) for value in design["clean_intensity_values"]]
    calibration_sizes = [int(value) for value in design["calibration_pixel_counts"]]
    replicates = int(design["replicates_per_condition"])
    if len(looks) != int(design["references_per_fusion"]) or np.any(looks <= 0.0):
        raise ValueError("协议 looks 数量或取值非法")
    if len(set(calibration_sizes)) != len(calibration_sizes) or calibration_sizes != sorted(calibration_sizes):
        raise ValueError("协议校准像元数必须严格递增且不重复")
    if calibration_sizes[0] < 2 or replicates < 1000:
        raise ValueError("协议校准样本或重复数太小")
    if float(design["reference_correlation"]) != 0.0 or float(design["spatial_correlation"]) != 0.0:
        raise ValueError("此协议只支持独立参考和独立校准像元")

    rng = np.random.default_rng(int(design["seed"]))
    max_pixels = calibration_sizes[-1]
    n_sizes = len(calibration_sizes)
    n_refs = len(looks)
    equal_weights = np.full((n_refs,), 1.0 / n_refs, dtype=np.float64)
    oracle_weights = looks / looks.sum()
    error_bank = np.empty((n_sizes, 3, replicates), dtype=np.float64)

    cursor = 0
    while cursor < replicates:
        batch = min(chunk_size, replicates - cursor)
        calibration = rng.gamma(
            shape=looks.reshape(1, n_refs, 1),
            scale=(1.0 / looks).reshape(1, n_refs, 1),
            size=(batch, n_refs, max_pixels),
        )
        target = rng.gamma(
            shape=looks.reshape(1, n_refs),
            scale=(1.0 / looks).reshape(1, n_refs),
            size=(batch, n_refs),
        )
        stop = cursor + batch
        for size_index, pixel_count in enumerate(calibration_sizes):
            estimated_weights = estimate_look_weights(calibration[:, :, :pixel_count])
            estimates = (
                np.sum(target * equal_weights[None, :], axis=1),
                np.sum(target * estimated_weights, axis=1),
                np.sum(target * oracle_weights[None, :], axis=1),
            )
            for method_index, prediction in enumerate(estimates):
                error_bank[size_index, method_index, cursor:stop] = prediction - 1.0
        cursor = stop

    method_names = ("equal_mean", "independent_calibration_weight", "known_looks_oracle")
    analytic_equal_mse_unit = float(np.sum(1.0 / looks) / (n_refs**2))
    analytic_oracle_mse_unit = float(1.0 / looks.sum())
    records: list[dict[str, Any]] = []
    all_bias_checks: list[bool] = []
    for size_index, pixel_count in enumerate(calibration_sizes):
        # Keep one paired unit-intensity realization; physical scale multiplies bias by x and MSE by x².
        unit_summaries = {
            method_names[method_index]: _summarize_errors(error_bank[size_index, method_index], 1.0)
            for method_index in range(len(method_names))
        }
        equal_mse_unit = unit_summaries["equal_mean"]["mse"]
        estimated_mse_unit = unit_summaries["independent_calibration_weight"]["mse"]
        oracle_mse_unit = unit_summaries["known_looks_oracle"]["mse"]
        per_intensity: list[dict[str, Any]] = []
        for intensity in intensities:
            method_metrics: dict[str, Any] = {}
            for method_name, summary in unit_summaries.items():
                scaled = _summarize_errors(error_bank[size_index, method_names.index(method_name)], intensity)
                method_metrics[method_name] = scaled
                all_bias_checks.append(bool(scaled["five_se_bias_check"]))
            per_intensity.append(
                {
                    "clean_intensity": intensity,
                    "methods": method_metrics,
                    "estimated_weight_mse_ratio_vs_equal_mean": float(estimated_mse_unit / equal_mse_unit),
                    "estimated_weight_mse_ratio_vs_known_looks_oracle": float(estimated_mse_unit / oracle_mse_unit),
                    "equal_mean_mse_ratio_vs_analytic": float(equal_mse_unit / analytic_equal_mse_unit),
                    "oracle_mse_ratio_vs_analytic": float(oracle_mse_unit / analytic_oracle_mse_unit),
                }
            )
        records.append({"calibration_pixel_count": pixel_count, "conditions": per_intensity})

    largest = records[-1]["conditions"]
    useful_at_largest = all(
        row["estimated_weight_mse_ratio_vs_equal_mean"] < 1.0
        for row in largest
    )
    return {
        "replicates_per_condition": replicates,
        "seed": int(design["seed"]),
        "true_looks": [int(value) for value in looks],
        "analytic_unit_intensity_mse": {
            "equal_mean": analytic_equal_mse_unit,
            "known_looks_oracle": analytic_oracle_mse_unit,
        },
        "bias_checks_passed": int(sum(all_bias_checks)),
        "bias_checks_total": len(all_bias_checks),
        "all_bias_checks_passed": bool(all(all_bias_checks)),
        "largest_calibration_block_beats_equal_mean_at_all_intensities": bool(useful_at_largest),
        "hypothesis_supported_under_protocol_rule": bool(all(all_bias_checks) and useful_at_largest),
        "records": records,
        "interpretation_zh": "仅检验独立同质 Gamma 表示域中，从独立校准像元估计 looks 后的加权均值机制；不验证真实 SAR、空间相关、场景变化、配准误差或模型恢复收益。",
    }


def run_diagnostic(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_l_l3_independent_look_estimation_mc_v1":
        raise ValueError("协议 ID 不匹配")
    if protocol.get("status") != "FROZEN_BEFORE_RUN":
        raise ValueError("协议尚未冻结")
    if protocol.get("test_set_accessed") is not False or protocol.get("test_set_used") is not False:
        raise ValueError("协议 test flags 必须为 false")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "figures").mkdir()
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    command = shlex.join([sys.executable, *sys.argv])
    (output / "command.txt").write_text(command + "\n", encoding="utf-8")
    try:
        result = _simulate(protocol)
    except Exception as exc:
        _write_json(
            output / "status.json",
            {
                "status": "failed",
                "exception_type": type(exc).__name__,
                "exception": str(exc)[:800],
                "test_set_accessed": False,
                "test_set_used": False,
            },
        )
        raise
    result.update(
        {
            "run_id": output.name,
            "status": "complete",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": _sha256(protocol_file),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "test_set_accessed": False,
            "test_set_used": False,
        }
    )

    sizes = [row["calibration_pixel_count"] for row in result["records"]]
    middle_intensity_index = len(protocol["design"]["clean_intensity_values"]) // 2
    ratios = [
        row["conditions"][middle_intensity_index]["estimated_weight_mse_ratio_vs_equal_mean"]
        for row in result["records"]
    ]
    oracle_ratio = (
        result["analytic_unit_intensity_mse"]["known_looks_oracle"]
        / result["analytic_unit_intensity_mse"]["equal_mean"]
    )
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "WenQuanYi Zen Hei",
            "axes.unicode_minus": False,
            "font.size": 9,
        }
    ):
        figure, axis = plt.subplots(figsize=(6.8, 4.2))
        axis.plot(sizes, ratios, marker="o", linewidth=1.8, color="#456B8A", label="独立校准估计权重")
        axis.axhline(1.0, color="#777777", linewidth=0.9, linestyle="--", label="等权均值")
        axis.axhline(oracle_ratio, color="#4A8A68", linewidth=1.4, label="已知 looks oracle")
        axis.set_xscale("log", base=2)
        axis.set_xlabel("独立校准像元数")
        axis.set_ylabel("相对等权均值的 MSE")
        axis.set_title("校准样本量与 looks 加权误差（x=0.5）")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(output / "figures/l3_estimated_look_mse.png", dpi=180)
        plt.close(figure)

    root = Path(__file__).resolve().parents[1]
    source_path = root / "scripts/phase_l_l3_estimated_look_weights_mc.py"
    font_path = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    manifest = {
        "run_id": output.name,
        "status": result["status"],
        "protocol_sha256": result["protocol_sha256"],
        "source_sha256": _sha256(source_path),
        "figure_font_sha256": _sha256(font_path) if font_path.is_file() else None,
        "figure_font_path": str(font_path) if font_path.is_file() else None,
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip(),
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain", "--untracked-files=all"],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=20,
            ).stdout
        ),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(output / "results.json", result)
    _write_json(output / "manifest.json", manifest)
    _write_json(
        output / "status.json",
        {
            "status": "complete",
            "hypothesis_supported_under_protocol_rule": result[
                "hypothesis_supported_under_protocol_rule"
            ],
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    print(
        "L3 独立校准 looks 权重 CPU 机制筛查完成："
        f"偏差检查 {result['bias_checks_passed']}/{result['bias_checks_total']}；"
        f"最大校准块优于等权={result['largest_calibration_block_beats_equal_mean_at_all_intensities']}。"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 独立 looks 校准权重 CPU 机制 Monte Carlo")
    parser.add_argument("--protocol", default="protocols/phase_l/phase_l_l3_independent_look_estimation_mc_v1.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_diagnostic(args.protocol, args.output_dir)


if __name__ == "__main__":
    main()
