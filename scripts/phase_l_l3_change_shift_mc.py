"""局部变化与亚像素错位下多参考目标机制的 CPU Monte Carlo。"""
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

from scripts.phase_l_l3_estimated_look_weights_mc import estimate_look_weights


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


def _draw_scene_parameters(rng: np.random.Generator, batch: int) -> dict[str, np.ndarray]:
    return {
        "family": rng.integers(0, 4, size=(batch, 1)),
        "base": rng.uniform(0.2, 0.65, size=(batch, 1)),
        "gradient_x": rng.uniform(-0.12, 0.12, size=(batch, 1)),
        "gradient_y": rng.uniform(-0.12, 0.12, size=(batch, 1)),
        "edge_angle": rng.uniform(0.0, 2.0 * np.pi, size=(batch, 1)),
        "edge_offset": rng.uniform(-0.6, 0.6, size=(batch, 1)),
        "edge_width": rng.uniform(0.2, 0.5, size=(batch, 1)),
        "edge_low": rng.uniform(0.12, 0.28, size=(batch, 1)),
        "edge_high": rng.uniform(0.72, 0.9, size=(batch, 1)),
        "scatter_x": rng.uniform(-0.4, 0.4, size=(batch, 1)),
        "scatter_y": rng.uniform(-0.4, 0.4, size=(batch, 1)),
        "scatter_sigma": rng.uniform(0.25, 0.8, size=(batch, 1)),
        "scatter_base": rng.uniform(0.1, 0.25, size=(batch, 1)),
        "scatter_amplitude": rng.uniform(0.4, 0.65, size=(batch, 1)),
    }


def _evaluate_scene(parameters: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    family = parameters["family"]
    homogeneous = np.broadcast_to(parameters["base"], x.shape)
    ramp = np.clip(
        parameters["base"] + parameters["gradient_x"] * x + parameters["gradient_y"] * y,
        0.05,
        0.95,
    )
    signed_distance = (
        x * np.cos(parameters["edge_angle"])
        + y * np.sin(parameters["edge_angle"])
        - parameters["edge_offset"]
    )
    edge = parameters["edge_low"] + (parameters["edge_high"] - parameters["edge_low"]) / (
        1.0 + np.exp(-np.clip(signed_distance / parameters["edge_width"], -30.0, 30.0))
    )
    squared_distance = np.square(x - parameters["scatter_x"]) + np.square(y - parameters["scatter_y"])
    scatterer = parameters["scatter_base"] + parameters["scatter_amplitude"] * np.exp(
        -0.5 * squared_distance / np.square(parameters["scatter_sigma"])
    )
    return np.where(family == 0, homogeneous, np.where(family == 1, ramp, np.where(family == 2, edge, scatterer)))


def _summarize(errors: np.ndarray) -> dict[str, Any]:
    bias = float(errors.mean())
    bias_mcse = float(errors.std(ddof=1) / np.sqrt(errors.size))
    squared = np.square(errors)
    return {
        "bias": bias,
        "bias_mc_standard_error": bias_mcse,
        "five_se_bias_check": bool(abs(bias) <= 5.0 * bias_mcse),
        "mse": float(squared.mean()),
        "mse_mc_standard_error": float(squared.std(ddof=1) / np.sqrt(squared.size)),
    }


def simulate(protocol: dict[str, Any], *, chunk_size: int = 32) -> dict[str, Any]:
    design = protocol["design"]
    looks = np.asarray(design["true_looks"], dtype=np.float64)
    n_refs = int(design["references_per_fusion"])
    n_calibration = int(design["calibration_pixel_count"])
    replicates = int(design["replicates_per_condition"])
    changed_refs = int(design["local_change_reference_count"])
    if looks.shape != (n_refs,) or np.any(looks <= 0.0):
        raise ValueError("协议 looks 数量或取值非法")
    if n_calibration < 16 or replicates < 1000 or chunk_size < 1:
        raise ValueError("校准像元、重复数或 batch 参数过小")
    if not 1 <= changed_refs < n_refs:
        raise ValueError("局部变化参考数必须在 1 与参考总数之间")
    conditions = design["conditions"]
    if not conditions or len({row["id"] for row in conditions}) != len(conditions):
        raise ValueError("条件列表为空或条件 ID 重复")
    allowed = {"none", "local_change", "registration_shift"}
    for row in conditions:
        if row["factor"] not in allowed or float(row["level"]) < 0.0:
            raise ValueError("条件因子或幅度非法")
        if row["factor"] == "none" and float(row["level"]) != 0.0:
            raise ValueError("基线条件幅度必须为 0")

    rng = np.random.default_rng(int(design["seed"]))
    equal_weights = np.full(n_refs, 1.0 / n_refs, dtype=np.float64)
    known_weights = looks / looks.sum()
    method_names = ("equal_mean", "independent_calibration_weight", "known_looks_precision")
    records: list[dict[str, Any]] = []
    bias_checks: list[bool] = []

    for condition in conditions:
        factor = condition["factor"]
        level = float(condition["level"])
        errors = {name: np.empty(replicates, dtype=np.float64) for name in method_names}
        structural_errors = {name: np.empty(replicates, dtype=np.float64) for name in method_names}
        estimated_weight_sum = np.zeros(n_refs, dtype=np.float64)
        cursor = 0
        while cursor < replicates:
            batch = min(chunk_size, replicates - cursor)
            parameters = _draw_scene_parameters(rng, batch)
            if factor == "registration_shift":
                angles = rng.uniform(0.0, 2.0 * np.pi, size=(batch, n_refs))
                x = level * np.cos(angles)
                y = level * np.sin(angles)
            else:
                x = np.zeros((batch, n_refs), dtype=np.float64)
                y = np.zeros((batch, n_refs), dtype=np.float64)
            target = _evaluate_scene(parameters, np.zeros((batch, 1)), np.zeros((batch, 1)))[:, 0]
            clean_references = _evaluate_scene(parameters, x, y)
            if factor == "local_change" and level > 0.0:
                changed_order = np.argsort(rng.random((batch, n_refs)), axis=1)
                changed_mask = np.zeros((batch, n_refs), dtype=bool)
                changed_mask[np.arange(batch)[:, None], changed_order[:, :changed_refs]] = True
                clean_references = clean_references * np.where(changed_mask, 1.0 + level, 1.0)

            calibration = rng.gamma(
                shape=looks.reshape(1, n_refs, 1),
                scale=(1.0 / looks).reshape(1, n_refs, 1),
                size=(batch, n_refs, n_calibration),
            )
            estimated_weights = estimate_look_weights(calibration)
            noise = rng.gamma(
                shape=looks.reshape(1, n_refs),
                scale=(1.0 / looks).reshape(1, n_refs),
                size=(batch, n_refs),
            )
            noisy_references = clean_references * noise
            weights = {
                "equal_mean": np.broadcast_to(equal_weights, (batch, n_refs)),
                "independent_calibration_weight": estimated_weights,
                "known_looks_precision": np.broadcast_to(known_weights, (batch, n_refs)),
            }
            stop = cursor + batch
            for name, row_weights in weights.items():
                prediction = np.sum(noisy_references * row_weights, axis=1)
                noiseless_prediction = np.sum(clean_references * row_weights, axis=1)
                errors[name][cursor:stop] = prediction - target
                structural_errors[name][cursor:stop] = noiseless_prediction - target
            estimated_weight_sum += estimated_weights.sum(axis=0)
            cursor = stop

        summaries = {name: _summarize(values) for name, values in errors.items()}
        structural = {name: _summarize(values) for name, values in structural_errors.items()}
        checks = {name: summary["five_se_bias_check"] for name, summary in summaries.items()}
        bias_checks.extend(checks.values())
        estimated_mse = summaries["independent_calibration_weight"]["mse"]
        equal_mse = summaries["equal_mean"]["mse"]
        records.append(
            {
                "condition_id": condition["id"],
                "factor": factor,
                "level": level,
                "methods": summaries,
                "noise_free_structural_error": structural,
                "mean_normalized_estimated_weight_vector": (estimated_weight_sum / replicates).tolist(),
                "bias_checks_by_method": checks,
                "condition_useful_under_protocol_rule": bool(all(checks.values()) and estimated_mse < equal_mse),
            }
        )
    return {
        "status": "complete",
        "protocol_id": protocol["protocol_id"],
        "seed": int(design["seed"]),
        "replicates_per_condition": replicates,
        "conditions_count": len(records),
        "bias_checks_passed": int(sum(bias_checks)),
        "bias_checks_total": len(bias_checks),
        "all_bias_checks_passed": bool(all(bias_checks)),
        "useful_condition_count": int(sum(row["condition_useful_under_protocol_rule"] for row in records)),
        "records": records,
        "interpretation_zh": "独立 Gamma 噪声乘以四类解析局部表面；用于隔离局部强度变化与配准错位对目标估计的影响，不代表真实 SAR、空间 speckle、变化掩码或模型训练。",
        "test_set_accessed": False,
        "test_set_used": False,
    }


def run_diagnostic(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_l_l3_change_shift_mc_v1":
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
    (output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n", encoding="utf-8")
    try:
        result = simulate(protocol)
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
            "protocol_sha256": _sha256(protocol_file),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    labels = [row["condition_id"].replace("_", "\n") for row in result["records"]]
    x = np.arange(len(labels))
    colors = {"independent_calibration_weight": "#456B8A", "known_looks_precision": "#BD5A52"}
    legend = {"independent_calibration_weight": "独立校准 looks", "known_looks_precision": "已知 looks 权重"}
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "WenQuanYi Zen Hei",
            "axes.unicode_minus": False,
            "font.size": 8,
        }
    ):
        figure, axis = plt.subplots(figsize=(8.2, 4.6))
        width = 0.34
        for offset, method in zip((-width / 2.0, width / 2.0), colors):
            ratios = [
                row["methods"][method]["mse"] / row["methods"]["equal_mean"]["mse"]
                for row in result["records"]
            ]
            axis.bar(x + offset, ratios, width=width, color=colors[method], label=legend[method])
        axis.axhline(1.0, color="#555555", linewidth=0.9, linestyle="--", label="等权均值")
        axis.set_xticks(x, labels)
        axis.set_ylabel("相对等权均值的目标 MSE")
        axis.set_title("局部变化与亚像素错位下的参考权重误差")
        axis.grid(axis="y", alpha=0.2)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(output / "figures/l3_change_shift_mse.png", dpi=180)
        plt.close(figure)

    root = Path(__file__).resolve().parents[1]
    source = root / "scripts/phase_l_l3_change_shift_mc.py"
    font = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    _write_json(output / "results.json", result)
    _write_json(
        output / "manifest.json",
        {
            "run_id": output.name,
            "status": result["status"],
            "protocol_sha256": result["protocol_sha256"],
            "source_sha256": _sha256(source),
            "figure_font_path": str(font) if font.is_file() else None,
            "figure_font_sha256": _sha256(font) if font.is_file() else None,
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
        },
    )
    _write_json(
        output / "status.json",
        {
            "status": result["status"],
            "useful_condition_count": result["useful_condition_count"],
            "conditions_count": result["conditions_count"],
            "bias_checks_passed": result["bias_checks_passed"],
            "bias_checks_total": result["bias_checks_total"],
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    print(
        "L3 局部变化/错位机制筛查完成："
        f"有用条件 {result['useful_condition_count']}/{result['conditions_count']}；"
        f"偏差检查 {result['bias_checks_passed']}/{result['bias_checks_total']}。"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 局部变化与亚像素错位 Gamma 机制 Monte Carlo")
    parser.add_argument("--protocol", default="protocols/phase_l/phase_l_l3_change_shift_mc_v1.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_diagnostic(args.protocol, args.output_dir)


if __name__ == "__main__":
    main()
