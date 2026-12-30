"""Gamma 边缘保持的多参考相关噪声 CPU 机制 Monte Carlo。"""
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

from scripts.phase_l_l3_estimated_look_weights_mc import estimate_look_weights, _summarize_errors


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


def _draw_gamma_references(
    rng: np.random.Generator,
    *,
    looks: np.ndarray,
    common_shape: float,
    batch: int,
    sample_count: int,
) -> np.ndarray:
    n_refs = len(looks)
    if common_shape < 0.0 or common_shape >= float(looks.min()):
        raise ValueError("common_shape 必须满足 0 <= k < min(looks)")
    if common_shape == 0.0:
        common = np.zeros((batch, 1, sample_count), dtype=np.float64)
    else:
        common_z = rng.gamma(shape=common_shape, scale=1.0, size=(batch, 1, sample_count))
        common = common_z / looks.reshape(1, n_refs, 1)
    residual_shapes = looks - common_shape
    residual = rng.gamma(
        shape=residual_shapes.reshape(1, n_refs, 1),
        scale=(1.0 / looks).reshape(1, n_refs, 1),
        size=(batch, n_refs, sample_count),
    )
    return common + residual


def simulate(protocol: dict[str, Any], *, chunk_size: int = 64) -> dict[str, Any]:
    design = protocol["design"]
    looks = np.asarray(design["true_looks"], dtype=np.float64)
    n_refs = int(design["references_per_fusion"])
    n_pixels = int(design["calibration_pixel_count"])
    replicates = int(design["replicates_per_condition"])
    target_intensity = float(design["target_clean_intensity"])
    common_shapes = [float(value) for value in design["common_gamma_shapes"]]
    if len(looks) != n_refs or np.any(looks <= 0.0):
        raise ValueError("协议 looks 数量或取值非法")
    if n_pixels < 2 or replicates < 1000 or float(design["spatial_correlation"]) != 0.0:
        raise ValueError("协议样本数过少或空间相关设定非法")
    if any(k < 0.0 or k >= float(looks.min()) for k in common_shapes):
        raise ValueError("common_gamma_shapes 超出可行范围")

    rng = np.random.default_rng(int(design["seed"]))
    equal = np.full(n_refs, 1.0 / n_refs, dtype=np.float64)
    known_looks = looks / looks.sum()
    records: list[dict[str, Any]] = []
    all_bias_checks: list[bool] = []
    method_names = ("equal_mean", "independent_calibration_weight", "known_looks_precision", "known_covariance_gls")

    for common_shape in common_shapes:
        covariance = np.diag((looks - common_shape) / np.square(looks))
        covariance += common_shape * np.outer(1.0 / looks, 1.0 / looks)
        gls_raw = np.linalg.solve(covariance, np.ones(n_refs, dtype=np.float64))
        gls_weights = gls_raw / gls_raw.sum()
        errors = np.empty((len(method_names), replicates), dtype=np.float64)
        estimated_weights_sum = np.zeros(n_refs, dtype=np.float64)
        target_references = np.empty((replicates, n_refs), dtype=np.float64)
        cursor = 0
        while cursor < replicates:
            batch = min(chunk_size, replicates - cursor)
            calibration = _draw_gamma_references(
                rng,
                looks=looks,
                common_shape=common_shape,
                batch=batch,
                sample_count=n_pixels,
            )
            estimated_weights = estimate_look_weights(calibration)
            target = _draw_gamma_references(
                rng,
                looks=looks,
                common_shape=common_shape,
                batch=batch,
                sample_count=1,
            )[:, :, 0]
            target_references[cursor : cursor + batch] = target
            predictions = (
                np.sum(target * equal[None, :], axis=1),
                np.sum(target * estimated_weights, axis=1),
                np.sum(target * known_looks[None, :], axis=1),
                np.sum(target * gls_weights[None, :], axis=1),
            )
            stop = cursor + batch
            for method_index, prediction in enumerate(predictions):
                errors[method_index, cursor:stop] = prediction - 1.0
            estimated_weights_sum += estimated_weights.sum(axis=0)
            cursor = stop

        summaries = {
            method: _summarize_errors(errors[index], target_intensity)
            for index, method in enumerate(method_names)
        }
        equal_mse = summaries["equal_mean"]["mse"]
        estimated_mse = summaries["independent_calibration_weight"]["mse"]
        pairwise_empirical = np.corrcoef(target_references, rowvar=False)
        pairwise_theory = common_shape / np.sqrt(np.outer(looks, looks))
        np.fill_diagonal(pairwise_theory, 1.0)
        bias_checks = {name: bool(value["five_se_bias_check"]) for name, value in summaries.items()}
        all_bias_checks.extend(bias_checks.values())
        records.append(
            {
                "common_gamma_shape": common_shape,
                "theoretical_pairwise_reference_noise_correlation": pairwise_theory.tolist(),
                "empirical_pairwise_reference_noise_correlation": pairwise_empirical.tolist(),
                "methods": summaries,
                "estimated_weight_mse_ratio_vs_equal_mean": float(estimated_mse / equal_mse),
                "estimated_weight_mse_ratio_vs_known_looks_precision": float(
                    estimated_mse / summaries["known_looks_precision"]["mse"]
                ),
                "estimated_weight_mse_ratio_vs_known_covariance_gls": float(
                    estimated_mse / summaries["known_covariance_gls"]["mse"]
                ),
                "mean_normalized_estimated_weight_vector": (estimated_weights_sum / replicates).tolist(),
                "known_looks_weight_vector": known_looks.tolist(),
                "known_covariance_gls_weight_vector": gls_weights.tolist(),
                "bias_checks_by_method": bias_checks,
                "condition_useful_under_protocol_rule": bool(
                    all(bias_checks.values()) and estimated_mse < equal_mse
                ),
            }
        )

    return {
        "status": "complete",
        "protocol_id": protocol["protocol_id"],
        "seed": int(design["seed"]),
        "replicates_per_condition": replicates,
        "conditions_count": len(records),
        "bias_checks_passed": int(sum(all_bias_checks)),
        "bias_checks_total": len(all_bias_checks),
        "all_bias_checks_passed": bool(all(all_bias_checks)),
        "useful_condition_count": int(sum(row["condition_useful_under_protocol_rule"] for row in records)),
        "records": records,
        "interpretation_zh": "仅检验一类共享 Gamma 分量产生的正相关参考噪声；不外推至真实多时相 SAR 的协方差、场景变化或网络恢复。",
        "test_set_accessed": False,
        "test_set_used": False,
    }


def run_diagnostic(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_l_l3_reference_correlation_mc_v1":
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

    common_shapes = [float(value) for value in protocol["design"]["common_gamma_shapes"]]
    plot_methods = {
        "independent_calibration_weight": ("独立校准 looks", "#456B8A"),
        "known_looks_precision": ("已知 looks 权重", "#BD5A52"),
        "known_covariance_gls": ("已知协方差 GLS", "#4A8A68"),
    }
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
        figure, axis = plt.subplots(figsize=(7.2, 4.4))
        for method, (label, color) in plot_methods.items():
            axis.plot(
                common_shapes,
                [row["methods"][method]["mse"] / row["methods"]["equal_mean"]["mse"] for row in result["records"]],
                marker="o",
                linewidth=1.8,
                color=color,
                label=label,
            )
        axis.axhline(1.0, color="#777777", linewidth=0.9, linestyle="--", label="等权均值")
        axis.set_xlabel("共享 Gamma 分量 shape k（L=1 pair 的相关系数）")
        axis.set_ylabel("相对等权均值的 MSE")
        axis.set_title("参考噪声相关性与加权融合误差")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(output / "figures/l3_reference_correlation_mse.png", dpi=180)
        plt.close(figure)

    root = Path(__file__).resolve().parents[1]
    source = root / "scripts/phase_l_l3_reference_correlation_mc.py"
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
        "L3 参考相关噪声 CPU 机制筛查完成："
        f"有用条件 {result['useful_condition_count']}/{result['conditions_count']}；"
        f"偏差检查 {result['bias_checks_passed']}/{result['bias_checks_total']}。"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 参考相关 Gamma 噪声权重 CPU 机制 Monte Carlo")
    parser.add_argument("--protocol", default="protocols/phase_l/phase_l_l3_reference_correlation_mc_v1.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_diagnostic(args.protocol, args.output_dir)


if __name__ == "__main__":
    main()
