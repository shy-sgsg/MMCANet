"""L3 独立 looks 噪声权重的 CPU 机制 Monte Carlo。"""
from __future__ import annotations

import argparse
import hashlib
import json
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
import torch

from scripts.phase_l_supervision import reliability_reference_weights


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


def _git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False, timeout=10
    )
    return result.stdout.strip() if result.returncode == 0 else None


def run_diagnostic(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_l_l3_heteroskedastic_look_weights_mc_v1":
        raise ValueError("协议 ID 不匹配")
    if protocol.get("status") != "FROZEN_FOR_CPU_MECHANISM_DIAGNOSTIC":
        raise ValueError("协议未冻结")
    if protocol.get("test_set_accessed") is not False or protocol.get("test_set_used") is not False:
        raise ValueError("协议 test flags 必须为 false")

    model = protocol["model"]
    looks = np.asarray(model["looks_vector"], dtype=np.float64)
    intensities = np.asarray(model["clean_intensities"], dtype=np.float64)
    trials = int(model["trials_per_intensity"])
    seed = int(model["seed"])
    count = int(model["M"])
    if len(looks) != count or count != 8 or trials < 1000:
        raise ValueError("looks/M/trial 设定不符合本协议")
    if np.any(looks <= 0) or np.any(intensities <= 0):
        raise ValueError("looks 和 clean intensities 必须为正")
    if not model["common_random_numbers_across_intensities"]:
        raise ValueError("本协议要求不同 intensity 共用同一噪声乘数样本")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    command = [
        sys.executable,
        "-m",
        "scripts.phase_l_l3_look_weight_mc",
        "--protocol",
        str(protocol_file),
        "--output-dir",
        str(output),
    ]
    (output / "command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")

    rng = np.random.default_rng(seed)
    multipliers = np.column_stack(
        [rng.gamma(shape=look, scale=1.0 / look, size=trials) for look in looks]
    )
    multiplier_records = []
    for index, look in enumerate(looks):
        values = multipliers[:, index]
        multiplier_records.append(
            {
                "look": int(look),
                "mean": float(values.mean()),
                "variance": float(values.var(ddof=1)),
                "theoretical_mean": 1.0,
                "theoretical_variance": float(1.0 / look),
            }
        )

    equal_weights = np.full(count, 1.0 / count)
    precision_weights = looks / looks.sum()
    method_names = ("equal_mean", "sample_median", "sample_mad_rrns", "known_looks_precision")
    method_records: dict[str, list[dict[str, float | bool]]] = {name: [] for name in method_names}
    all_bias_checks = []

    for intensity in intensities:
        references = intensity * multipliers
        reference_tensor = torch.from_numpy(references.astype(np.float32)).view(trials, count, 1, 1, 1)
        rrns_weights = reliability_reference_weights(
            reference_tensor, temperature=1.0, epsilon=1e-4
        ).cpu().numpy().reshape(trials, count)
        estimates = {
            "equal_mean": references @ equal_weights,
            "sample_median": np.median(references, axis=1),
            "sample_mad_rrns": np.sum(references * rrns_weights, axis=1),
            "known_looks_precision": references @ precision_weights,
        }
        empirical_variances = {
            name: float(np.var(values, ddof=1)) for name, values in estimates.items()
        }
        empirical_mses = {
            name: float(np.mean((values - intensity) ** 2)) for name, values in estimates.items()
        }
        equal_variance_theory = float(intensity**2 * np.sum(1.0 / looks) / count**2)
        precision_variance_theory = float(intensity**2 / np.sum(looks))
        mcse = {}
        for name, values in estimates.items():
            bias = float(values.mean() - intensity)
            standard_error = float(values.std(ddof=1) / np.sqrt(trials))
            check = abs(bias) <= 5.0 * standard_error if name in {"equal_mean", "known_looks_precision"} else False
            record = {
                "clean_intensity": float(intensity),
                "bias": bias,
                "bias_mc_standard_error": standard_error,
                "five_se_bias_check": bool(check),
                "variance": empirical_variances[name],
                "mse": empirical_mses[name],
                "relative_mse_vs_equal_mean": float(empirical_mses[name] / empirical_mses["equal_mean"]),
            }
            if name == "equal_mean":
                record["theoretical_variance"] = equal_variance_theory
            elif name == "known_looks_precision":
                record["theoretical_variance"] = precision_variance_theory
            method_records[name].append(record)
            if name in {"equal_mean", "known_looks_precision"}:
                all_bias_checks.append(check)

    bias_plot_methods = ("equal_mean", "sample_mad_rrns", "known_looks_precision")
    colors = {"equal_mean": "#456B8A", "sample_mad_rrns": "#BD5A52", "known_looks_precision": "#4A8A68"}
    labels = {"equal_mean": "等权均值", "sample_mad_rrns": "样本 MAD 权重", "known_looks_precision": "已知 looks 精度权重"}
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "WenQuanYi Zen Hei",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "font.size": 9,
        }
    ):
        figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
        for name in bias_plot_methods:
            rows = method_records[name]
            axes[0].plot(
                intensities,
                [100.0 * row["bias"] / row["clean_intensity"] for row in rows],
                marker="o",
                linewidth=1.8,
                color=colors[name],
                label=labels[name],
            )
            axes[1].plot(
                intensities,
                [row["relative_mse_vs_equal_mean"] for row in rows],
                marker="o",
                linewidth=1.8,
                color=colors[name],
                label=labels[name],
            )
        axes[0].axhline(0.0, color="#777777", linewidth=0.8)
        axes[0].set_xlabel("目标强度 x")
        axes[0].set_ylabel("相对目标偏差 (%)")
        axes[0].set_title("无偏性")
        axes[1].axhline(1.0, color="#777777", linewidth=0.8, linestyle="--")
        axes[1].set_xlabel("目标强度 x")
        axes[1].set_ylabel("相对等权均值的 MSE")
        axes[1].set_title("目标误差")
        for axis in axes:
            axis.grid(alpha=0.22)
            axis.legend(frameon=False, fontsize=8)
        figure.suptitle("异方差独立 Gamma 参考的噪声统计权重筛查", fontsize=12)
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        figure.savefig(output / "look_weight_bias_mse.png", dpi=180)
        plt.close(figure)

    results = {
        "run_id": "phase_l_l3_heteroskedastic_look_weights_mc_20261216_v3",
        "status": "complete" if all(all_bias_checks) else "check_failed",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_file),
        "seed": seed,
        "trials_per_intensity": trials,
        "looks_vector": [int(value) for value in looks],
        "gamma_multiplier_moments": multiplier_records,
        "estimators": method_records,
        "five_se_bias_checks_passed": int(sum(all_bias_checks)),
        "five_se_bias_checks_total": len(all_bias_checks),
        "interpretation_zh": "已知每参考 looks 的精度权重在该独立异方差 Gamma 标量模型中保持无偏并降低目标方差；这是以已知生成参数为前提的 oracle 机制诊断，不证明 looks 可由真实 SAR 元数据准确获知，也不代表网络恢复收益。",
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(output / "monte_carlo_results.json", results)
    source_paths = (Path("scripts/phase_l_l3_look_weight_mc.py"), Path("scripts/phase_l_supervision.py"), protocol_file)
    manifest = {
        "run_id": results["run_id"],
        "status": results["status"],
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(protocol_file),
        "source_files_sha256": {
            path.as_posix(): _sha256(path)
            for path in source_paths
            if path.is_file()
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "matplotlib": matplotlib.__version__,
            "device": "CPU",
        },
        "git": {"commit": _git_value("rev-parse", "HEAD"), "dirty": bool(_git_value("status", "--porcelain"))},
        "command": shlex.join(command),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results_file_sha256": _sha256(output / "monte_carlo_results.json"),
        "figure_file_sha256": _sha256(output / "look_weight_bias_mse.png"),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(output / "manifest.json", manifest)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 独立 looks 噪声统计权重机制诊断")
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = run_diagnostic(args.protocol, args.output_dir)
    print(
        f"L3 looks 权重机制诊断完成：{result['five_se_bias_checks_passed']}/"
        f"{result['five_se_bias_checks_total']} 个无偏性检查通过；未访问 evaluation/test。"
    )


if __name__ == "__main__":
    main()
