"""运行 Phase L L2 等相关参考均值方差的 CPU Monte Carlo 代码核验。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from scripts.phase_l_supervision import reference_mean_variance, simulate_reference_mean_variance


VARIANCE = 0.25
REFERENCE_COUNTS = (1, 2, 4, 8)
CORRELATIONS = (0.0, 0.3, 0.8)
TRIALS = 100_000
SEED = 81
PROTOCOL_PATH = Path("protocols/phase_l/phase_l_protocol_v1_draft.json")
SUPERVISION_SOURCE = Path("scripts/phase_l_supervision.py")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False, timeout=10
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run_variance_mc(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    if not PROTOCOL_PATH.is_file() or not SUPERVISION_SOURCE.is_file():
        raise FileNotFoundError("L2 协议或权威方差实现缺失")
    root.mkdir(parents=True, exist_ok=False)
    figure_dir = root / "figures"
    figure_dir.mkdir()
    started = datetime.now(timezone.utc)
    results: list[dict[str, float | int]] = []
    for correlation in CORRELATIONS:
        for reference_count in REFERENCE_COUNTS:
            theoretical = reference_mean_variance(
                variance=VARIANCE,
                reference_count=reference_count,
                pairwise_correlation=correlation,
            )
            empirical = simulate_reference_mean_variance(
                variance=VARIANCE,
                reference_count=reference_count,
                pairwise_correlation=correlation,
                trials=TRIALS,
                seed=SEED,
            )
            standard_error = theoretical * math.sqrt(2.0 / (TRIALS - 1))
            absolute_error = abs(empirical - theoretical)
            results.append(
                {
                    "pairwise_correlation": correlation,
                    "reference_count": reference_count,
                    "theoretical_variance": theoretical,
                    "monte_carlo_variance": empirical,
                    "absolute_error": absolute_error,
                    "relative_error": absolute_error / theoretical if theoretical else 0.0,
                    "monte_carlo_standard_error_approx": standard_error,
                    "within_five_standard_errors": bool(absolute_error <= 5.0 * standard_error),
                }
            )

    figure_path = figure_dir / "l2_reference_mean_variance.png"
    colors = ("#0072B2", "#D55E00", "#009E73")
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
        }
    ):
        figure, axis = plt.subplots(figsize=(7.4, 4.6), constrained_layout=True)
        for color, correlation in zip(colors, CORRELATIONS):
            subset = [row for row in results if row["pairwise_correlation"] == correlation]
            theoretical_values = [float(row["theoretical_variance"]) for row in subset]
            empirical_values = [float(row["monte_carlo_variance"]) for row in subset]
            errors = [float(row["monte_carlo_standard_error_approx"]) for row in subset]
            axis.plot(
                REFERENCE_COUNTS,
                theoretical_values,
                color=color,
                linewidth=2,
                label=fr"Theory $\rho={correlation:.1f}$",
            )
            axis.errorbar(
                REFERENCE_COUNTS,
                empirical_values,
                yerr=errors,
                color=color,
                marker="o",
                linestyle="none",
                markersize=5,
                capsize=2,
                label="Monte Carlo estimate" if correlation == CORRELATIONS[0] else None,
            )
        axis.set_xticks(REFERENCE_COUNTS)
        axis.set_xlabel("Number of references (M)")
        axis.set_ylabel("Variance of the reference mean")
        axis.set_title("Equal-variance, equicorrelated additive noise")
        axis.grid(True, color="#D9DEE5", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, ncols=2)
        figure.savefig(figure_path, dpi=240)
        plt.close(figure)

    ended = datetime.now(timezone.utc)
    checks_passed = all(bool(row["within_five_standard_errors"]) for row in results)
    command = (
        f"{sys.executable} -m scripts.phase_l_l2_variance_mc "
        f"--output-dir {root.as_posix()}"
    )
    payload = {
        "run_id": "phase_l_l2_reference_variance_mc_20261216_v1",
        "status": "complete" if checks_passed else "check_failed",
        "scope_zh": "仅核验等方差、等相关加性高斯噪声的参考均值方差公式与 Monte Carlo 实现；不是 Gamma 表示域退化、模型训练或 SAR 性能实验。",
        "protocol": {
            "distribution": "shared Gaussian common factor plus independent Gaussian private factors",
            "single_reference_noise_variance": VARIANCE,
            "reference_counts": list(REFERENCE_COUNTS),
            "pairwise_correlations": list(CORRELATIONS),
            "trials_per_condition": TRIALS,
            "seed": SEED,
            "theory": "Var(mean)=sigma^2*(1+(M-1)*rho)/M",
            "numerical_check": "absolute error <= 5*theoretical variance*sqrt(2/(trials-1))",
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": "CPU",
        },
        "code_state": {
            "commit": _git_value("rev-parse", "HEAD"),
            "dirty": bool(_git_value("status", "--porcelain")),
            "protocol_sha256": _sha256(PROTOCOL_PATH),
            "supervision_source_sha256": _sha256(SUPERVISION_SOURCE),
            "runner_source_sha256": _sha256(Path(__file__)),
        },
        "command": command,
        "started_utc": started.isoformat(timespec="seconds"),
        "ended_utc": ended.isoformat(timespec="seconds"),
        "condition_count": len(results),
        "all_conditions_within_five_standard_errors": checks_passed,
        "results": results,
        "figure": figure_path.relative_to(root).as_posix(),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(root / "monte_carlo_results.json", payload)
    (root / "command.txt").write_text(command + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase L L2 等相关参考均值方差 Monte Carlo 核验")
    parser.add_argument("--output-dir", required=True, help="必须使用不存在的新输出目录")
    arguments = parser.parse_args()
    result = run_variance_mc(arguments.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "conditions": result["condition_count"],
                "all_within_five_standard_errors": result[
                    "all_conditions_within_five_standard_errors"
                ],
                "output_dir": arguments.output_dir,
            },
            ensure_ascii=False,
        )
    )
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
