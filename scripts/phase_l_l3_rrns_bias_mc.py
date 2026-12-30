"""量化 L3 可靠性权重在 Gamma 乘性参考噪声下的目标偏差。"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.distributions import Gamma

from scripts.phase_l_supervision import reliability_reference_weights


LOOKS = 4
REFERENCE_COUNT = 8
CLEAN_LEVELS = (0.05, 0.5, 0.9)
CORRELATIONS = (0.0, 0.3, 0.8)
TRIALS = 100_000
SEED = 20261216
TEMPERATURE = 1.0
EPSILON = 1e-4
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


def _gamma_reference_bank(correlation: float, *, seed: int) -> torch.Tensor:
    """共同/独立 Gamma 分量构成精确边缘与 pairwise correlation。"""
    if not 0.0 <= correlation <= 1.0:
        raise ValueError("correlation 必须位于 [0,1]")
    torch.manual_seed(seed)
    rate = float(LOOKS)
    if correlation == 0.0:
        common = torch.zeros((TRIALS, 1), dtype=torch.float32)
        private = Gamma(LOOKS, rate).sample((TRIALS, REFERENCE_COUNT))
        return common + private
    if correlation == 1.0:
        common = Gamma(LOOKS, rate).sample((TRIALS, 1))
        return common.expand(TRIALS, REFERENCE_COUNT).clone()
    common = Gamma(LOOKS * correlation, rate).sample((TRIALS, 1))
    private = Gamma(LOOKS * (1.0 - correlation), rate).sample((TRIALS, REFERENCE_COUNT))
    return common + private


def _empirical_pairwise_correlation(references: torch.Tensor) -> float:
    centered = references.float() - references.float().mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (len(references) - 1)
    standard_deviation = references.float().std(dim=0, unbiased=True)
    correlation = covariance / torch.outer(standard_deviation, standard_deviation)
    upper = torch.triu_indices(REFERENCE_COUNT, REFERENCE_COUNT, offset=1)
    return float(correlation[upper[0], upper[1]].mean().item())


def _summarize_estimator(values: torch.Tensor, clean_level: float, method: str) -> dict[str, float | str]:
    values = values.float()
    error = values - float(clean_level)
    bias = float(error.mean().item())
    variance = float(values.var(unbiased=True).item())
    bias_standard_error = float(values.std(unbiased=True).item() / (len(values) ** 0.5))
    return {
        "method": method,
        "mean_target": float(values.mean().item()),
        "signed_bias": bias,
        "relative_signed_bias": bias / float(clean_level),
        "bias_monte_carlo_standard_error": bias_standard_error,
        "bias_ci95_normal_approx": [
            bias - 1.96 * bias_standard_error,
            bias + 1.96 * bias_standard_error,
        ],
        "target_variance": variance,
        "target_mse": float(error.square().mean().item()),
    }


def run_rrns_bias_mc(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    if not PROTOCOL_PATH.is_file() or not SUPERVISION_SOURCE.is_file():
        raise FileNotFoundError("L3 协议或权威可靠性权重实现缺失")
    root.mkdir(parents=True, exist_ok=False)
    figure_dir = root / "figures"
    figure_dir.mkdir()
    started = datetime.now(timezone.utc)
    results: list[dict[str, Any]] = []
    for correlation in CORRELATIONS:
        noise_bank = _gamma_reference_bank(
            correlation,
            seed=SEED + int(round(100 * correlation)),
        )
        empirical_correlation = _empirical_pairwise_correlation(noise_bank)
        noise_summary = {
            "mean_multiplier": float(noise_bank.mean().item()),
            "variance_multiplier": float(noise_bank.var(unbiased=True).item()),
            "theoretical_mean_multiplier": 1.0,
            "theoretical_variance_multiplier": 1.0 / LOOKS,
            "requested_pairwise_correlation": correlation,
            "empirical_pairwise_correlation": empirical_correlation,
        }
        for clean_level in CLEAN_LEVELS:
            references = noise_bank * float(clean_level)
            reference_tensor = references.reshape(TRIALS, REFERENCE_COUNT, 1, 1, 1)
            equal_mean = references.mean(dim=1)
            median = references.median(dim=1).values
            weights = reliability_reference_weights(
                reference_tensor,
                temperature=TEMPERATURE,
                epsilon=EPSILON,
            )
            reliability = (reference_tensor * weights).sum(dim=1).reshape(TRIALS)
            results.append(
                {
                    "requested_pairwise_correlation": correlation,
                    "empirical_pairwise_correlation": empirical_correlation,
                    "clean_intensity": clean_level,
                    "looks": LOOKS,
                    "reference_count": REFERENCE_COUNT,
                    "trials": TRIALS,
                    "noise_summary": noise_summary,
                    "estimators": [
                        _summarize_estimator(equal_mean, clean_level, "equal_mean"),
                        _summarize_estimator(median, clean_level, "pixel_median"),
                        _summarize_estimator(reliability, clean_level, "reliability_weighted"),
                    ],
                }
            )

    figure_path = figure_dir / "l3_rrns_gamma_target_bias.png"
    method_specs = (
        ("equal_mean", "Equal mean", "#0072B2", "o"),
        ("pixel_median", "Pixel median", "#D55E00", "s"),
        ("reliability_weighted", "RRNS reliability", "#009E73", "^"),
    )
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "legend.fontsize": 9,
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(1, len(CORRELATIONS), figsize=(12, 4.1), sharey=True)
        for axis, correlation in zip(axes, CORRELATIONS):
            condition_rows = [
                row for row in results if row["requested_pairwise_correlation"] == correlation
            ]
            for method, label, color, marker in method_specs:
                biases = []
                errors = []
                for condition in condition_rows:
                    estimator = next(item for item in condition["estimators"] if item["method"] == method)
                    biases.append(float(estimator["signed_bias"]))
                    errors.append(1.96 * float(estimator["bias_monte_carlo_standard_error"]))
                axis.errorbar(
                    CLEAN_LEVELS,
                    biases,
                    yerr=errors,
                    color=color,
                    marker=marker,
                    linewidth=1.7,
                    markersize=4.5,
                    capsize=2,
                    label=label,
                )
            axis.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--")
            axis.set_title(fr"Reference correlation $\rho={correlation:.1f}$")
            axis.set_xlabel("Clean intensity")
            axis.set_xticks(CLEAN_LEVELS)
            axis.grid(True, color="#D9DEE5", linewidth=0.65)
            axis.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Signed target bias")
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.035),
            ncols=3,
            frameon=False,
        )
        figure.suptitle("Target fusion bias under Gamma multiplicative noise", y=0.98)
        figure.subplots_adjust(top=0.84, bottom=0.24, wspace=0.12)
        figure.savefig(figure_path, dpi=240, bbox_inches="tight")
        plt.close(figure)

    ended = datetime.now(timezone.utc)
    command = (
        f"{sys.executable} -m scripts.phase_l_l3_rrns_bias_mc "
        f"--output-dir {root.as_posix()}"
    )
    payload = {
        "run_id": "phase_l_l3_rrns_gamma_target_bias_mc_20261216_v2",
        "status": "complete",
        "scope_zh": "单像素、固定强度、Gamma 乘性强度噪声的目标融合机制诊断；不包含场景变化、空间结构、配准误差、模型训练或真实 SAR 数据。",
        "protocol": {
            "noise_model": "G_common ~ Gamma(L*rho, rate=L), G_i_private ~ Gamma(L*(1-rho), rate=L), R_i=x*(G_common+G_i_private); rho=0/1 使用对应独立/完全相关极限。每个边缘 Gamma(L, rate=L)，均值 1、方差 1/L、参考间相关 rho。",
            "looks": LOOKS,
            "reference_count": REFERENCE_COUNT,
            "clean_intensity_levels": list(CLEAN_LEVELS),
            "reference_correlations": list(CORRELATIONS),
            "trials_per_condition": TRIALS,
            "seed_base": SEED,
            "estimators": [
                "equal reference mean",
                "lower sample median for even M, matching torch.Tensor.median",
                f"reliability_reference_weights(temperature={TEMPERATURE}, epsilon={EPSILON})",
            ],
            "no_promotion_gate": True,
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
        "results": results,
        "figure": figure_path.relative_to(root).as_posix(),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(root / "monte_carlo_results.json", payload)
    (root / "command.txt").write_text(command + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase L L3 RRNS Gamma 乘性噪声目标偏差诊断")
    parser.add_argument("--output-dir", required=True, help="必须使用不存在的新输出目录")
    arguments = parser.parse_args()
    result = run_rrns_bias_mc(arguments.output_dir)
    summary = {
        "status": result["status"],
        "conditions": result["condition_count"],
        "output_dir": arguments.output_dir,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
