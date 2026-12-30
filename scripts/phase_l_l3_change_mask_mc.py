"""评估 Phase L L3 局部变化掩码在受控 Gamma 参考上的误报/漏报。"""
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

from scripts.phase_l_supervision import estimate_reference_change_mask


LOOKS = 4
REFERENCE_COUNT = 8
REPLICATIONS = 256
HEIGHT = 64
WIDTH = 64
CHANGE_FRACTIONS = (0.0, 0.05, 0.1, 0.2)
SEED = 20261216
ROBUST_Z = 4.0
DILATION_SIZE = 3
EPSILON = 0.02
CHANGE_REGION = (HEIGHT // 2 - 8, HEIGHT // 2 + 8, WIDTH // 2 - 8, WIDTH // 2 + 8)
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


def _macro_summary(values: list[float]) -> dict[str, float]:
    tensor = torch.tensor(values, dtype=torch.float64)
    mean = float(tensor.mean().item())
    standard_deviation = float(tensor.std(unbiased=True).item())
    standard_error = standard_deviation / (len(values) ** 0.5)
    return {
        "mean": mean,
        "standard_deviation_across_replications": standard_deviation,
        "standard_error": standard_error,
        "ci95_normal_approx": [mean - 1.96 * standard_error, mean + 1.96 * standard_error],
    }


def _make_scene() -> torch.Tensor:
    scene = torch.full((1, 1, HEIGHT, WIDTH), 0.2, dtype=torch.float32)
    scene[:, :, 8:10, :] = 0.6
    scene[:, :, 12:16, 44:48] = 0.9
    return scene


def _build_noise_bank() -> torch.Tensor:
    torch.manual_seed(SEED)
    return Gamma(LOOKS, LOOKS).sample(
        (REPLICATIONS, REFERENCE_COUNT, 1, HEIGHT, WIDTH)
    ).float()


def _noise_empirics(noise_bank: torch.Tensor) -> dict[str, float]:
    noise = noise_bank[:, :, 0].permute(0, 2, 3, 1).reshape(-1, REFERENCE_COUNT).double()
    centered = noise - noise.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / (len(noise) - 1)
    standard_deviation = noise.std(dim=0, unbiased=True)
    correlation = covariance / torch.outer(standard_deviation, standard_deviation)
    upper = torch.triu_indices(REFERENCE_COUNT, REFERENCE_COUNT, offset=1)
    return {
        "mean_multiplier": float(noise.mean().item()),
        "variance_multiplier": float(noise.var(unbiased=True).item()),
        "mean_pairwise_reference_correlation": float(
            correlation[upper[0], upper[1]].mean().item()
        ),
    }


def _condition_result(
    *,
    fraction: float,
    noise_bank: torch.Tensor,
    scene: torch.Tensor,
) -> dict[str, Any]:
    reference_clean = scene.expand(REPLICATIONS, REFERENCE_COUNT, 1, HEIGHT, WIDTH).clone()
    truth = torch.zeros((REPLICATIONS, 1, HEIGHT, WIDTH), dtype=torch.bool)
    row_start, row_end, col_start, col_end = CHANGE_REGION
    if fraction > 0.0:
        truth[:, :, row_start:row_end, col_start:col_end] = True
        for group_index in range(REPLICATIONS):
            reference_index = group_index % REFERENCE_COUNT
            reference_clean[
                group_index,
                reference_index,
                :,
                row_start:row_end,
                col_start:col_end,
            ] *= 1.0 + fraction
    references = reference_clean * noise_bank
    predicted = estimate_reference_change_mask(
        references,
        robust_z=ROBUST_Z,
        dilation_size=DILATION_SIZE,
        epsilon=EPSILON,
    )

    per_group_fpr: list[float] = []
    per_group_tpr: list[float] = []
    per_group_fnr: list[float] = []
    total_true_positive = 0
    total_predicted_positive = 0
    for group_index in range(REPLICATIONS):
        pred = predicted[group_index]
        expected = truth[group_index]
        positive_count = int(expected.sum().item())
        true_positive = int((pred & expected).sum().item())
        false_positive = int((pred & ~expected).sum().item())
        if positive_count > 0:
            per_group_tpr.append(true_positive / positive_count)
            per_group_fnr.append(1.0 - true_positive / positive_count)
        per_group_fpr.append(false_positive / int((~expected).sum().item()))
        total_true_positive += true_positive
        total_predicted_positive += int(pred.sum().item())
    return {
        "change_fraction": fraction,
        "changed_reference_per_group": "group_index % 8" if fraction > 0.0 else None,
        "truth_region_pixels_per_group": (row_end - row_start) * (col_end - col_start)
        if fraction > 0.0
        else 0,
        "predicted_positive_fraction": float(predicted.float().mean().item()),
        "false_positive_rate": _macro_summary(per_group_fpr),
        "true_positive_rate": _macro_summary(per_group_tpr) if per_group_tpr else None,
        "false_negative_rate": _macro_summary(per_group_fnr) if per_group_fnr else None,
        "pooled_precision": (
            total_true_positive / total_predicted_positive
            if total_predicted_positive
            else None
        ),
    }


def run_change_mask_mc(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    if not PROTOCOL_PATH.is_file() or not SUPERVISION_SOURCE.is_file():
        raise FileNotFoundError("L3 协议或权威变化掩码实现缺失")
    root.mkdir(parents=True, exist_ok=False)
    figure_dir = root / "figures"
    figure_dir.mkdir()
    started = datetime.now(timezone.utc)
    noise_bank = _build_noise_bank()
    noise_summary = _noise_empirics(noise_bank)
    scene = _make_scene()
    results = [
        _condition_result(fraction=fraction, noise_bank=noise_bank, scene=scene)
        for fraction in CHANGE_FRACTIONS
    ]

    figure_path = figure_dir / "l3_change_mask_detection.png"
    x_values = [100.0 * value for value in CHANGE_FRACTIONS]
    fpr_means = [float(row["false_positive_rate"]["mean"]) for row in results]
    fpr_errors = [float(row["false_positive_rate"]["standard_error"]) * 1.96 for row in results]
    tpr_means = [
        float(row["true_positive_rate"]["mean"]) if row["true_positive_rate"] else float("nan")
        for row in results
    ]
    tpr_errors = [
        float(row["true_positive_rate"]["standard_error"]) * 1.96
        if row["true_positive_rate"]
        else 0.0
        for row in results
    ]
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
        figure, axis = plt.subplots(figsize=(7.6, 4.8), constrained_layout=True)
        axis.errorbar(
            x_values,
            fpr_means,
            yerr=fpr_errors,
            color="#D55E00",
            marker="s",
            linewidth=1.8,
            capsize=3,
            label="False positive rate",
        )
        axis.errorbar(
            x_values,
            tpr_means,
            yerr=tpr_errors,
            color="#0072B2",
            marker="o",
            linewidth=1.8,
            capsize=3,
            label="True positive rate",
        )
        axis.set_xticks(x_values)
        axis.set_xlabel("Local change in one of eight references (%)")
        axis.set_ylabel("Detection rate")
        axis.set_ylim(-0.03, 1.03)
        axis.set_title("Fixed change-mask rule under Gamma noise (L=4)")
        axis.grid(True, color="#D9DEE5", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
        figure.savefig(figure_path, dpi=240)
        plt.close(figure)

    ended = datetime.now(timezone.utc)
    command = (
        f"{sys.executable} -m scripts.phase_l_l3_change_mask_mc "
        f"--output-dir {root.as_posix()}"
    )
    payload = {
        "run_id": "phase_l_l3_change_mask_mc_20261216_v1",
        "status": "complete",
        "scope_zh": "固定归一化合成场景上的变化掩码机制筛查；像元级 Monte Carlo 复制不是独立地理场景，也不代表真实 SAR 校准或网络性能。",
        "protocol": {
            "looks": LOOKS,
            "reference_count": REFERENCE_COUNT,
            "replications": REPLICATIONS,
            "scene_shape": [HEIGHT, WIDTH],
            "scene_structure": "background=0.2; horizontal line=0.6; separated bright block=0.9",
            "change_region": list(CHANGE_REGION),
            "change_fractions": list(CHANGE_FRACTIONS),
            "one_changed_reference": "group_index % reference_count",
            "noise": "independent per-reference/per-pixel Gamma(shape=L, rate=L), same seeded noise bank reused across paired change conditions",
            "seed": SEED,
            "mask_parameters": {
                "robust_z": ROBUST_Z,
                "dilation_size": DILATION_SIZE,
                "epsilon": EPSILON,
            },
            "no_threshold_tuning": True,
        },
        "noise_empirical_summary": noise_summary,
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
    _write_json(root / "change_mask_results.json", payload)
    (root / "command.txt").write_text(command + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase L L3 变化掩码误报/漏报 Monte Carlo")
    parser.add_argument("--output-dir", required=True, help="必须使用不存在的新输出目录")
    arguments = parser.parse_args()
    result = run_change_mask_mc(arguments.output_dir)
    print(
        json.dumps(
            {
                "status": result["status"],
                "conditions": result["condition_count"],
                "noise_summary": result["noise_empirical_summary"],
                "output_dir": arguments.output_dir,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
