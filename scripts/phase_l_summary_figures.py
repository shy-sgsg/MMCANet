"""为 Phase L 报告生成 L2/L3 development 汇总图。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments/phase_l_robust_noisy_supervision_20261216"
L2_ROOT = EXPERIMENT_ROOT / "l2_multireference_seed20261219_u20000_b64_v1"
L3_ROOT = EXPERIMENT_ROOT / "l3_rrns_model_screen_analysis_seed20261220_v1a"

L2_LABELS = {
    "clean_m1_s20261219": "M1 clean",
    "m1_single_s20261219": "M1 noisy",
    "m2_fixed_s20261219": "M2 fixed",
    "m2_dynamic_s20261219": "M2 dynamic",
    "m4_fixed_s20261219": "M4 fixed",
    "m4_dynamic_s20261219": "M4 dynamic",
    "m8_fixed_s20261219": "M8 fixed",
    "m8_dynamic_s20261219": "M8 dynamic",
}

L3_LABELS = {
    "L3-A-single": "A 单参考",
    "L3-B-equal": "B 等权均值",
    "L3-C-median": "C 中位数",
    "L3-D-rrns": "D RRNS",
    "L3-E-rrns-mask": "E RRNS+mask",
    "L3-F-oracle": "F Oracle",
}

FONT_FAMILY = "WenQuanYi Zen Hei"
FONT_PATH = Path(font_manager.findfont(FONT_FAMILY, fallback_to_default=False))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_l2() -> tuple[list[dict[str, Any]], list[Path]]:
    matrix_path = L2_ROOT / "matrix_results.json"
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    sources = [matrix_path]
    for record in matrix:
        run_id = str(record["run_id"])
        if run_id not in L2_LABELS:
            raise ValueError(f"L2出现未登记run_id：{run_id}")
        selection_path = L2_ROOT / "runs" / run_id / "selection_log.csv"
        selection = _read_csv(selection_path)
        if not selection:
            raise ValueError(f"L2 selection log为空：{selection_path}")
        last = selection[-1]
        result = record["result"]
        if result.get("status") != "complete" or int(result.get("completed_updates", -1)) != 20_000:
            raise ValueError(f"L2 run未完成共同预算：{run_id}")
        if last.get("selection_target_role") != "clean_development_l2_hr":
            raise ValueError(f"L2最终Selection角色不匹配：{run_id}")
        best = float(result["best_selection_psnr_db"])
        final = float(last["selection_psnr_db"])
        if not np.isfinite(best) or not np.isfinite(final):
            raise ValueError(f"L2 Selection含非有限值：{run_id}")
        rows.append({
            "run_id": run_id,
            "label": L2_LABELS[run_id],
            "best_psnr_db": best,
            "final_psnr_db": final,
            "elapsed_s": float(result["elapsed_s"]),
            "peak_reserved_gib": float(result["peak_reserved_bytes"]) / (1024 ** 3),
        })
        sources.append(selection_path)
    if set(row["run_id"] for row in rows) != set(L2_LABELS):
        raise ValueError("L2矩阵run集合与登记映射不一致")
    return rows, sources


def _read_l3() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[Path]]:
    metric_path = L3_ROOT / "metric_summary.csv"
    pair_path = L3_ROOT / "paired_bootstrap.csv"
    metrics = _read_csv(metric_path)
    pairs = _read_csv(pair_path)
    rows: list[dict[str, Any]] = []
    for method in L3_LABELS:
        entry: dict[str, Any] = {"method_id": method, "label": L3_LABELS[method]}
        for variant in ("best", "final"):
            selection_id = f"{method}:{variant}"
            matches = [
                row for row in metrics
                if row["evaluation_id"] == selection_id and row["metric"] == "model_psnr_db"
            ]
            if len(matches) != 1:
                raise ValueError(f"L3逐组汇总缺少唯一PSNR记录：{selection_id}")
            metric = matches[0]
            if int(metric["group_count"]) != 256 or int(metric["finite_count"]) != 256:
                raise ValueError(f"L3组覆盖或有限值数量错误：{selection_id}")
            entry[f"{variant}_psnr_db"] = float(metric["mean"])
        rows.append(entry)
    final_pairs = [
        row for row in pairs
        if row["checkpoint_variant"] == "final"
        and row["comparator"] == "L3-A-single"
        and row["method_id"] != "L3-A-single"
        and row["direction"] == "candidate_minus_comparator"
    ]
    if len(final_pairs) != 5 or any(int(row["group_count"]) != 256 for row in final_pairs):
        raise ValueError("L3 final paired bootstrap相对A的覆盖不完整")
    return rows, final_pairs, [metric_path, pair_path]


def _style() -> None:
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
    })


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    outputs = [output_dir / f"{stem}.png", output_dir / f"{stem}.pdf"]
    fig.savefig(outputs[0], dpi=220, bbox_inches="tight")
    fig.savefig(outputs[1], bbox_inches="tight")
    plt.close(fig)
    return outputs


def generate(output_dir: Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    l2_rows, l2_sources = _read_l2()
    l3_rows, l3_pairs, l3_sources = _read_l3()
    output_dir.mkdir(parents=True)
    _style()

    positions = np.arange(len(l2_rows), dtype=float)
    fig, ax = plt.subplots(figsize=(11.2, 5.1), constrained_layout=True)
    l2_best = [row["best_psnr_db"] for row in l2_rows]
    l2_final = [row["final_psnr_db"] for row in l2_rows]
    ax.vlines(positions, l2_best, l2_final, color="#8a8a8a", alpha=0.55, linewidth=1.0)
    ax.scatter(positions - 0.07, l2_best, marker="o", s=48,
               label="best development Selection", color="#3568a8")
    ax.scatter(positions + 0.07, l2_final, marker="s", s=48,
               label="step 20,000 Selection", color="#e58a2b")
    ax.set_xticks(positions, [row["label"] for row in l2_rows], rotation=22, ha="right")
    ax.set_ylim(28.5, 31.0)
    ax.set_ylabel("clean-development L2 PSNR (dB)")
    ax.set_title("L2 多参考监督：best 与最终开发集 Selection")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=2, loc="upper left")
    ax.text(0.01, -0.29,
            "单 seed、已用于checkpoint选择的development结果；不代表独立泛化或正式门槛。",
            transform=ax.transAxes, fontsize=9)
    l2_plot = _save(fig, output_dir, "l2_reference_count_development_psnr")

    fig, ax1 = plt.subplots(figsize=(10.8, 4.8), constrained_layout=True)
    x = np.arange(len(l2_rows), dtype=float)
    ax1.bar(x, [row["elapsed_s"] / 3600 for row in l2_rows], color="#4c956c", alpha=0.9,
            label="训练耗时")
    ax1.set_xticks(x, [row["label"] for row in l2_rows], rotation=22, ha="right")
    ax1.set_ylabel("训练耗时（小时）")
    ax1.set_title("L2 单 seed 训练成本记录")
    ax1.grid(axis="y", alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(x, [row["peak_reserved_gib"] for row in l2_rows], color="#8c3b4a", marker="o",
             label="峰值保留显存")
    ax2.set_ylabel("峰值保留显存（GiB）")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, frameon=True,
               facecolor="white", framealpha=0.9, loc="lower right")
    ax1.text(0.01, -0.29,
             "记录值来自各run runtime；GPU共享状态与环境见对应manifest。",
             transform=ax1.transAxes, fontsize=9)
    l2_cost_plot = _save(fig, output_dir, "l2_training_cost")

    x = np.arange(len(l3_rows), dtype=float)
    fig, ax = plt.subplots(figsize=(10.4, 5.0), constrained_layout=True)
    l3_best = [row["best_psnr_db"] for row in l3_rows]
    l3_final = [row["final_psnr_db"] for row in l3_rows]
    ax.vlines(x, l3_best, l3_final, color="#8a8a8a", alpha=0.55, linewidth=1.0)
    ax.scatter(x - 0.07, l3_best, marker="o", s=48,
               label="best development checkpoint", color="#3568a8")
    ax.scatter(x + 0.07, l3_final, marker="s", s=48,
               label="final checkpoint", color="#e58a2b")
    ax.set_xticks(x, [row["label"] for row in l3_rows], rotation=15, ha="right")
    ax.set_ylim(25.0, 31.2)
    ax.set_ylabel("clean-development L3 mean PSNR (dB)")
    ax.set_title("L3 六种参考目标：开发集恢复表现")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncols=2, loc="upper right")
    ax.text(0.01, -0.25,
            "每种方法均覆盖256个development组；单 seed，结果用于探索而非晋级。",
            transform=ax.transAxes, fontsize=9)
    l3_plot = _save(fig, output_dir, "l3_reference_strategy_development_psnr")

    pair_by_method = {row["method_id"]: row for row in l3_pairs}
    methods = [row["method_id"] for row in l3_rows if row["method_id"] != "L3-A-single"]
    means = [float(pair_by_method[method]["mean_delta_psnr_db"]) for method in methods]
    low = [float(pair_by_method[method]["mean_ci95_low"]) for method in methods]
    high = [float(pair_by_method[method]["mean_ci95_high"]) for method in methods]
    fig, ax = plt.subplots(figsize=(9.2, 4.8), constrained_layout=True)
    y = np.arange(len(methods), dtype=float)
    ax.errorbar(means, y,
                xerr=[np.asarray(means) - np.asarray(low), np.asarray(high) - np.asarray(means)],
                fmt="o", color="#3568a8", ecolor="#3568a8", capsize=3)
    ax.axvline(0, color="#333333", linewidth=1, linestyle="--")
    ax.set_yticks(y, [L3_LABELS[method] for method in methods])
    ax.set_xlabel("相对单参考A的逐组配对 mean PSNR 差（dB）")
    ax.set_title("L3 final checkpoint：配对组 bootstrap 95% percentile CI")
    ax.grid(axis="x", alpha=0.25)
    ax.text(0.01, -0.22,
            "256个已用于development选择的组，2,000次bootstrap；区间不作独立泛化解释。",
            transform=ax.transAxes, fontsize=9)
    l3_pair_plot = _save(fig, output_dir, "l3_final_paired_psnr_vs_single")

    outputs = l2_plot + l2_cost_plot + l3_plot + l3_pair_plot
    source_paths = l2_sources + l3_sources + [Path(__file__).resolve()]
    manifest = {
        "status": "complete",
        "figure_scope": "L2/L3 development-only descriptive summaries",
        "l2_run_count": len(l2_rows),
        "l3_method_count": len(l3_rows),
        "l3_group_count_per_checkpoint": 256,
        "bootstrap_replicates": 2000,
        "sources": {str(path.relative_to(PROJECT_ROOT)): _sha256(path) for path in source_paths},
        "font": {"family": FONT_FAMILY, "path": str(FONT_PATH), "sha256": _sha256(FONT_PATH)},
        "outputs": {path.name: _sha256(path) for path in outputs},
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    manifest_path = output_dir / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="生成L2/L3开发性结果与成本图")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
