"""使用显式Noto字体重绘已完成的L5统计图，不重算指标。"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from scripts.phase_l_l5_temporal_stability_figures_v1v import _read_csv, _sha256, _write_json


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_temporal_stability_figure_rerender_v1w.json")
INPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_temporal_stability_exploratory_20261218_v1u"
)
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_temporal_stability_figure_rerender_20261218_v1w"
)
AUDIT_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t/sentinel1_independent_audit.json"
)
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def _check_sha(path: Path, expected: str) -> None:
    actual = _sha256(path)
    if actual != expected:
        raise ValueError(f"输入文件哈希不符：{path} ({actual})")


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    analysis_manifest_path = INPUT_DIR / "analysis_manifest.json"
    per_acq_path = INPUT_DIR / "per_acquisition_statistics.csv"
    pairs_path = INPUT_DIR / "pairwise_temporal_statistics.csv"
    stability_path = INPUT_DIR / "four_date_stability_statistics.csv"
    _check_sha(analysis_manifest_path, protocol["inputs"]["v1u_analysis_manifest_sha256"])
    _check_sha(per_acq_path, protocol["inputs"]["per_acquisition_statistics_sha256"])
    _check_sha(pairs_path, protocol["inputs"]["pairwise_temporal_statistics_sha256"])
    _check_sha(stability_path, protocol["inputs"]["four_date_stability_statistics_sha256"])
    _check_sha(FONT_PATH, protocol["inputs"]["font_sha256"])
    analysis_manifest = json.loads(analysis_manifest_path.read_text(encoding="utf-8"))
    if analysis_manifest.get("status") != "COMPLETE_EXPLORATORY_NOT_A_FORMAL_GATE":
        raise ValueError("v1u探索统计没有完成")
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY":
        raise ValueError("v1t独立审计未通过")

    font = FontProperties(fname=FONT_PATH.as_posix())
    pairs = _read_csv(pairs_path)
    acquisitions = _read_csv(per_acq_path)
    groups = audit["groups"]
    aligned_ids = [g["candidate_id"] for g in groups if g["pixel_grid_aligned_across_vv_vh_and_dates"]]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    positions = np.arange(len(aligned_ids), dtype=float)
    for offset, band, color, marker in [(-0.14, "vv", "#3569a8", "o"), (0.14, "vh", "#c36a29", "s")]:
        means: list[float] = []
        for candidate_id in aligned_ids:
            values = [
                float(row["pearson_r"])
                for row in pairs
                if row["candidate_id"] == candidate_id
                and row["band"] == band
                and row["pearson_r"] not in ("", "None")
            ]
            means.append(float(np.mean(values)) if values else float("nan"))
        ax.scatter(positions + offset, means, color=color, marker=marker, label=band.upper(), zorder=3)
        for x, y in zip(positions + offset, means, strict=True):
            if np.isfinite(y):
                ax.vlines(x, 0, y, color=color, alpha=0.16, linewidth=1)
    ax.set_xticks(positions, aligned_ids, rotation=45, ha="right")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("六个时相对的空间 Pearson r 均值", fontproperties=font)
    ax.set_title("按对齐地理组汇总的 RTC 时序相关（探索性）", fontproperties=font)
    ax.axhline(0, color="#777777", linewidth=0.7)
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "仅包含窗口网格对齐的组；相关性混合真实场景变化、残余配准误差和测量变化。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
        fontproperties=font,
    )
    correlation_path = OUTPUT_DIR / "temporal_correlation_by_group.png"
    fig.savefig(correlation_path, dpi=180, facecolor="white")
    plt.close(fig)

    all_ids = [group["candidate_id"] for group in groups]
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    for offset, band, color, marker in [(-0.14, "vv", "#3569a8", "o"), (0.14, "vh", "#c36a29", "s")]:
        values: list[float] = []
        for candidate_id in all_ids:
            local_values = [
                float(row["local_cv_median"])
                for row in acquisitions
                if row["candidate_id"] == candidate_id
                and row["band"] == band
                and row["local_cv_median"] not in ("", "None")
            ]
            values.append(float(np.median(local_values)) if local_values else float("nan"))
        ax.scatter(np.arange(len(all_ids), dtype=float) + offset, values, color=color, marker=marker, label=band.upper())
    ax.set_xticks(np.arange(len(all_ids)), all_ids, rotation=45, ha="right")
    ax.set_ylabel("9×9 邻域 CV 中位数", fontproperties=font)
    ax.set_title("单景窗口内局部异质性（仅描述性）", fontproperties=font)
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "90 米邻域；同时受斑点、边缘、纹理和地理异质性影响。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
        fontproperties=font,
    )
    heterogeneity_path = OUTPUT_DIR / "local_heterogeneity_by_group.png"
    fig.savefig(heterogeneity_path, dpi=180, facecolor="white")
    plt.close(fig)

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    output_manifest: dict[str, Any] = {
        "status": "COMPLETE_FORMAT_ONLY_FIGURE_RERENDER",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "v1u_analysis_manifest_sha256": _sha256(analysis_manifest_path),
        "per_acquisition_statistics_sha256": _sha256(per_acq_path),
        "pairwise_temporal_statistics_sha256": _sha256(pairs_path),
        "four_date_stability_statistics_sha256": _sha256(stability_path),
        "font_path": FONT_PATH.as_posix(),
        "font_sha256": _sha256(FONT_PATH),
        "git_head": git_head,
        "source_code_sha256": _sha256(Path(__file__)),
        "metric_values_recomputed_or_changed": False,
        "figures": {
            correlation_path.name: _sha256(correlation_path),
            heterogeneity_path.name: _sha256(heterogeneity_path),
        },
        "test_set_accessed": False,
        "training_started": False,
    }
    _write_json(OUTPUT_DIR / "figure_manifest.json", output_manifest)
    print(f"L5统计图已用指定Noto字体重绘2张；v1u统计CSV保持不变。结果位于{OUTPUT_DIR.as_posix()}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
