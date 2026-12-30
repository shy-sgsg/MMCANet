"""仅修复已冻结 L5 探索统计图的中文字体，不重新分析像元。"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np


PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l5_temporal_stability_figure_rerender_v1v.json")
INPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_temporal_stability_exploratory_20261218_v1u"
)
OUTPUT_DIR = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_temporal_stability_figure_rerender_20261218_v1v"
)
AUDIT_PATH = Path(
    "experiments/phase_l_robust_noisy_supervision_20261216/"
    "l5_mpc_12group_four_time_window_20261218_v1t/sentinel1_independent_audit.json"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    analysis_manifest_path = INPUT_DIR / "analysis_manifest.json"
    per_acq_path = INPUT_DIR / "per_acquisition_statistics.csv"
    pairs_path = INPUT_DIR / "pairwise_temporal_statistics.csv"
    stability_path = INPUT_DIR / "four_date_stability_statistics.csv"
    for path, key in [
        (analysis_manifest_path, "v1u_analysis_manifest_sha256"),
        (per_acq_path, "per_acquisition_statistics_sha256"),
        (pairs_path, "pairwise_temporal_statistics_sha256"),
    ]:
        if _sha256(path) != protocol["inputs"][key]:
            raise ValueError(f"v1u输入文件哈希不符：{path}")
    analysis_manifest = json.loads(analysis_manifest_path.read_text(encoding="utf-8"))
    if analysis_manifest.get("status") != "COMPLETE_EXPLORATORY_NOT_A_FORMAL_GATE":
        raise ValueError("v1u统计未完成或状态超出范围")
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if audit.get("status") != "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY":
        raise ValueError("v1t独立审计未通过")

    font_path = findfont(FontProperties(family="Noto Sans CJK SC"), fallback_to_default=False)
    font_hash = _sha256(Path(font_path))
    plt.rcParams.update({
        "font.family": "Noto Sans CJK SC",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
    })

    pairs = _read_csv(pairs_path)
    acquisitions = _read_csv(per_acq_path)
    groups = audit["groups"]
    aligned_ids = [g["candidate_id"] for g in groups if g["pixel_grid_aligned_across_vv_vh_and_dates"]]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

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
    ax.set_ylabel("六个时相对的空间 Pearson r 均值")
    ax.set_title("按对齐地理组汇总的 RTC 时序相关（探索性）")
    ax.axhline(0, color="#777777", linewidth=0.7)
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "仅包含窗口网格对齐的组；相关性混合真实场景变化、残余配准误差和测量变化。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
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
    ax.set_ylabel("9×9 邻域 CV 中位数")
    ax.set_title("单景窗口内局部异质性（仅描述性）")
    ax.legend(frameon=False, ncols=2)
    ax.text(
        0.01,
        0.02,
        "90 米邻域；同时受斑点、边缘、纹理和地理异质性影响。",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )
    heterogeneity_path = OUTPUT_DIR / "local_heterogeneity_by_group.png"
    fig.savefig(heterogeneity_path, dpi=180, facecolor="white")
    plt.close(fig)

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    figure_manifest = {
        "status": "COMPLETE_FORMAT_ONLY_FIGURE_RERENDER",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "v1u_analysis_manifest_sha256": _sha256(analysis_manifest_path),
        "per_acquisition_statistics_sha256": _sha256(per_acq_path),
        "pairwise_temporal_statistics_sha256": _sha256(pairs_path),
        "four_date_stability_statistics_sha256": _sha256(stability_path),
        "font_family": "Noto Sans CJK SC",
        "font_path": font_path,
        "font_sha256": font_hash,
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
    _write_json(OUTPUT_DIR / "figure_manifest.json", figure_manifest)
    print(f"L5图件字体修复完成：已用Noto Sans CJK SC重绘2张统计图；未修改v1u统计CSV。结果位于{OUTPUT_DIR.as_posix()}。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
