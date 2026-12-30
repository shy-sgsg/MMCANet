"""从冻结的L5逐组汇总绘制不含推断区间的真实RTC探索比较图。"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "experiments/phase_l_robust_noisy_supervision_20261216/l5_real_rtc_screen_20261218_v1z"
EVALUATION = RUN / "evaluation/attempt_01"
SOURCE = EVALUATION / "development_group_summary.csv"
OUTPUT = EVALUATION / "figures_performance_v1"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
METHODS = [
    ("bicubic", "双三次插值"),
    ("lee_bicubic", "Lee + 双三次"),
    ("edsr_m1", "EDSR 单参考 M1"),
    ("edsr_m3_equal", "EDSR 三参考均值 M3"),
    ("edsr_rrns", "EDSR-RRNS"),
    ("dn_sr_m1", "DN→SR M1"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"拒绝覆盖既有图件目录：{OUTPUT}")
    if not SOURCE.is_file() or not FONT.is_file():
        raise FileNotFoundError("L5汇总CSV或冻结的CJK字体不可用")
    with SOURCE.open("r", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expected_methods = {item[0] for item in METHODS}
    bands = ("vv", "vh")
    groups = sorted({row["candidate_id"] for row in rows})
    if len(rows) != 48 or len(groups) != 4 or {row["method_id"] for row in rows} != expected_methods:
        raise ValueError("冻结L5逐组汇总行数、地理组或方法集合与协议不符")
    if {row["band"] for row in rows} != set(bands):
        raise ValueError("L5逐组汇总极化集合与协议不符")

    font = FontProperties(fname=str(FONT))
    plt.rcParams.update({"font.family": font.get_name(), "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, facecolor="white")
    colors = dict(zip(groups, plt.get_cmap("tab10").colors[: len(groups)]))
    y_positions = list(range(len(METHODS)))
    offsets = dict(zip(groups, (-0.24, -0.08, 0.08, 0.24)))

    for ax, band in zip(axes, bands):
        band_rows = [row for row in rows if row["band"] == band]
        for y, (method_id, _) in enumerate(METHODS):
            method_rows = {row["candidate_id"]: float(row["rmse_scaled"])
                           for row in band_rows if row["method_id"] == method_id}
            if set(method_rows) != set(groups):
                raise ValueError(f"{band}/{method_id}地理组集合不完整")
            for group in groups:
                ax.scatter(method_rows[group], y + offsets[group], color=colors[group],
                           s=45, edgecolor="white", linewidth=0.5, zorder=3)
            mean = sum(method_rows.values()) / len(groups)
            ax.scatter(mean, y, marker="D", color="black", s=42, zorder=4)
        ax.set_title(band.upper(), fontproperties=font, fontsize=14, pad=10)
        ax.set_xlabel("与 M3 含噪伪目标的一致性 RMSE（归一化线性强度域）", fontproperties=font)
        ax.set_yticks(y_positions, [label for _, label in METHODS], fontproperties=font)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#d8d8d8", linewidth=0.7, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    group_handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=colors[g],
                            markeredgecolor="white", markersize=8, label=g) for g in groups]
    group_handles.append(Line2D([0], [0], marker="D", color="black", markersize=6,
                                linestyle="none", label="四组等权均值"))
    fig.legend(handles=group_handles, loc="lower center", ncol=5, frameon=False,
               prop=font, bbox_to_anchor=(0.5, 0.075))
    fig.suptitle("Phase L5 真实 RTC 探索 screen：与含噪 M3 伪目标的一致性",
                 fontproperties=font, fontsize=16, y=0.98)
    fig.text(0.5, 0.025,
             "每个彩色点代表一个已访问地理组；黑色菱形为四组等权均值。图中不绘制置信区间或显著性标记。",
             ha="center", fontproperties=font, fontsize=9)
    fig.tight_layout(rect=(0.02, 0.17, 0.98, 0.93))

    OUTPUT.mkdir(parents=True, exist_ok=False)
    png_path = OUTPUT / "l5_group_rmse_comparison.png"
    pdf_path = OUTPUT / "l5_group_rmse_comparison.pdf"
    fig.savefig(png_path, dpi=240, facecolor="white", bbox_inches="tight")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "title_zh": "Phase L5真实RTC探索组RMSE比较图",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_csv": SOURCE.relative_to(ROOT).as_posix(),
        "source_csv_sha256": sha256(SOURCE),
        "evaluation_manifest_sha256": sha256(EVALUATION / "evaluation_manifest.json"),
        "generator_sha256": sha256(Path(__file__).resolve()),
        "font_path": FONT.as_posix(),
        "font_sha256": sha256(FONT),
        "group_ids": groups,
        "method_ids": [method_id for method_id, _ in METHODS],
        "aggregation_zh": "每组RMSE作一个点；黑色菱形为四组等权均值。未计算或显示置信区间。",
        "claim_boundary_zh": "四个曾访问探索组与M3含噪伪目标的一致性描述，不代表clean SAR恢复或独立泛化。",
        "outputs": {path.name: sha256(path) for path in (png_path, pdf_path)},
    }
    manifest_path = OUTPUT / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已生成L5逐组RMSE图件：{OUTPUT}")


if __name__ == "__main__":
    main()
