"""从 Phase L 当前代码合同生成三张白底方法与流程示意图。"""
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
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


SOURCE_PATHS = (
    Path("scripts/phase_l_method_figures.py"),
    Path("scripts/phase_l_models.py"),
    Path("scripts/phase_k_models.py"),
    Path("scripts/phase_l_runner.py"),
    Path("scripts/phase_l_multireference_runner.py"),
    Path("scripts/phase_l_training.py"),
    Path("protocols/phase_l/phase_l_protocol_v1_draft.json"),
)

FONT_FAMILY = "WenQuanYi Zen Hei"
FONT_PATH = Path(font_manager.findfont(FONT_FAMILY, fallback_to_default=False))


COLORS = {
    "input": "#EAF2F8",
    "model": "#E7F3EC",
    "target": "#FFF3D6",
    "selection": "#F1ECF8",
    "evaluation": "#FCE8E6",
    "edge": "#435466",
    "text": "#17212B",
}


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


def _box(axis, xy, width, height, text, *, facecolor, fontsize=9, linewidth=1.2):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=linewidth,
        edgecolor=COLORS["edge"],
        facecolor=facecolor,
    )
    axis.add_patch(patch)
    axis.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["text"],
        linespacing=1.25,
    )
    return patch


def _arrow(axis, start, end, *, color=None, style="-|>", linewidth=1.25, connection="arc3"):
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=11,
            color=color or COLORS["edge"],
            linewidth=linewidth,
            connectionstyle=connection,
            shrinkA=2,
            shrinkB=2,
        )
    )


def _setup_axis(axis, title: str, *, ylim=(0, 1), fontsize=10):
    axis.set_xlim(0, 1)
    axis.set_ylim(*ylim)
    axis.set_title(title, fontsize=fontsize, fontweight="semibold", pad=12)
    axis.set_axis_off()


def _figure_architectures(path: Path) -> None:
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.facecolor": "white",
            "font.family": FONT_FAMILY,
            "font.size": 9,
            "savefig.facecolor": "white",
        }
    ):
        figure, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))
        for axis in axes:
            _setup_axis(axis, "")

        axis = axes[0]
        axis.set_title("Direct-HR", fontsize=12, fontweight="semibold", pad=12)
        _box(axis, (0.015, 0.39), 0.15, 0.22, "含噪 SAR LR\n1 × 64 × 64", facecolor=COLORS["input"])
        _box(
            axis,
            (0.22, 0.30),
            0.36,
            0.40,
            "共享 EDSR 主干\n3×3 头部卷积\n8 个残差块\n主干至尾部残差连接",
            facecolor=COLORS["model"],
            fontsize=8.5,
        )
        _box(
            axis,
            (0.65, 0.32),
            0.18,
            0.36,
            "4 通道\n3×3 输出\n+ Softplus",
            facecolor=COLORS["model"],
            fontsize=8.5,
        )
        _box(axis, (0.88, 0.39), 0.115, 0.22, "PixelShuffle\n×2 输出 HR", facecolor=COLORS["target"], fontsize=8)
        _arrow(axis, (0.165, 0.50), (0.22, 0.50))
        _arrow(axis, (0.58, 0.50), (0.65, 0.50))
        _arrow(axis, (0.83, 0.50), (0.88, 0.50))
        axis.text(0.50, 0.15, "直接回归子像素强度", ha="center", fontsize=8, color="#526273")

        axis = axes[1]
        axis.set_title("EDSR-Joint", fontsize=12, fontweight="semibold", pad=12)
        _box(axis, (0.04, 0.39), 0.19, 0.22, "含噪 SAR LR\n1 × 64 × 64", facecolor=COLORS["input"])
        _box(
            axis,
            (0.32, 0.30),
            0.40,
            0.40,
            "单通道 EDSR\n1 个输入 / 输出通道\n32 个特征 · 8 个残差块\nscale factor = 2",
            facecolor=COLORS["model"],
            fontsize=8.5,
        )
        _box(axis, (0.81, 0.39), 0.16, 0.22, "预测 HR\n1 × 128 × 128", facecolor=COLORS["target"], fontsize=8)
        _arrow(axis, (0.23, 0.50), (0.32, 0.50))
        _arrow(axis, (0.72, 0.50), (0.81, 0.50))
        axis.text(0.52, 0.15, "联合去斑与 ×2 超分辨率", ha="center", fontsize=8, color="#526273")

        axis = axes[2]
        axis.set_title("DN→SR", fontsize=12, fontweight="semibold", pad=12)
        _box(axis, (0.01, 0.41), 0.14, 0.20, "SAR LR\n1 × 64 × 64", facecolor=COLORS["input"], fontsize=8)
        _box(axis, (0.19, 0.30), 0.26, 0.42, "EDSR 去噪器\nscale = 1\n作为第 1 阶段训练", facecolor=COLORS["model"], fontsize=8)
        _box(axis, (0.49, 0.37), 0.17, 0.28, "冻结去噪器输出\nLR\n1 × 64 × 64", facecolor=COLORS["selection"], fontsize=8)
        _box(axis, (0.70, 0.30), 0.24, 0.42, "EDSR 超分辨率器\nscale = 2\n作为第 2 阶段训练", facecolor=COLORS["model"], fontsize=8)
        _arrow(axis, (0.15, 0.51), (0.19, 0.51))
        _arrow(axis, (0.45, 0.51), (0.49, 0.51))
        _arrow(axis, (0.66, 0.51), (0.70, 0.51))
        _box(axis, (0.34, 0.06), 0.50, 0.12, "总更新数相同；含噪路线的 LR 与 HR 均使用含噪参考", facecolor="#F4F6F8", fontsize=7.4, linewidth=0.9)

        figure.suptitle("Phase L 恢复网络结构（按当前实现绘制）", fontsize=14, y=1.01)
        figure.text(0.5, 0.005, "模块数量与张量尺度来自当前代码/config；本图不表示性能结果。", ha="center", fontsize=8, color="#526273")
        figure.tight_layout(rect=(0, 0.05, 1, 0.94), w_pad=1.5)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)


def _figure_supervision(path: Path) -> None:
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.facecolor": "white",
            "font.family": FONT_FAMILY,
            "font.size": 9,
            "savefig.facecolor": "white",
        }
    ):
        figure, axis = plt.subplots(figsize=(11.6, 5.0))
        _setup_axis(axis, "")
        _box(axis, (0.04, 0.67), 0.22, 0.20, "单张 SAR LR 输入\n（各方法共享）", facecolor=COLORS["input"])
        _box(axis, (0.39, 0.67), 0.23, 0.20, "恢复模型\nfθ(xLR)", facecolor=COLORS["model"], fontsize=10)
        _box(axis, (0.75, 0.67), 0.21, 0.20, "预测 HR\ny_hat_HR", facecolor=COLORS["target"], fontsize=10)
        _arrow(axis, (0.26, 0.77), (0.39, 0.77))
        _arrow(axis, (0.62, 0.77), (0.75, 0.77))

        _box(axis, (0.04, 0.30), 0.28, 0.22, "M = 1 / 2 / 4 / 8 个含噪 HR 参考\n{R_1, ..., R_m}\n（仅训练阶段用于构造目标）", facecolor=COLORS["input"])
        _box(axis, (0.40, 0.30), 0.26, 0.22, "目标算子\n等权均值 · 中位数\n可靠性加权候选", facecolor=COLORS["target"], fontsize=8.5)
        _box(axis, (0.75, 0.30), 0.21, 0.22, "MSE 监督\nL = ||y_hat_HR - R_ref||^2", facecolor="#F8E9E8", fontsize=9)
        _arrow(axis, (0.32, 0.41), (0.40, 0.41))
        _arrow(axis, (0.66, 0.41), (0.75, 0.41))
        _arrow(axis, (0.855, 0.67), (0.855, 0.52), color="#B44A45", connection="angle3,angleA=-90,angleB=0")

        _box(axis, (0.04, 0.035), 0.31, 0.15, "Clean development HR\n在 dev 输入上选择 checkpoint", facecolor=COLORS["selection"], fontsize=8.5)
        _box(axis, (0.40, 0.035), 0.26, 0.15, "冻结 best checkpoint\n+ config / manifest", facecolor=COLORS["selection"], fontsize=8.5)
        _box(axis, (0.75, 0.035), 0.21, 0.15, "冻结后才开放\nevaluation / stress", facecolor=COLORS["evaluation"], fontsize=8.5)
        _arrow(axis, (0.35, 0.11), (0.40, 0.11), color="#64508A")
        _arrow(axis, (0.66, 0.11), (0.75, 0.11), color="#64508A")
        axis.text(0.50, 0.935, "推理时模型仅接收单张 SAR LR 图像；参考集合不是模型输入。", ha="center", fontsize=9, color="#354657")
        figure.suptitle("多参考监督与选模边界", fontsize=14, y=1.01)
        figure.tight_layout(rect=(0, 0, 1, 0.93), h_pad=1.4)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)


def _figure_training_flow(path: Path) -> None:
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.facecolor": "white",
            "font.family": FONT_FAMILY,
            "font.size": 9,
            "savefig.facecolor": "white",
        }
    ):
        figure, axis = plt.subplots(figsize=(12.0, 6.0))
        _setup_axis(axis, "")
        _box(axis, (0.04, 0.73), 0.20, 0.18, "Clean synthetic HR 场景\n8 种受控场景类型", facecolor=COLORS["input"])
        _box(axis, (0.33, 0.73), 0.29, 0.18, "单一固定退化生成器\nGaussian PSF → 2× 面积平均\nGamma 强度乘子", facecolor=COLORS["input"], fontsize=8.5)
        _box(axis, (0.72, 0.78), 0.23, 0.15, "训练集\n1,024 组", facecolor=COLORS["model"])
        _box(axis, (0.72, 0.57), 0.23, 0.15, "开发集\n256 组", facecolor=COLORS["selection"])
        _box(axis, (0.72, 0.36), 0.23, 0.15, "评价集\n512 组", facecolor=COLORS["evaluation"])
        _box(axis, (0.72, 0.15), 0.23, 0.15, "压力测试命名空间\n4,096 个 group ID", facecolor="#F4F6F8")
        _arrow(axis, (0.24, 0.82), (0.33, 0.82))
        for y in (0.855, 0.645, 0.435, 0.225):
            _arrow(axis, (0.62, 0.82), (0.72, y), linewidth=1.0)

        _box(axis, (0.04, 0.38), 0.24, 0.19, "配对方法组\nDirect-HR · EDSR-Joint\nDN→SR · L2/L3/L4", facecolor=COLORS["model"], fontsize=8.5)
        _box(axis, (0.35, 0.38), 0.25, 0.19, "在训练角色上训练\nclean/noisy 目标路径\n每对方法更新数相同", facecolor=COLORS["model"], fontsize=8.5)
        _box(axis, (0.04, 0.10), 0.24, 0.17, "开发集选模\nclean target · 固定规则\n不访问 evaluation", facecolor=COLORS["selection"], fontsize=8.3)
        _box(axis, (0.35, 0.10), 0.25, 0.17, "冻结并核验\ncheckpoint / config /\nsource / input manifests", facecolor=COLORS["selection"], fontsize=8.3)
        _arrow(axis, (0.28, 0.475), (0.35, 0.475))
        _arrow(axis, (0.72, 0.78), (0.60, 0.57), linewidth=1.0)
        _arrow(axis, (0.475, 0.38), (0.20, 0.27), color="#64508A", connection="angle3,angleA=-90,angleB=0")
        _arrow(axis, (0.28, 0.185), (0.35, 0.185), color="#64508A")
        _arrow(axis, (0.60, 0.185), (0.72, 0.435), color="#B44A45")
        _arrow(axis, (0.60, 0.185), (0.72, 0.225), color="#B44A45")
        axis.text(0.835, 0.965, "状态：GPU 训练与正式评价未运行", ha="center", fontsize=8.5, color="#A33D38", fontweight="semibold")
        figure.suptitle("Phase L 数据角色、训练、选模与评价流程", fontsize=14, y=1.01)
        figure.text(0.5, 0.015, "流程图依据当前实现绘制；指向 evaluation/stress 的箭头仅在 checkpoint 冻结后生效。", ha="center", fontsize=8, color="#526273")
        figure.tight_layout(rect=(0, 0.045, 1, 0.93), w_pad=1.0, h_pad=1.0)
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)


def generate_method_figures(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    missing = [path.as_posix() for path in SOURCE_PATHS if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"示意图依赖源码缺失：{missing}")
    root.mkdir(parents=True, exist_ok=False)
    figures = {
        "architectures": root / "phase_l_architectures.pdf",
        "supervision": root / "phase_l_multireference_supervision.pdf",
        "training_flow": root / "phase_l_training_flow.pdf",
    }
    _figure_architectures(figures["architectures"])
    _figure_supervision(figures["supervision"])
    _figure_training_flow(figures["training_flow"])
    command = f"{sys.executable} -m scripts.phase_l_method_figures --output-dir {root.as_posix()}"
    manifest = {
        "run_id": "phase_l_method_figures_20261216_v7",
        "status": "complete",
        "figure_type": "代码结构与协议流程图；不是模型性能结果",
        "source_files_sha256": {path.as_posix(): _sha256(path) for path in SOURCE_PATHS},
        "environment": {
            "python": sys.version.split()[0],
            "matplotlib": matplotlib.__version__,
            "figure_font": {
                "family": FONT_FAMILY,
                "path": str(FONT_PATH),
                "sha256": _sha256(FONT_PATH),
            },
        },
        "code_state": {
            "commit": _git_value("rev-parse", "HEAD"),
            "dirty": bool(_git_value("status", "--porcelain")),
        },
        "command": command,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "figures": {name: path.name for name, path in figures.items()},
        "notes_zh": [
            "网络图按当前 Direct-HR、EDSR-Joint 与 DN→SR 构造器绘制。",
            "监督图区分训练目标、开发选择与冻结后 evaluation/stress 角色。",
            "训练流程图显式标出 GPU 训练和正式评价尚未运行；它不代表任何模型性能。",
        ],
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json(root / "figure_manifest.json", manifest)
    (root / "command.txt").write_text(command + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="生成 Phase L 方法结构与实验流程 PDF 图件")
    parser.add_argument("--output-dir", required=True, help="必须使用不存在的新输出目录")
    arguments = parser.parse_args()
    result = generate_method_figures(arguments.output_dir)
    print(json.dumps({"status": result["status"], "figures": result["figures"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
