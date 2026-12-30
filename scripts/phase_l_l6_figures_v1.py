"""从冻结L6评价产物生成正式结果图、压力曲线、成本图和定性诊断。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a"
FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
METHOD_LABELS = {
    "bicubic": "双三次插值",
    "lee_bicubic": "Lee + 双三次",
    "edsr_clean_m1": "EDSR 干净监督 M1",
    "edsr_noisy_m1": "EDSR 含噪监督 M1",
    "dnsr_clean_m1": "DN→SR 干净监督 M1",
    "dnsr_noisy_m1": "DN→SR 含噪监督 M1",
    "edsr_noisy_m8_fixed": "EDSR 含噪监督 M8 固定退化",
    "edsr_noisy_m8_randomized": "EDSR 含噪监督 M8 随机退化",
    "edsr_noisy_m8_conditioned": "EDSR 含噪监督 M8 条件退化",
}
FORMAL_METHODS = tuple(key for key in METHOD_LABELS if key not in {"bicubic", "lee_bicubic"})
SEEDS = (20261222, 20261223, 20261224)
SCENE_LABELS = {
    "uniform_background": "均匀背景",
    "continuous_texture": "连续纹理",
    "multilevel_steps": "多级边缘",
    "thin_lines": "细线结构",
    "geometric_shapes": "几何形状",
    "sparse_bright_points": "稀疏亮点",
    "texture_bright_mixture": "纹理与亮点",
    "multiscale_nonstationary": "多尺度非平稳",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON根节点必须为对象：{path}")
    return value


def _num(row: dict[str, str], key: str) -> float:
    value = float(row[key])
    if not np.isfinite(value):
        raise ValueError(f"发现非有限数值：{key}")
    return value


def _style(font: FontProperties) -> None:
    plt.rcParams.update({
        "font.family": font.get_name(),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _save(fig: plt.Figure, output: Path, stem: str) -> list[Path]:
    paths = [output / f"{stem}.png", output / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=240, facecolor="white", bbox_inches="tight")
    fig.savefig(paths[1], facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return paths


def _run_dir(run: Path, method_id: str, seed: int) -> Path:
    legacy = {"edsr_clean_m1": "l1_c", "edsr_noisy_m1": "l1_d",
              "dnsr_clean_m1": "l1_e", "dnsr_noisy_m1": "l1_f"}
    prefix = legacy.get(method_id, method_id)
    return run / "runs" / f"{prefix}_s{seed}"


def _validate_inputs(run: Path) -> tuple[dict[str, Any], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    evaluation = run / "evaluation_l6_once"
    analysis = _read_json(evaluation / "analysis_report.json")
    summary = _read_json(evaluation / "evaluation_summary.json")
    if analysis.get("status") != "complete" or summary.get("status") != "evaluation_complete":
        raise ValueError("L6评价与分析必须完成后才能生成图件")
    if analysis.get("sealed_flags", {}).get("test_set_accessed") is not False:
        raise ValueError("L6分析test访问标记异常")
    if any(summary.get(key) is not False for key in ("test_set_accessed", "test_set_used")):
        raise ValueError("L6评价test flags异常")
    expected_hashes = {
        "per_group_metrics_sha256": evaluation / "per_group_metrics.csv",
        "baseline_per_group_metrics_sha256": evaluation / "baseline_per_group_metrics.csv",
        "runtime_and_cost_sha256": evaluation / "runtime_and_cost.csv",
    }
    for key, path in expected_hashes.items():
        if summary.get(key) != _sha256(path):
            raise ValueError(f"L6评价源文件哈希不匹配：{path.name}")
    for path in (evaluation / "qualitative_manifest.json", evaluation / "qualitative_predictions.npz"):
        if not path.is_file():
            raise FileNotFoundError(f"L6定性产物缺失：{path}")
    qualitative_manifest = _read_json(evaluation / "qualitative_manifest.json")
    if qualitative_manifest.get("npz_sha256") != _sha256(evaluation / "qualitative_predictions.npz"):
        raise ValueError("L6定性NPZ哈希与manifest不匹配")
    if any(qualitative_manifest.get(key) is not False for key in ("test_set_accessed", "test_set_used")):
        raise ValueError("L6定性产物test flags异常")
    return (
        analysis,
        _read_csv(evaluation / "per_group_metrics.csv"),
        _read_csv(evaluation / "baseline_per_group_metrics.csv"),
        _read_csv(evaluation / "runtime_and_cost.csv"),
    )


def _plot_metric_comparison(
    output: Path, font: FontProperties, rows: list[dict[str, str]], baseline_rows: list[dict[str, str]],
) -> list[Path]:
    all_rows = rows + baseline_rows
    methods = [key for key in METHOD_LABELS if any(r.get("method_id") == key for r in all_rows)]
    cohorts = ("evaluation", "stress")
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharey=True, facecolor="white")
    offsets = {"evaluation": -0.12, "stress": 0.12}
    colors = {"evaluation": "#277da1", "stress": "#f3722c"}
    metrics = (("psnr_db", "PSNR（dB）"), ("ssim", "SSIM"))
    for axis, (metric, title) in zip(axes, metrics):
        for y, method in enumerate(methods):
            for cohort in cohorts:
                selected = [r for r in all_rows if r.get("method_id") == method and r.get("cohort") == cohort]
                if not selected:
                    continue
                values = np.asarray([_num(r, metric) for r in selected], dtype=np.float64)
                axis.scatter(values.mean(), y + offsets[cohort], color=colors[cohort], s=54,
                             marker="o" if cohort == "evaluation" else "D", zorder=3)
        axis.set_title(title, fontproperties=font, fontsize=14)
        axis.set_xlabel("逐组指标算术均值", fontproperties=font)
        axis.set_yticks(range(len(methods)), [METHOD_LABELS[m] for m in methods], fontproperties=font)
        axis.grid(axis="x", color="#d8d8d8", linewidth=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", color="#277da1", label="evaluation：512组"),
        plt.Line2D([0], [0], marker="D", linestyle="none", color="#f3722c", label="stress：4,096组"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, prop=font,
               bbox_to_anchor=(0.5, 0.075))
    fig.suptitle("Phase L6 正式评价与退化压力集的逐组均值", fontproperties=font, fontsize=16)
    fig.text(0.5, 0.025, "点为描述性均值，不绘制推断区间；预登记配对置信界与gate见 analysis_report.json。",
             ha="center", fontproperties=font, fontsize=9)
    fig.tight_layout(rect=(0.02, 0.17, 0.98, 0.92))
    return _save(fig, output, "l6_metric_comparison")


def _plot_stress_strata(
    output: Path, font: FontProperties, rows: list[dict[str, str]], selected_baseline: str,
) -> list[Path]:
    chosen = (selected_baseline, "edsr_noisy_m8_fixed", "edsr_noisy_m8_randomized", "edsr_noisy_m8_conditioned")
    strata = sorted({r["stratum_id"] for r in rows if r["cohort"] == "stress"})
    if len(strata) != 18:
        raise ValueError(f"L6压力strata应为18项，实际{len(strata)}")
    fig, axis = plt.subplots(figsize=(16, 7), facecolor="white")
    colors = ("#277da1", "#90be6d", "#f3722c", "#9b5de5")
    for method, color in zip(chosen, colors):
        means: list[float] = []
        for stratum in strata:
            values = [_num(r, "psnr_db") for r in rows if r["cohort"] == "stress"
                      and r["method_id"] == method and r["stratum_id"] == stratum]
            if not values:
                raise ValueError(f"压力层缺少{method}/{stratum}记录")
            means.append(float(np.mean(values)))
        axis.plot(range(len(strata)), means, marker="o", linewidth=1.6, markersize=4,
                  label=METHOD_LABELS[method], color=color)
    axis.set_xticks(range(len(strata)), strata, rotation=55, ha="right", fontproperties=font)
    axis.set_ylabel("PSNR（dB）", fontproperties=font)
    axis.set_title("L6 预登记压力条件下的PSNR描述", fontproperties=font, fontsize=15)
    axis.grid(axis="y", color="#d8d8d8", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, prop=font, ncol=2)
    fig.text(0.5, 0.015, "连接线仅表示预登记类别顺序，不表示连续物理剂量；点为逐组/seed描述性均值。",
             ha="center", fontproperties=font, fontsize=9)
    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.95))
    return _save(fig, output, "l6_stress_strata_psnr")


def _plot_quality_cost(
    output: Path, font: FontProperties, rows: list[dict[str, str]], baseline_rows: list[dict[str, str]],
    cost_rows: list[dict[str, str]],
) -> list[Path]:
    all_rows = rows + baseline_rows
    eval_rows = [r for r in all_rows if r["cohort"] == "evaluation"]
    eval_costs = [r for r in cost_rows if r["cohort"] == "evaluation"]
    fig, axis = plt.subplots(figsize=(10, 7), facecolor="white")
    annotation_offsets = {
        "edsr_clean_m1": (-142, 10),
        "edsr_noisy_m1": (10, -18),
        "dnsr_clean_m1": (10, 10),
        "dnsr_noisy_m1": (10, -14),
        "edsr_noisy_m8_fixed": (10, -7),
        "edsr_noisy_m8_conditioned": (10, 12),
    }
    for method in [key for key in METHOD_LABELS if any(r["method_id"] == key for r in eval_rows)]:
        scores = [_num(r, "psnr_db") for r in eval_rows if r["method_id"] == method]
        latencies = [_num(r, "inference_latency_ms_per_group") for r in eval_costs
                     if r["method_id"] == method]
        if not scores or not latencies:
            raise ValueError(f"L6质量/成本记录缺失：{method}")
        color = "#d1495b" if method == "edsr_noisy_m8_randomized" else "#277da1"
        point = axis.scatter(float(np.mean(latencies)), float(np.mean(scores)), s=72,
                             color=color, edgecolor="white", linewidth=0.7, zorder=3)
        axis.annotate(METHOD_LABELS[method], (point.get_offsets()[0, 0], point.get_offsets()[0, 1]),
                      xytext=annotation_offsets.get(method, (8, 4)), textcoords="offset points",
                      ha="right" if method == "edsr_clean_m1" else "left",
                      fontsize=8, fontproperties=font)
    axis.set_xlabel("推理延迟（毫秒/组，三seed均值）", fontproperties=font)
    axis.set_ylabel("evaluation PSNR（dB，逐组均值）", fontproperties=font)
    axis.set_title("Phase L6 质量与推理成本", fontproperties=font, fontsize=15)
    axis.grid(color="#d8d8d8", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, output, "l6_quality_cost")


def _plot_convergence(output: Path, font: FontProperties, run: Path) -> list[Path]:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), sharey=True, facecolor="white")
    palette = plt.get_cmap("tab10").colors
    for axis, seed in zip(axes, SEEDS):
        for method_index, method in enumerate(FORMAL_METHODS):
            run_dir = _run_dir(run, method, seed)
            if method.startswith("dnsr_") and (run_dir / "stage2_super_resolution/selection_log.csv").is_file():
                log_path = run_dir / "stage2_super_resolution/selection_log.csv"
                shift = 10_000
            else:
                log_path = run_dir / "selection_log.csv"
                shift = 0
            if not log_path.is_file():
                raise FileNotFoundError(f"L6 checkpoint选择日志缺失：{log_path}")
            records = _read_csv(log_path)
            updates = np.asarray([int(row["update"]) + shift for row in records], dtype=np.int64)
            scores = np.asarray([_num(row, "selection_psnr_db") for row in records], dtype=np.float64)
            if not len(updates) or np.any(np.diff(updates) <= 0):
                raise ValueError(f"L6 selection log为空或update不递增：{log_path}")
            axis.plot(updates, scores, linewidth=1.25, color=palette[method_index % len(palette)],
                      label=METHOD_LABELS[method])
        axis.set_title(f"配对seed {seed}", fontproperties=font)
        axis.set_xlabel("更新步数", fontproperties=font)
        axis.grid(color="#d8d8d8", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("development_l1_formal 四条件均值 PSNR（dB）", fontproperties=font)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, prop=font,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Phase L6 checkpoint selection 收敛曲线", fontproperties=font, fontsize=15)
    fig.tight_layout(rect=(0.02, 0.10, 0.98, 0.91))
    return _save(fig, output, "l6_training_convergence")


def _load_qualitative(run: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    evaluation = run / "evaluation_l6_once"
    path = evaluation / "qualitative_predictions.npz"
    manifest = _read_json(evaluation / "qualitative_manifest.json")
    if manifest.get("npz_sha256") != _sha256(path):
        raise ValueError("L6 qualitative predictions哈希不匹配")
    archive = np.load(path, allow_pickle=False)
    arrays = {key: np.asarray(archive[key]) for key in archive.files}
    archive.close()
    if arrays["group_ids"].shape != (8,) or len(set(arrays["scene_types"].tolist())) != 8:
        raise ValueError("L6定性样本不符合每个scene type一个样本的冻结规则")
    return arrays, manifest


def _plot_qualitative(
    output: Path, font: FontProperties, run: Path, selected_baseline: str,
) -> tuple[list[Path], list[Path], float]:
    arrays, _ = _load_qualitative(run)
    seed = SEEDS[0]
    scene_types = [str(value) for value in arrays["scene_types"]]
    candidate = "edsr_noisy_m8_randomized"
    overview_methods = (selected_baseline, "edsr_clean_m1", candidate)
    images: list[tuple[str, np.ndarray]] = [
        (f"{method}_s{seed}", arrays[f"{method}_s{seed}"][:, 0]) for method in overview_methods
    ]
    targets = arrays["clean_hr"][:, 0]
    inputs = np.repeat(np.repeat(arrays["input_lr"][:, 0], 2, axis=1), 2, axis=2)
    crops = (slice(32, 96), slice(32, 96))
    fig, axes = plt.subplots(8, 8, figsize=(18, 17), facecolor="white")
    columns: list[tuple[str, np.ndarray, bool]] = [
        ("LR输入（nearest显示）", inputs, False),
        ("固定clean HR目标", targets, False),
        (METHOD_LABELS[overview_methods[0]], images[0][1], False),
        (METHOD_LABELS[overview_methods[1]], images[1][1], False),
        (METHOD_LABELS[overview_methods[2]], images[2][1], False),
        ("目标中心固定裁剪", targets[:, crops[0], crops[1]], False),
        ("基线中心固定裁剪", images[0][1][:, crops[0], crops[1]], False),
        ("随机M8中心固定裁剪", images[2][1][:, crops[0], crops[1]], False),
    ]
    for col, (title, data, _) in enumerate(columns):
        axes[0, col].set_title(title, fontproperties=font, fontsize=8)
        for row in range(8):
            axes[row, col].imshow(data[row], cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    for row, scene_type in enumerate(scene_types):
        axes[row, 0].set_ylabel(f"{SCENE_LABELS.get(scene_type, scene_type)}\nID {int(arrays['group_ids'][row])}",
                                fontproperties=font, fontsize=8)
    fig.suptitle("L6预登记定性样本与固定中心放大裁剪（单seed；共同[0,1]显示范围）",
                 fontproperties=font, fontsize=14)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.96))
    overview_paths = _save(fig, output, "l6_qualitative_examples")

    error_methods = tuple(dict.fromkeys((selected_baseline, "edsr_clean_m1", "edsr_noisy_m1",
                                         "edsr_noisy_m8_fixed", candidate)))
    errors = []
    for method in error_methods:
        prediction = arrays[f"{method}_s{seed}"][:, 0]
        errors.append(np.abs(prediction - targets))
    error_vmax = float(np.quantile(np.concatenate([item.ravel() for item in errors]), 0.99))
    if not np.isfinite(error_vmax) or error_vmax <= 0:
        raise ValueError("L6误差图显示范围无效")
    fig, axes = plt.subplots(8, len(error_methods), figsize=(14, 17), facecolor="white")
    for col, method in enumerate(error_methods):
        axes[0, col].set_title(METHOD_LABELS[method], fontproperties=font, fontsize=8)
        for row in range(8):
            axes[row, col].imshow(errors[col][row], cmap="magma", vmin=0.0, vmax=error_vmax,
                                  interpolation="nearest")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    for row, scene_type in enumerate(scene_types):
        axes[row, 0].set_ylabel(SCENE_LABELS.get(scene_type, scene_type), fontproperties=font, fontsize=8)
    fig.suptitle(f"L6定性样本绝对误差图（共同色标 0–{error_vmax:.4g}；非评价指标）",
                 fontproperties=font, fontsize=14)
    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.96))
    error_paths = _save(fig, output, "l6_qualitative_error_maps")
    return overview_paths, error_paths, error_vmax


def _plot_profiles(output: Path, font: FontProperties, run: Path, selected_baseline: str) -> list[Path]:
    arrays, _ = _load_qualitative(run)
    seed = SEEDS[0]
    scene_types = [str(value) for value in arrays["scene_types"]]
    target = arrays["clean_hr"][:, 0]
    methods = tuple(dict.fromkeys((selected_baseline, "edsr_clean_m1", "edsr_noisy_m1",
                                   "edsr_noisy_m8_fixed", "edsr_noisy_m8_randomized",
                                   "edsr_noisy_m8_conditioned")))
    specs = (("sparse_bright_points", "亮点剖面", "bright"),
             ("multilevel_steps", "边缘剖面", "edge"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")
    for axis, (scene_type, title, kind) in zip(axes, specs):
        if scene_type not in scene_types:
            raise ValueError(f"L6预登记定性样本缺少scene type：{scene_type}")
        index = scene_types.index(scene_type)
        reference = target[index]
        if kind == "bright":
            y, x = np.unravel_index(int(np.argmax(reference)), reference.shape)
            profile_target = reference[y, :]
            caption = f"目标全局最大值行 y={y}"
        else:
            gy, gx = np.gradient(reference)
            magnitude = np.hypot(gx, gy)
            magnitude[:16, :] = 0
            magnitude[-16:, :] = 0
            magnitude[:, :16] = 0
            magnitude[:, -16:] = 0
            y, x = np.unravel_index(int(np.argmax(magnitude)), magnitude.shape)
            if abs(gx[y, x]) >= abs(gy[y, x]):
                profile_target = reference[y, :]
                caption = f"目标最大梯度行 y={y}"
            else:
                profile_target = reference[:, x]
                caption = f"目标最大梯度列 x={x}"
        axis.plot(profile_target, color="black", linewidth=2.0, label="clean HR目标")
        for method_index, method in enumerate(methods):
            prediction = arrays[f"{method}_s{seed}"][index, 0]
            profile = prediction[y, :] if kind == "bright" or abs(gx[y, x]) >= abs(gy[y, x]) else prediction[:, x]
            axis.plot(profile, linewidth=1.0, alpha=0.9, label=METHOD_LABELS[method])
        axis.set_title(f"{title}：{caption}", fontproperties=font, fontsize=11)
        axis.set_xlabel("HR像素坐标", fontproperties=font)
        axis.set_ylabel("normalized intensity", fontproperties=font)
        axis.grid(color="#d8d8d8", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, prop=font,
               bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("亮点与强边缘目标剖面（预登记scene type；按目标确定剖面位置）",
                 fontproperties=font, fontsize=14)
    fig.tight_layout(rect=(0.02, 0.12, 0.98, 0.91))
    return _save(fig, output, "l6_edge_peak_profiles")


def generate_l6_figures(
    run_dir: str | Path = DEFAULT_RUN, output_dir: str | Path | None = None,
) -> dict[str, Any]:
    run = Path(run_dir)
    evaluation = run / "evaluation_l6_once"
    output = Path(output_dir) if output_dir is not None else evaluation / "figures_l6_v1"
    if output_dir is not None and not output.is_absolute():
        output = evaluation / output
    if output.exists():
        raise FileExistsError(f"拒绝覆盖既有L6图件目录：{output}")
    if not FONT_PATH.is_file():
        raise FileNotFoundError(f"L6图件字体不可用：{FONT_PATH}")
    analysis, rows, baseline_rows, costs = _validate_inputs(run)
    font = FontProperties(fname=str(FONT_PATH))
    _style(font)
    output.mkdir(parents=True, exist_ok=False)
    output_paths: list[Path] = []
    output_paths.extend(_plot_metric_comparison(output, font, rows, baseline_rows))
    output_paths.extend(_plot_stress_strata(
        output, font, rows, str(analysis["selected_same_supervision_stress_baseline"])
    ))
    output_paths.extend(_plot_quality_cost(output, font, rows, baseline_rows, costs))
    output_paths.extend(_plot_convergence(output, font, run))
    overview, errors, error_vmax = _plot_qualitative(
        output, font, run, str(analysis["selected_same_supervision_stress_baseline"])
    )
    output_paths.extend(overview)
    output_paths.extend(errors)
    output_paths.extend(_plot_profiles(
        output, font, run, str(analysis["selected_same_supervision_stress_baseline"])
    ))
    evaluation_files = (
        evaluation / "analysis_report.json", evaluation / "evaluation_summary.json",
        evaluation / "per_group_metrics.csv", evaluation / "baseline_per_group_metrics.csv",
        evaluation / "runtime_and_cost.csv", evaluation / "qualitative_manifest.json",
        evaluation / "qualitative_predictions.npz",
    )
    manifest = {
        "title_zh": "Phase L6正式评价、压力与定性图件",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_hashes": {path.name: _sha256(path) for path in evaluation_files},
        "generator_sha256": _sha256(Path(__file__).resolve()),
        "font_path": FONT_PATH.as_posix(),
        "font_sha256": _sha256(FONT_PATH),
        "selected_stress_baseline": analysis["selected_same_supervision_stress_baseline"],
        "qualitative_seed": SEEDS[0],
        "qualitative_group_ids": _qualitative_group_ids(evaluation / "qualitative_predictions.npz"),
        "error_map_common_vmax_99th_percentile": error_vmax,
        "interpretation_zh": "均值和曲线图均为描述性展示；正式推断与gate以冻结analysis_report.json为准。定性示例按预登记scene type与group ID规则，剖面位置由固定目标图按规则选出。",
        "test_set_accessed": False,
        "test_set_used": False,
        "outputs": {path.name: _sha256(path) for path in output_paths},
    }
    manifest_path = output / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _qualitative_group_ids(path: Path) -> list[int]:
    with np.load(path, allow_pickle=False) as archive:
        return [int(value) for value in archive["group_ids"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output-dir", type=Path,
                        help="新图件目录；相对路径以evaluation_l6_once为基准")
    args = parser.parse_args()
    manifest = generate_l6_figures(args.training_dir, args.output_dir)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
