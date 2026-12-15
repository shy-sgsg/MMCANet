"""Phase K 15 项白底科研图件生成器；只读取 v5 Screen、固定捕获和模型记录。"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/phase_k_mplconfig")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from scripts.run_phase_k import ROOT
from scripts.phase_k_screen_integrity import verify_capture_chain

EXPERIMENT_ROOT = ROOT / "experiments/phase_k_synthetic_20261211_v5"
RUNS_ROOT = EXPERIMENT_ROOT / "runs"
FIGURE_ROOT = EXPERIMENT_ROOT / "figures_phase_k_v2"
FIGURE_STAGE_ROOT = EXPERIMENT_ROOT / f"figures_phase_k_v2.building-{os.getpid()}"
METHODS_A = ("K-A0", "K-A1", "K-A3-C2", "K-A4", "K-A5")
METHOD_LABELS = {
    "K-A0": "EDSR-Joint",
    "K-A1": "Direct-HR",
    "K-A2": "CSD 无辅助",
    "K-A3-C1": "CSD-C1",
    "K-A3-C2": "CSD-C2",
    "K-A4": "SwinIR-Joint",
    "K-A5": "DN→SR 级联",
    "K-B1": "Clean-MSE",
    "K-B3": "Noisy-MSE",
}
COHORTS = ("screen_a", "screen_b", "screen_c")
SCENE_LABELS = {
    "uniform_background": "均匀/缓变",
    "continuous_texture": "连续纹理",
    "multilevel_steps": "多级台阶",
    "thin_lines": "细线",
    "geometric_shapes": "几何结构",
    "sparse_bright_points": "稀疏亮点",
    "texture_bright_mixture": "纹理+亮点",
    "multiscale_nonstationary": "多尺度非平稳",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK SC", "AR PL UKai CN", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "#667085",
        "axes.labelcolor": "#202939",
        "text.color": "#202939",
        "xtick.color": "#475467",
        "ytick.color": "#475467",
        "grid.color": "#D0D5DD",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "grid.alpha": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "font.size": 9,
    })


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float:
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"图件输入包含非有限数值：{value}")
    return number


def _completed_runs() -> dict[tuple[str, int, str], Path]:
    result: dict[tuple[str, int, str], Path] = {}
    for manifest_path in RUNS_ROOT.rglob("manifest.json"):
        if "_interrupted" in manifest_path.parts:
            continue
        manifest = _read_json(manifest_path)
        if manifest.get("status") != "complete":
            continue
        fingerprint = manifest.get("input_fingerprint", {})
        method = str(fingerprint.get("method_id", ""))
        condition = fingerprint.get("robustness_condition", {})
        robustness_name = str(condition.get("name", "")) if isinstance(condition, dict) else ""
        key = (method, int(manifest["seed"]), robustness_name)
        if key in result:
            raise ValueError(f"图件输入发现重复 complete run：{key}")
        result[key] = manifest_path.parent
    return result


def _plot_path(name: str) -> Path:
    return FIGURE_STAGE_ROOT / name


def _save(fig: plt.Figure, name: str, *, rect: tuple[float, float, float, float] | None = None) -> None:
    fig.tight_layout(rect=rect)
    path = _plot_path(name)
    if path.exists():
        raise FileExistsError(f"拒绝覆盖既有图件：{path}")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _validate_inputs() -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any], dict[tuple[str, int, str], Path], dict[str, str]]:
    started_path = EXPERIMENT_ROOT / "screen_access_started.json"
    completed = EXPERIMENT_ROOT / "screen_access_completed.json"
    analysis_path = EXPERIMENT_ROOT / "screen_analysis.json"
    analysis_completed = EXPERIMENT_ROOT / "screen_analysis_completed.json"
    metrics_path = EXPERIMENT_ROOT / "screen_per_group_metrics.csv"
    capture_path = EXPERIMENT_ROOT / "screen_qualitative_capture/capture_manifest.json"
    freeze_path = EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"
    for path in (started_path, completed, analysis_path, analysis_completed, metrics_path, capture_path, freeze_path):
        if not path.is_file():
            raise FileNotFoundError(f"缺少图件输入：{path}")
    started = _read_json(started_path)
    access = _read_json(completed)
    analysis_marker = _read_json(analysis_completed)
    if (
        int(started.get("screen_access_count", 0)) != 1
        or started.get("test_set_accessed")
        or started.get("test_set_used")
    ):
        raise ValueError("Screen 开始标记不符合一次性/test 隔离合同")
    if access.get("status") != "complete" or access.get("screen_access_count") != 1 or access.get("test_set_accessed") or access.get("test_set_used"):
        raise ValueError("Screen 访问标记不符合一次性/隔离合同")
    if analysis_marker.get("status") != "complete" or analysis_marker.get("screen_access_count") != 1:
        raise ValueError("Screen 分析缺少有效完成标记")
    if analysis_marker.get("test_set_accessed") or analysis_marker.get("test_set_used"):
        raise ValueError("Screen 分析完成标记违反 test 隔离合同")
    started_sha = _sha256(started_path)
    if access.get("screen_access_started_sha256") != started_sha:
        raise ValueError("Screen 完成标记中的开始标记 SHA256 不匹配")
    expected_hashes = {
        "screen_access_started_sha256": (started_path, analysis_marker.get("screen_access_started_sha256")),
        "screen_access_completed_sha256": (completed, analysis_marker.get("screen_access_completed_sha256")),
        "screen_csv_sha256": (metrics_path, analysis_marker.get("screen_csv_sha256")),
        "analysis_sha256": (analysis_path, analysis_marker.get("analysis_sha256")),
        "checkpoint_freeze_sha256": (freeze_path, analysis_marker.get("checkpoint_freeze_sha256")),
    }
    for label, (source, expected) in expected_hashes.items():
        if not expected or _sha256(source) != expected:
            raise ValueError(f"Screen 分析完成标记中的 {label} 不匹配")
    if analysis_marker.get("capture_manifest_sha256") != access.get("qualitative_capture_manifest_sha256"):
        raise ValueError("Screen 分析完成标记与定性捕获 manifest 不一致")
    verified_csv, capture, verified_inputs = verify_capture_chain(ROOT, access, completion_path=completed)
    if verified_csv.resolve() != metrics_path.resolve():
        raise ValueError("Screen 完成标记中的结果 CSV 路径与预期路径不一致")
    if not capture:
        raise ValueError("Screen 完成标记未绑定定性样本捕获")
    if capture.get("screen_access_count") != 1 or capture.get("test_set_accessed") or capture.get("test_set_used"):
        raise ValueError("定性捕获 manifest 不符合一次性/隔离合同")
    rows = _read_csv(verified_csv)
    if not rows:
        raise ValueError("Screen 逐组结果为空")
    analysis = _read_json(analysis_path)
    provenance = analysis.get("provenance", {})
    if (
        provenance.get("screen_access_completed_sha256") != analysis_marker.get("screen_access_completed_sha256")
        or provenance.get("screen_csv_sha256") != analysis_marker.get("screen_csv_sha256")
        or provenance.get("checkpoint_freeze_sha256") != analysis_marker.get("checkpoint_freeze_sha256")
    ):
        raise ValueError("Screen 分析 JSON 的来源指纹与完成标记不一致")
    return analysis, rows, capture, _completed_runs(), verified_inputs


def _method_mean(rows: list[dict[str, str]], method: str, cohort: str, metric: str) -> float:
    values = [_number(row[metric]) for row in rows if row["method_id"] == method and row["cohort"] == cohort and row.get(metric) not in {"", "None"}]
    if not values:
        raise ValueError(f"缺少图件指标：{method}/{cohort}/{metric}")
    return float(np.mean(values, dtype=np.float64))


def _screen_method_rows(rows: list[dict[str, str]], method: str, cohort: str) -> list[dict[str, str]]:
    return [row for row in rows if row["method_id"] == method and row["cohort"] == cohort]


def _figure_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = [
        (0.3, 2.45, 1.45, 1.05, "LR SAR\n[1,1,64,64]", "#EAF2FF"),
        (2.2, 2.45, 2.05, 1.05, "共享卷积主干\n特征 F", "#EEF4FF"),
        (5.0, 4.0, 2.1, 1.05, "粗尺度强度分支\nĈ = Softplus(·)+ε", "#EAF8F0"),
        (5.0, 0.9, 2.1, 1.05, "子像元结构分支\nZ → Softmax → P̂", "#FFF4E5"),
        (8.0, 2.45, 1.7, 1.05, "X̂ₖ = 4 Ĉ P̂ₖ\nPixelShuffle", "#F4F0FF"),
        (10.35, 2.45, 1.35, 1.05, "HR SAR\n[1,1,128,128]", "#FDECEC"),
    ]
    for x, y, width, height, label, color in boxes:
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.06,rounding_size=0.08", facecolor=color, edgecolor="#667085", linewidth=1.1)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)
    arrows = [((1.75, 2.98), (2.2, 2.98)), ((4.25, 3.1), (5.0, 4.5)), ((4.25, 2.85), (5.0, 1.45)), ((7.1, 4.5), (8.0, 3.2)), ((7.1, 1.45), (8.0, 2.75)), ((9.7, 2.98), (10.35, 2.98))]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color="#475467", linewidth=1.25))
    ax.text(6.05, 5.45, "粗尺度与子像元结构分支仅作一次轻量特征交互", ha="center", va="center", fontsize=9, color="#475467")
    ax.text(6.0, 0.35, "面积平均分解：C = ¼ΣₖXₖ，Pₖ = Xₖ/ΣⱼXⱼ；不把 Gaussian PSF 包含在分解算子中", ha="center", va="center", fontsize=9, color="#475467")
    ax.set_title("CSD-JDSR 网络与重建路径", fontsize=14, pad=12)
    _save(fig, "01_csd_architecture.png")


def _capture_arrays(capture: dict[str, Any], method: str, seed: int, cohort: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    run_id = next((run_id for run_id, record in capture["runs"].items() if record["method_id"] == method and int(record["seed"]) == seed), None)
    if run_id is None:
        raise KeyError(f"定性捕获缺少 run：{method}/{seed}")
    cohort_path = ROOT / capture["cohorts"][cohort]["capture_file"]
    pred_path = ROOT / capture["prediction_files"][run_id][cohort]["path"]
    with np.load(cohort_path, allow_pickle=False) as archive:
        cohort_data = {key: archive[key].copy() for key in archive.files}
    with np.load(pred_path, allow_pickle=False) as archive:
        predictions = {key: archive[key].copy() for key in archive.files}
    return cohort_data, predictions


def _fixed_group_for_scene(cohort_data: dict[str, np.ndarray], scene_type: str) -> int:
    matches = np.flatnonzero(cohort_data["scene_types"].astype(str) == scene_type)
    if len(matches) == 0:
        raise ValueError(f"固定捕获缺少 scene_type：{scene_type}")
    group_ids = cohort_data["group_ids"][matches]
    return int(group_ids[np.argmin(group_ids)])


def _image_by_group(prediction_data: dict[str, np.ndarray], group_id: int, field: str = "predictions") -> np.ndarray:
    matches = np.flatnonzero(prediction_data["group_ids"] == int(group_id))
    if len(matches) != 1:
        raise ValueError(f"定性预测中 group_id 不唯一或缺失：{group_id}")
    return prediction_data[field][int(matches[0])]


def _figure_decomposition(capture: dict[str, Any], selected_csd: str) -> None:
    scene_type = "sparse_bright_points"
    cohort_data, pred_data = _capture_arrays(capture, selected_csd, 2026121101, "screen_a")
    group_id = _fixed_group_for_scene(cohort_data, scene_type)
    row = int(np.flatnonzero(cohort_data["group_ids"] == group_id)[0])
    reference = cohort_data["references"][row]
    lr = np.repeat(np.repeat(cohort_data["inputs"][row], 2, axis=0), 2, axis=1)
    prediction = _image_by_group(pred_data, group_id)
    coarse = _image_by_group(pred_data, group_id, "coarse")
    proportions = _image_by_group(pred_data, group_id, "proportions")
    images = [(lr, "LR 输入（最近邻放大）", "gray", 0, 1), (reference, "HR 参考", "gray", 0, 1), (np.repeat(np.repeat(coarse, 2, 0), 2, 1), "预测粗尺度 Ĉ", "gray", 0, 1)]
    images.extend((np.repeat(np.repeat(proportions[index], 2, 0), 2, 1), f"子像元比例 P̂{index + 1}", "viridis", 0, 1) for index in range(4))
    images.append((prediction, "重建 X̂", "gray", 0, 1))
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax, (image, title, cmap, vmin, vmax) in zip(axes.flat, images, strict=True):
        ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"固定 Screen-A 样本分解示例：{SCENE_LABELS[scene_type]}，group_id={group_id}", fontsize=13)
    _save(fig, "02_intensity_structure_decomposition.png")


def _figure_convergence(run_lookup: dict[tuple[str, int, str], Path], selected_csd: str) -> None:
    methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5")
    seeds = (2026121101, 2026121102, 2026121103)
    fig, ax = plt.subplots(figsize=(9, 5.4))
    colors = plt.get_cmap("tab10").colors
    for color_index, method in enumerate(methods):
        curves = []
        for seed in seeds:
            run_dir = run_lookup[(method, seed, "")]
            curve = {int(row["step"]): _number(row["selection_metric"]) for row in _read_csv(run_dir / "selection_log.csv")}
            curves.append(curve)
            ax.plot(list(curve), list(curve.values()), color=colors[color_index], alpha=0.22, linewidth=0.9)
        common = sorted(set.intersection(*(set(curve) for curve in curves)))
        matrix = np.asarray([[curve[step] for step in common] for curve in curves])
        mean = matrix.mean(axis=0)
        spread = matrix.std(axis=0, ddof=1)
        ax.plot(common, mean, color=colors[color_index], linewidth=2, label=METHOD_LABELS[method])
        ax.fill_between(common, mean - spread, mean + spread, color=colors[color_index], alpha=0.12)
    ax.set(title="正式 A：Selection PSNR 收敛轨迹", xlabel="优化更新步数", ylabel="Selection PSNR（dB）")
    ax.legend(ncol=2)
    _save(fig, "03_formal_convergence.png")


def _figure_by_looks(rows: list[dict[str, str]], selected_csd: str) -> None:
    methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5", "K-B1", "K-B3")
    looks = sorted({int(row["looks"]) for row in rows})
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    colors = plt.get_cmap("tab10").colors
    for cohort_index, cohort in enumerate(COHORTS):
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        for ax, metric, label in ((axes[cohort_index, 0], "psnr_db", "PSNR（dB）"), (axes[cohort_index, 1], "ssim", "SSIM")):
            for method_index, method in enumerate(methods):
                means = []
                for level in looks:
                    values = [_number(row[metric]) for row in cohort_rows if row["method_id"] == method and int(row["looks"]) == level]
                    means.append(float(np.mean(values)) if values else np.nan)
                ax.plot(looks, means, marker="o", color=colors[method_index], label=METHOD_LABELS.get(method, method))
            ax.set_ylabel(label)
            ax.set_title(f"{cohort.upper().replace('SCREEN_', 'Screen-')}：按 L 的描述性分层")
    axes[-1, 0].set_xlabel("输入 Gamma looks L")
    axes[-1, 1].set_xlabel("输入 Gamma looks L")
    axes[0, 1].legend(ncol=2, fontsize=8)
    fig.suptitle("噪声分层仅作描述：冻结分配中 L 与 scene type 完全绑定；Screen-C stress 也与 scene type 绑定", fontsize=12)
    _save(fig, "04_metrics_by_looks.png")

def _figure_by_scene(rows: list[dict[str, str]], selected_csd: str) -> None:
    methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5", "K-B1", "K-B3")
    scene_types = [scene for scene in SCENE_LABELS if any(row["scene_type"] == scene for row in rows)]
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    colors = plt.get_cmap("tab10").colors
    for cohort_index, cohort in enumerate(COHORTS):
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        for method_index, method in enumerate(methods):
            psnr = []
            edge = []
            for scene in scene_types:
                subset = [row for row in cohort_rows if row["method_id"] == method and row["scene_type"] == scene]
                psnr.append(float(np.mean([_number(row["psnr_db"]) for row in subset])) if subset else np.nan)
                edge_values = [_number(row["edge_amplitude_mae"]) for row in subset if row.get("edge_amplitude_mae") not in {"", "None"}]
                edge.append(float(np.mean(edge_values)) if edge_values else np.nan)
            axes[cohort_index, 0].plot(range(len(scene_types)), psnr, marker="o", color=colors[method_index], label=METHOD_LABELS.get(method, method))
            axes[cohort_index, 1].plot(range(len(scene_types)), edge, marker="o", color=colors[method_index], label=METHOD_LABELS.get(method, method))
        cohort_label = cohort.upper().replace("SCREEN_", "Screen-")
        axes[cohort_index, 0].set_ylabel(f"{cohort_label}\nPSNR（dB）")
        axes[cohort_index, 1].set_ylabel(f"{cohort_label}\n边缘幅值 MAE")
        axes[cohort_index, 0].set_title("按 scene type 的 PSNR")
        axes[cohort_index, 1].set_title("按 scene type 的边缘误差")
    for ax in axes[-1]:
        ax.set_xticks(range(len(scene_types)), [SCENE_LABELS[scene] for scene in scene_types], rotation=20, ha="right")
    axes[0, 0].legend(ncol=4, fontsize=8)
    fig.suptitle("不同结构下的分层结果；Screen-C 场景类型与压力条件固定绑定", fontsize=12)
    _save(fig, "05_metrics_by_scene_type.png")

def _figure_quality_structure(rows: list[dict[str, str]], selected_csd: str) -> None:
    methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5", "K-B1", "K-B3")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
    colors = plt.get_cmap("tab10").colors
    for ax, cohort in zip(axes, COHORTS, strict=True):
        for index, method in enumerate(methods):
            subset = _screen_method_rows(rows, method, cohort)
            x = np.mean([_number(row["psnr_db"]) for row in subset])
            edge_values = [_number(row["edge_amplitude_mae"]) for row in subset if row.get("edge_amplitude_mae") not in {"", "None"}]
            if not edge_values:
                continue
            y = np.mean(edge_values)
            ax.scatter(x, y, color=colors[index], s=46)
            ax.annotate(METHOD_LABELS.get(method, method), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)
        ax.set(title=cohort.upper().replace("SCREEN_", "Screen-"), xlabel="PSNR 均值（dB）")
        ax.grid(True)
    axes[0].set_ylabel("边缘幅值 MAE 均值（越低越好）")
    fig.suptitle("去斑精度与边缘保持的均值权衡（不作 gate 区间）", fontsize=12)
    _save(fig, "06_quality_structure_tradeoff.png")


def _figure_fixed_examples(capture: dict[str, Any], selected_csd: str) -> None:
    cohort_data, _ = _capture_arrays(capture, "K-A1", 2026121101, "screen_a")
    _, direct_data = _capture_arrays(capture, "K-A1", 2026121101, "screen_a")
    _, csd_data = _capture_arrays(capture, selected_csd, 2026121101, "screen_a")
    scene_types = list(SCENE_LABELS)
    fig, axes = plt.subplots(len(scene_types), 4, figsize=(12, 18))
    titles = ("HR 参考", "输入（最近邻放大）", "Direct-HR", METHOD_LABELS[selected_csd])
    for col, title in enumerate(titles):
        axes[0, col].set_title(title)
    for row_index, scene in enumerate(scene_types):
        group_id = _fixed_group_for_scene(cohort_data, scene)
        source_row = int(np.flatnonzero(cohort_data["group_ids"] == group_id)[0])
        reference = cohort_data["references"][source_row]
        lr = np.repeat(np.repeat(cohort_data["inputs"][source_row], 2, 0), 2, 1)
        direct = _image_by_group(direct_data, group_id)
        csd = _image_by_group(csd_data, group_id)
        images = (reference, lr, direct, csd)
        axes[row_index, 0].set_ylabel(f"{SCENE_LABELS[scene]}\ngroup_id={group_id}", rotation=90, labelpad=12)
        for ax, image in zip(axes[row_index], images, strict=True):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Screen-A 固定样本比较：每类取最小 group_id，不含误差图、不按表现筛选", fontsize=13)
    _save(fig, "07_fixed_qualitative_examples.png")


def _figure_fixed_error_maps(capture: dict[str, Any], selected_csd: str) -> list[str]:
    outputs: list[str] = []
    scene_types = list(SCENE_LABELS)
    for cohort in COHORTS:
        cohort_data, _ = _capture_arrays(capture, selected_csd, 2026121101, cohort)
        _, prediction_data = _capture_arrays(capture, selected_csd, 2026121101, cohort)
        fig, axes = plt.subplots(len(scene_types), 4, figsize=(10.5, 16))
        for row_index, scene in enumerate(scene_types):
            matches = np.flatnonzero(cohort_data["scene_types"].astype(str) == scene)
            group_ids = sorted(int(value) for value in cohort_data["group_ids"][matches])
            if len(group_ids) != 4:
                raise ValueError(f"{cohort}/{scene} 预选误差图组数不为4")
            for col_index, group_id in enumerate(group_ids):
                source_row = int(np.flatnonzero(cohort_data["group_ids"] == group_id)[0])
                reference = cohort_data["references"][source_row]
                prediction = _image_by_group(prediction_data, group_id)
                error = prediction - reference
                ax = axes[row_index, col_index]
                ax.imshow(error, cmap="RdBu_r", vmin=-0.2, vmax=0.2, interpolation="nearest")
                ax.set_title(f"{group_id}", fontsize=7)
                ax.set_xticks([])
                ax.set_yticks([])
                if col_index == 0:
                    ax.set_ylabel(SCENE_LABELS[scene], rotation=90, labelpad=10)
        fig.suptitle(f"{cohort.upper().replace('SCREEN_', 'Screen-')}：全部32个固定组的{METHOD_LABELS[selected_csd]}误差图；seed=2026121101，固定±0.2", fontsize=11, y=0.995)
        filename = f"08_error_maps_{cohort}.png"
        _save(fig, filename, rect=(0.0, 0.0, 1.0, 0.96))
        outputs.append(filename)
    return outputs

def _figure_profiles(capture: dict[str, Any], selected_csd: str) -> None:
    cohort_data, _ = _capture_arrays(capture, "K-A1", 2026121101, "screen_a")
    _, direct_data = _capture_arrays(capture, "K-A1", 2026121101, "screen_a")
    _, csd_data = _capture_arrays(capture, selected_csd, 2026121101, "screen_a")
    scene_types = list(SCENE_LABELS)
    fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=True, sharey=True)
    x = np.arange(128)
    for ax, scene in zip(axes.flat, scene_types, strict=True):
        group_id = _fixed_group_for_scene(cohort_data, scene)
        row = int(np.flatnonzero(cohort_data["group_ids"] == group_id)[0])
        reference = cohort_data["references"][row]
        direct = _image_by_group(direct_data, group_id)
        csd = _image_by_group(csd_data, group_id)
        ax.plot(x, reference[64], color="#202939", linewidth=1.5, label="HR 参考")
        ax.plot(x, direct[64], color="#2E90FA", linewidth=1.0, label="Direct-HR")
        ax.plot(x, csd[64], color="#F79009", linewidth=1.0, label=METHOD_LABELS[selected_csd])
        ax.set_title(f"{SCENE_LABELS[scene]}；group_id={group_id}")
        ax.set_ylim(0, 1)
    axes[0, 0].legend(fontsize=8)
    fig.supxlabel("HR 像素位置（固定中心行 y=64）")
    fig.supylabel("强度（固定 [0,1]）")
    fig.suptitle("预先固定 group 的中心行强度剖面", fontsize=13)
    _save(fig, "09_fixed_intensity_profiles.png")


def _figure_noisy_supervision(analysis: dict[str, Any]) -> None:
    route_b = analysis.get("route_b")
    if not route_b:
        raise ValueError("Screen 分析缺少路线 B 结果")
    estimates = route_b["per_cohort_noninferiority"]
    labels = ["Screen-A", "Screen-B", "Screen-C"]
    points = [_number(estimates[cohort]["point_estimate"]) for cohort in COHORTS]
    lower = [_number(estimates[cohort]["lower"]) for cohort in COHORTS]
    upper = [_number(estimates[cohort]["upper"]) for cohort in COHORTS]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(3)
    ax.errorbar(x, points, yerr=[np.asarray(points) - lower, np.asarray(upper) - points], fmt="o", capsize=4, color="#175CD3")
    ax.axhline(-0.15, color="#D92D20", linestyle="--", linewidth=1.2, label="非劣界值 −0.15 dB")
    ax.axhline(0, color="#667085", linewidth=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Noisy-MSE − Clean-MSE PSNR（dB）")
    ax.set_title("独立含噪目标监督相对 clean 监督的 Screen 差值")
    ax.legend()
    _save(fig, "10_noisy_supervision_gap.png")


def _figure_reference_sensitivity() -> None:
    theory_path = EXPERIMENT_ROOT / "diagnostics/noisy_target_theory_mc.json"
    theory = _read_json(theory_path)
    records = theory["reference_noise_correlation_and_scene_change"]
    global_changes = sorted({float(item["delta_global"]) for item in records if float(item["local_change_fraction"]) == 0.0})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for index, delta in enumerate(global_changes):
        subset = sorted((item for item in records if float(item["delta_global"]) == delta and float(item["local_change_fraction"]) == 0.0), key=lambda item: float(item["rho_requested"]))
        axes[0].plot([float(item["rho_requested"]) for item in subset], [100.0 * float(item["relative_target_mean_bias"]) for item in subset], marker="o", label=f"全局变化 {delta:.0%}")
    local = theory["local_scene_change"]
    deciles = np.arange(1, len(local["conditional_target_mean_ratio_by_input_noise_decile"]) + 1)
    axes[1].plot(deciles, 100.0 * (np.asarray(local["conditional_target_mean_ratio_by_input_noise_decile"]) - 1.0), marker="o", color="#B54708")
    axes[0].set(xlabel="输入/参考噪声请求相关系数 ρ", ylabel="目标均值相对偏差（%）", title="参考噪声相关与辐射变化")
    axes[1].set(xlabel="输入噪声强度十分位", ylabel="条件目标均值偏差（%）", title="局部场景变化下的条件偏差")
    axes[0].legend(fontsize=8)
    fig.suptitle("Phase K noisy-target Monte Carlo：仅限预设合成机制", fontsize=12)
    _save(fig, "11_reference_noise_and_scene_sensitivity.png")


def _figure_cost_accuracy(rows: list[dict[str, str]], selected_csd: str) -> None:
    profile = _read_json(EXPERIMENT_ROOT / "model_cost_profile.json")["models"]
    alias = {"K-A3-C2": "K-A3-C1"}
    methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5")
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    colors = plt.get_cmap("tab10").colors
    for index, method in enumerate(methods):
        profile_id = alias.get(method, method)
        record = profile[profile_id]
        latency = _number(record["inference"]["median_latency_ms"])
        parameters = int(record["parameters_total_trainable"][0])
        psnr = _method_mean(rows, method, "screen_a", "psnr_db")
        ax.scatter(latency, psnr, s=45 + parameters / 8000, color=colors[index])
        ax.annotate(METHOD_LABELS.get(method, method), (latency, psnr), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="单图推理中位延迟（ms，batch=1）", ylabel="Screen-A PSNR 均值（dB）", title="精度与推理成本（圆面积随参数量增加）")
    ax.text(0.01, 0.02, "CSD-C2 采用同构 CSD-C1 的成本测量；不把卷积 MACs 估计当作完整 FLOPs。", transform=ax.transAxes, fontsize=8, color="#475467")
    _save(fig, "12_accuracy_and_inference_cost.png")


def _figure_csd_ablation(selected_csd: str) -> None:
    methods = ("K-A1", "K-A2", "K-A3-C1", "K-A3-C2")
    seed = 2026121001
    values = []
    labels = []
    for method in methods:
        run_id = f"{method.lower().replace('-', '_')}_s{seed}"
        path = RUNS_ROOT / run_id / "selection_log.csv"
        rows = _read_csv(path)
        at_20k = [row for row in rows if int(row["step"]) == 20000]
        record = at_20k[-1] if at_20k else rows[-1]
        values.append(_number(record["selection_metric"]))
        labels.append(METHOD_LABELS.get(method, method))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(labels, values, color=("#2E90FA", "#98A2B3", "#12B76A", "#F79009"))
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set(ylabel="Selection PSNR（dB）", title="CSD 输出参数化与辅助监督消融（Selection-only）")
    ax.text(0.01, 0.02, f"此图仅描述初筛 seed={seed} 的 Selection；未作为独立泛化或 Screen 证据。已选：{selected_csd}。", transform=ax.transAxes, fontsize=8, color="#475467")
    _save(fig, "13_csd_selection_ablation.png")


def main() -> int:
    if FIGURE_ROOT.exists() or FIGURE_STAGE_ROOT.exists():
        raise FileExistsError(f"图件最终/构建目录已存在，拒绝覆盖：{FIGURE_ROOT} / {FIGURE_STAGE_ROOT}")
    analysis, rows, capture, run_lookup, verified_inputs = _validate_inputs()
    selected_csd = str(analysis["route_a"]["selected_csd_model"])
    if selected_csd not in {"K-A2", "K-A3-C1", "K-A3-C2"}:
        raise ValueError(f"Screen 分析中的选中 CSD 无效：{selected_csd}")
    formal_methods = ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5")
    for method in formal_methods:
        for seed in (2026121101, 2026121102, 2026121103):
            if (method, seed, "") not in run_lookup:
                raise FileNotFoundError(f"缺少正式 A run：{method}/{seed}")
    FIGURE_STAGE_ROOT.mkdir(parents=True, exist_ok=False)
    _configure_style()
    _figure_architecture()
    _figure_decomposition(capture, selected_csd)
    _figure_convergence(run_lookup, selected_csd)
    _figure_by_looks(rows, selected_csd)
    _figure_by_scene(rows, selected_csd)
    _figure_quality_structure(rows, selected_csd)
    _figure_fixed_examples(capture, selected_csd)
    _figure_fixed_error_maps(capture, selected_csd)
    _figure_profiles(capture, selected_csd)
    _figure_noisy_supervision(analysis)
    _figure_reference_sensitivity()
    _figure_cost_accuracy(rows, selected_csd)
    _figure_csd_ablation(selected_csd)
    source_files = [
        EXPERIMENT_ROOT / "screen_access_started.json",
        EXPERIMENT_ROOT / "screen_access_completed.json",
        EXPERIMENT_ROOT / "screen_analysis_completed.json",
        EXPERIMENT_ROOT / "screen_analysis.json",
        EXPERIMENT_ROOT / "model_cost_profile.json",
        EXPERIMENT_ROOT / "diagnostics/noisy_target_theory_mc.json",
        ROOT / "protocols/phase_k/phase_k_protocol_v5.json",
        ROOT / "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json",
        EXPERIMENT_ROOT / "diagnostics/noise_scene_look_aliasing_audit.json",
        ROOT / "scripts/phase_k_figures.py",
        ROOT / "scripts/phase_k_screen_capture.py",
        ROOT / "scripts/phase_k_screen_integrity.py",
        ROOT / "scripts/phase_k_screen_validation.py",
        ROOT / "scripts/phase_k_data.py",
        ROOT / "scripts/phase_k_models.py",
        ROOT / "scripts/phase_k_training.py",
        ROOT / "scripts/phase_k_metrics.py",
        ROOT / "scripts/phase_k_statistics.py",
        ROOT / "scripts/phase_k_theory.py",
        ROOT / "scripts/run_phase_k.py",
    ]
    for method in ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5"):
        for seed in (2026121101, 2026121102, 2026121103):
            run_dir = run_lookup[(method, seed, "")]
            source_files.extend((run_dir / "manifest.json", run_dir / "selection_log.csv"))
    for method in ("K-A1", "K-A2", "K-A3-C1", "K-A3-C2"):
        run_dir = run_lookup[(method, 2026121001, "")]
        source_files.extend((run_dir / "manifest.json", run_dir / "selection_log.csv"))
    input_hashes = dict(verified_inputs)
    input_hashes.update({str(path.relative_to(ROOT)): _sha256(path) for path in source_files})
    figures = sorted(FIGURE_STAGE_ROOT.glob("*.png"))
    manifest = {
        "figure_set_id": "phase-k-figures-v2",
        "screen_access_count": 1,
        "screen_test_or_confirmation_payload_accessed": False,
        "selected_csd_model": selected_csd,
        "figure_count": len(figures),
        "figures": {path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)} for path in figures},
        "inputs": input_hashes,
        "generator_sha256": _sha256(Path(__file__)),
    }
    (FIGURE_STAGE_ROOT / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    if len(figures) != 15:
        raise RuntimeError(f"预期15项科研图件，实际生成{len(figures)}项")
    os.replace(FIGURE_STAGE_ROOT, FIGURE_ROOT)
    print(f"已生成15项白底科研图件：{FIGURE_ROOT.relative_to(ROOT)}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
