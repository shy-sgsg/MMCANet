"""对F5固定screen-evaluation结果运行预登记Optical信息解释分析。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from MMCANetV2.phase_c3a_metrics import sobel_magnitude
from experiments.phase_f_run_provenance import collect_run_provenance

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 20261202
SCREEN_ROLE = "final_screen_evaluation"
FEATURES = (
    "M1基线PSNR_dB",
    "S1_S2时间差_小时",
    "元数据云影覆盖率_百分比",
    "实际Optical有效比例",
    "粗尺度SAR_Optical边缘相关",
    "M1残差绝对值均值",
    "M1残差高频能量比例",
    "M1残差与SAR_LR边缘相关",
    "M1残差与Optical边缘相关",
    "M2误差降低率",
    "M2改进与Optical边缘相关",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _f2_cloud_shadow_metadata_percentage(row: dict) -> float:
    """读取F2冻结清单的元数据覆盖率，不混用F3实际二值掩膜比例。"""
    return float(row["metadata_cloud_shadow_percentage"])


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"拒绝写出空CSV：{path}")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate_f5_input_binding(f5_manifest: dict, input_manifest: Path, input_rows: list[dict], f5_rows: list[dict]) -> str:
    actual_hash = sha256_file(input_manifest)
    if f5_manifest.get("输入清单SHA256") != actual_hash:
        raise ValueError("F6输入manifest SHA256与F5运行记录不一致")
    expected = {row["source_group_id"]: row["sample_id"] for row in input_rows}
    if len(expected) != len(input_rows):
        raise ValueError("F6输入manifest存在重复来源组")
    for condition in ("M1", "M2_matched"):
        rows = [row for row in f5_rows if row["condition"] == condition]
        observed = {row["source_group_id"]: row["sample_id"] for row in rows}
        if len(observed) != len(rows) or observed != expected:
            raise ValueError(f"F5 {condition}指标与F6输入的sample_id或来源组不一致")
    return actual_hash


def stable_quartiles(group_ids: list[str], values: np.ndarray) -> dict[str, int]:
    array = np.asarray(values, dtype=np.float64)
    if len(group_ids) != array.size or array.size < 4 or not np.isfinite(array).all():
        raise ValueError("稳定四分位要求至少4个与组ID一一对应的有限值")
    if len(group_ids) != len(set(group_ids)):
        raise ValueError("四分位输入存在重复来源组")
    order = sorted(range(array.size), key=lambda index: (array[index], group_ids[index]))
    labels = {}
    for rank, index in enumerate(order):
        labels[group_ids[index]] = min(4, rank * 4 // array.size + 1)
    return labels


def edge_correspondence(optical_rgb_lr: np.ndarray, optical_valid_lr: np.ndarray, sar_lr: np.ndarray) -> tuple[float, float]:
    rgb = np.asarray(optical_rgb_lr, dtype=np.float64)
    valid = np.asarray(optical_valid_lr, dtype=np.float64)
    sar = np.asarray(sar_lr, dtype=np.float64)
    if rgb.ndim != 3 or rgb.shape[0] != 3 or valid.shape != (1, *rgb.shape[-2:]):
        raise ValueError("Optical LR必须为[3,H,W]，有效率必须为[1,H,W]")
    if sar.shape != (2, *rgb.shape[-2:]):
        raise ValueError("SAR LR必须为[2,H,W]且网格与Optical一致")
    if not all(np.isfinite(array).all() for array in (rgb, valid, sar)):
        raise ValueError("粗尺度边缘输入含NaN或Inf")
    luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    sar_mean = sar.mean(axis=0)
    optical_edge = sobel_magnitude(luminance)
    sar_edge = sobel_magnitude(sar_mean)
    support = (valid[0] == 1.0)
    support[[0, -1], :] = False
    support[:, [0, -1]] = False
    if int(support.sum()) < 16:
        raise ValueError("粗尺度边缘的完全有效内部像素少于16")
    optical_values = optical_edge[support]
    sar_values = sar_edge[support]
    optical_std = float(optical_values.std())
    sar_std = float(sar_values.std())
    if optical_std <= 1e-12 or sar_std <= 1e-12:
        raise ValueError("粗尺度边缘方差为零")
    correlation = float(np.corrcoef(optical_values, sar_values)[0, 1])
    if not math.isfinite(correlation):
        raise ValueError("粗尺度边缘相关为非有限值")
    return correlation, float(support.mean())


def _pearson_or_none(left: np.ndarray, right: np.ndarray) -> float | None:
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if left.size != right.size or left.size < 16 or left.std() <= 1e-12 or right.std() <= 1e-12:
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if math.isfinite(value) else None


def residual_diagnostics(
    target: np.ndarray,
    m1_prediction: np.ndarray,
    m2_prediction: np.ndarray,
    sar_lr: np.ndarray,
    optical_rgb_lr: np.ndarray,
    valid_hr: np.ndarray,
    optical_valid_lr: np.ndarray,
) -> dict[str, float | None]:
    """报告M1误差分布、频率能量及同网格SAR/Optical残差关联。"""
    target = np.asarray(target, dtype=np.float64)
    m1_prediction = np.asarray(m1_prediction, dtype=np.float64)
    m2_prediction = np.asarray(m2_prediction, dtype=np.float64)
    sar_lr = np.asarray(sar_lr, dtype=np.float64)
    optical_rgb_lr = np.asarray(optical_rgb_lr, dtype=np.float64)
    optical_valid_lr = np.asarray(optical_valid_lr, dtype=np.float64)
    valid = np.asarray(valid_hr, dtype=np.float64)
    if valid.ndim == 3:
        valid = valid[0]
    if target.ndim != 3 or target.shape[0] != 2 or m1_prediction.shape != target.shape or m2_prediction.shape != target.shape:
        raise ValueError("残差分析target与预测必须为相同的[2,H,W]")
    if sar_lr.shape != (2, target.shape[1] // 2, target.shape[2] // 2):
        raise ValueError("残差分析SAR LR尺寸与固定×2任务不一致")
    if optical_rgb_lr.shape != (3, *sar_lr.shape[-2:]) or optical_valid_lr.shape != (1, *sar_lr.shape[-2:]):
        raise ValueError("残差分析Optical LR尺寸或通道错误")
    if valid.shape != target.shape[-2:] or not valid.any():
        raise ValueError("残差分析HR有效掩膜尺寸无效或为空")
    if not all(np.isfinite(array).all() for array in (target, m1_prediction, m2_prediction, sar_lr, optical_rgb_lr, optical_valid_lr, valid)):
        raise ValueError("残差分析输入含NaN或Inf")

    residual_m1 = target - m1_prediction
    residual_m2 = target - m2_prediction
    abs_m1 = np.abs(residual_m1)
    abs_m2 = np.abs(residual_m2)
    m1_values = residual_m1[:, valid > 0.5].reshape(-1)
    m1_abs_values = abs_m1[:, valid > 0.5].reshape(-1)
    m2_values = residual_m2[:, valid > 0.5].reshape(-1)
    m2_abs_values = abs_m2[:, valid > 0.5].reshape(-1)
    m1_mae = float(m1_abs_values.mean())
    m2_mae = float(m2_abs_values.mean())
    m1_mse = float(np.mean(m1_values**2))
    m2_mse = float(np.mean(m2_values**2))

    height, width = residual_m1.shape[-2:]
    fy = np.fft.fftshift(np.fft.fftfreq(height))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(width))[None, :]
    normalized_radius = np.sqrt(fy**2 + fx**2) / math.sqrt(0.5**2 + 0.5**2)
    power = np.abs(np.fft.fftshift(np.fft.fft2(residual_m1, axes=(-2, -1)), axes=(-2, -1))) ** 2
    total_power = float(power.sum())
    if total_power <= 1e-24:
        low_fraction = mid_fraction = high_fraction = 0.0
    else:
        low_fraction = float(power[..., normalized_radius <= 0.10].sum() / total_power)
        mid_fraction = float(power[..., (normalized_radius > 0.10) & (normalized_radius <= 0.40)].sum() / total_power)
        high_fraction = float(power[..., normalized_radius > 0.40].sum() / total_power)

    residual_lr = np.abs(residual_m1).mean(axis=0)[None]
    improvement_lr = (abs_m1 - abs_m2).mean(axis=0)[None]
    from experiments.phase_f_allclear_inputs import average_pool_2x

    residual_lr = average_pool_2x(residual_lr.astype(np.float32))[0].astype(np.float64)
    improvement_lr = average_pool_2x(improvement_lr.astype(np.float32))[0].astype(np.float64)
    optical_luminance = 0.2126 * optical_rgb_lr[0] + 0.7152 * optical_rgb_lr[1] + 0.0722 * optical_rgb_lr[2]
    sar_mean = sar_lr.mean(axis=0)
    optical_edges = sobel_magnitude(optical_luminance)
    sar_edges = sobel_magnitude(sar_mean)
    support = (optical_valid_lr[0] == 1.0)
    support[[0, -1], :] = False
    support[:, [0, -1]] = False
    residual_sar_edge_corr = None
    residual_optical_edge_corr = None
    improvement_optical_edge_corr = None
    if int(support.sum()) >= 16:
        residual_sar_edge_corr = _pearson_or_none(residual_lr[support], sar_edges[support])
        residual_optical_edge_corr = _pearson_or_none(residual_lr[support], optical_edges[support])
        improvement_optical_edge_corr = _pearson_or_none(improvement_lr[support], optical_edges[support])

    bright_errors_m1 = []
    bright_errors_m2 = []
    background_errors_m1 = []
    for channel in range(2):
        valid_target = target[channel][valid > 0.5]
        bright_threshold = float(np.quantile(valid_target, 0.99))
        background_threshold = float(np.quantile(valid_target, 0.50))
        bright = (valid > 0.5) & (target[channel] >= bright_threshold)
        background = (valid > 0.5) & (target[channel] <= background_threshold)
        bright_errors_m1.append(float(abs_m1[channel][bright].mean()))
        bright_errors_m2.append(float(abs_m2[channel][bright].mean()))
        background_errors_m1.append(float(abs_m1[channel][background].mean()))

    return {
        "M1残差带符号均值": float(m1_values.mean()),
        "M1残差标准差": float(m1_values.std()),
        "M1残差绝对值均值": m1_mae,
        "M1残差绝对值95分位": float(np.quantile(m1_abs_values, 0.95)),
        "M1残差低频能量比例": low_fraction,
        "M1残差中频能量比例": mid_fraction,
        "M1残差高频能量比例": high_fraction,
        "M1残差与SAR_LR边缘相关": residual_sar_edge_corr,
        "M1残差与Optical边缘相关": residual_optical_edge_corr,
        "M1亮回波区域残差MAE": float(np.mean(bright_errors_m1)),
        "M2亮回波区域残差MAE": float(np.mean(bright_errors_m2)),
        "M1背景区域残差MAE": float(np.mean(background_errors_m1)),
        "M2相对M1的残差MAE比": float(m2_mae / max(m1_mae, 1e-12)),
        "M2相对M1的残差MSE比": float(m2_mse / max(m1_mse, 1e-12)),
        "M2误差降低率": float(1.0 - m2_mse / max(m1_mse, 1e-12)),
        "M2像素绝对误差正向比例": float(np.mean(abs_m1[:, valid > 0.5] > abs_m2[:, valid > 0.5])),
        "M2改进与Optical边缘相关": improvement_optical_edge_corr,
    }


def spearman_bootstrap(
    x: np.ndarray,
    y: np.ndarray,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size != y.size or x.size < 4 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Spearman bootstrap要求至少4个等长有限向量")
    point = spearmanr(x, y)
    rho = float(point.statistic)
    pvalue = float(point.pvalue)
    if not math.isfinite(rho) or not math.isfinite(pvalue):
        raise ValueError("Spearman相关不可定义；请按预登记规则记录缺失，不得更换特征")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, x.size, size=(iterations, x.size))
    rank_x = rankdata(x[indices], axis=1)
    rank_y = rankdata(y[indices], axis=1)
    rank_x -= rank_x.mean(axis=1, keepdims=True)
    rank_y -= rank_y.mean(axis=1, keepdims=True)
    numerator = np.sum(rank_x * rank_y, axis=1)
    denominator = np.sqrt(np.sum(rank_x**2, axis=1) * np.sum(rank_y**2, axis=1))
    sampled = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
    sampled = sampled[np.isfinite(sampled)]
    if sampled.size < int(iterations * 0.95):
        raise ValueError("超过5%的bootstrap样本相关不可定义")
    lower, upper = np.quantile(sampled, [0.025, 0.975])
    return {
        "有效组数": int(x.size),
        "spearman_rho": rho,
        "p_value_two_sided": pvalue,
        "bootstrap_ci95_lower": float(lower),
        "bootstrap_ci95_upper": float(upper),
        "bootstrap_valid_iterations": int(sampled.size),
        "bootstrap_seed": int(seed),
        "bootstrap_iterations": int(iterations),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select_visualization_groups(feature_rows: list[dict]) -> list[dict]:
    if len(feature_rows) < 3 or len({row["source_group_id"] for row in feature_rows}) != len(feature_rows):
        raise ValueError("定性选样要求至少3个唯一来源组")
    ordered = sorted(
        feature_rows,
        key=lambda row: (float(row["ΔPSNR_Matched-M1_dB"]), row["source_group_id"]),
    )
    highest_value = float(ordered[-1]["ΔPSNR_Matched-M1_dB"])
    highest = min(
        (row for row in ordered if float(row["ΔPSNR_Matched-M1_dB"]) == highest_value),
        key=lambda row: row["source_group_id"],
    )
    return [ordered[0], ordered[len(ordered) // 2], highest]


def generate_visualizations(feature_rows: list[dict], input_rows: list[dict[str, str]], f5_rows: list[dict[str, str]], output_dir: Path) -> list[str]:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not cjk_font.is_file():
        raise FileNotFoundError(f"缺少图表中文字体：{cjk_font}")
    font_manager.fontManager.addfont(str(cjk_font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(cjk_font)).get_name()
    selected = select_visualization_groups(feature_rows)
    input_by_sample = {row["sample_id"]: row for row in input_rows}
    predictions = {
        condition: {row["sample_id"]: row for row in f5_rows if row["condition"] == condition}
        for condition in ("Bicubic", "M0", "M1", "M2_matched", "M2_permuted", "M2_missing")
    }
    figure_paths = []
    for channel, polarization in enumerate(("VV", "VH")):
        figure, axes = plt.subplots(len(selected), 11, figsize=(24, 7.5), squeeze=False)
        for row_index, selected_row in enumerate(selected):
            sample_id = selected_row["sample_id"]
            source = input_by_sample[sample_id]
            optical = np.load(source["optical_rgb_lr_path"], allow_pickle=False)
            sar_lr = np.load(source["sar_lr_path"], allow_pickle=False)
            target = np.load(source["sar_hr_path"], allow_pickle=False)
            names = ("Bicubic", "M0", "M1", "M2_matched", "M2_permuted", "M2_missing")
            output_arrays = {}
            for name in names:
                prediction_row = predictions[name].get(sample_id)
                if prediction_row is None:
                    continue
                output_arrays[name] = np.load(prediction_row["prediction_path"], allow_pickle=False)
            panels = [
                (np.moveaxis(optical, 0, -1), "Optical RGB-LR", "rgb"),
                (sar_lr[channel], "SAR-LR (128×128)", "gray"),
                (target[channel], "SAR目标", "gray"),
                (output_arrays["Bicubic"][channel], "Bicubic", "gray"),
                (output_arrays["M0"][channel] if "M0" in output_arrays else None, "SwinIR M0" if "M0" in output_arrays else "M0未完成", "gray"),
                (output_arrays["M1"][channel], "SAR-only M1", "gray"),
                (output_arrays["M2_matched"][channel], "Matched M2", "gray"),
                (output_arrays["M2_permuted"][channel], "Permuted M2", "gray"),
                (output_arrays["M2_missing"][channel], "Missing M2", "gray"),
                (np.abs(target[channel] - output_arrays["M1"][channel]), "M1绝对误差", "error"),
                (np.abs(target[channel] - output_arrays["M2_matched"][channel]), "M2绝对误差", "error"),
            ]
            for column, (image, title, mode) in enumerate(panels):
                axis = axes[row_index, column]
                axis.set_title(title, fontsize=8)
                axis.axis("off")
                if image is None:
                    axis.set_facecolor("#eeeeee")
                    axis.text(0.5, 0.5, "未完成", ha="center", va="center", transform=axis.transAxes)
                elif mode == "rgb":
                    axis.imshow(np.clip(image, 0.0, 1.0), interpolation="nearest")
                elif mode == "error":
                    axis.imshow(image, cmap="magma", vmin=0.0, vmax=0.25, interpolation="nearest")
                else:
                    axis.imshow(image, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            axes[row_index, 0].set_ylabel(
                f"{sample_id}\n{selected_row['source_group_id']}\nΔPSNR={float(selected_row['ΔPSNR_Matched-M1_dB']):+.3f} dB",
                fontsize=8,
            )
        figure.suptitle(
            f"F6定性样例：{polarization}；按Matched−M1 ΔPSNR选最高/中位/最低组。影像统一[0,1]，误差统一[0,0.25]。",
            fontsize=11,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        path = output_dir / f"定性示例_{polarization}.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        figure_paths.append(str(path))
    return figure_paths


def run_analysis(input_manifest: Path, f5_run_dir: Path, output_dir: Path) -> dict:
    started = time.perf_counter()
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    f5_manifest_path = f5_run_dir / "manifest.json"
    f5_manifest = json.loads(f5_manifest_path.read_text(encoding="utf-8"))
    required_conditions = {
        "M1",
        "M2_matched",
        "M2_permuted",
        "M2_missing",
        "M2_shift_horizontal",
        "M2_shift_vertical",
    }
    if not required_conditions.issubset(set(f5_manifest.get("已完成条件", []))):
        raise ValueError("F6要求F5六个核心固定条件全部完成")
    if f5_manifest.get("test_set_accessed") is not False or f5_manifest.get("test_set_used") is not False:
        raise ValueError("F5运行记录的test隔离标记不满足F6要求")
    if f5_manifest.get("confirmation_payload_accessed") is not False:
        raise ValueError("F5运行记录显示访问confirmation，拒绝进入F6")

    input_rows = [row for row in _read_csv(input_manifest) if row["split"] == "development" and row["development_role"] == SCREEN_ROLE]
    if len(input_rows) != 160 or len({row["source_group_id"] for row in input_rows}) != 160:
        raise ValueError("F6固定输入必须为160个development screen-evaluation来源组")
    f5_rows = _read_csv(f5_run_dir / "逐图指标.csv")
    input_manifest_hash = _validate_f5_input_binding(f5_manifest, input_manifest, input_rows, f5_rows)
    m1_rows = {row["source_group_id"]: row for row in f5_rows if row["condition"] == "M1"}
    matched_rows = {row["source_group_id"]: row for row in f5_rows if row["condition"] == "M2_matched"}
    if set(m1_rows) != {row["source_group_id"] for row in input_rows} or set(matched_rows) != set(m1_rows):
        raise ValueError("F5 M1/Matched指标来源组与F6冻结清单不一致")
    permutation_rows = _read_csv(f5_run_dir / "来源组配对差值.csv")
    delta_pair = {
        row["source_group_id"]: float(row["paired_difference"])
        for row in permutation_rows
        if row["comparison"] == "ΔPair_Matched-Permuted" and row["metric"] == "psnr_db"
    }
    if set(delta_pair) != set(m1_rows):
        raise ValueError("F5 ΔPair逐组统计缺失或来源组不一致")

    feature_rows = []
    for row in input_rows:
        group = row["source_group_id"]
        rgb_path = Path(row["optical_rgb_lr_path"])
        rgb_hash = row["optical_rgb_lr_sha256"]
        valid_path = Path(row["optical_valid_lr_path"])
        valid_hash = row["optical_valid_lr_sha256"]
        sar_path = Path(row["sar_lr_path"])
        sar_hash = row["sar_lr_sha256"]
        target_path = Path(row["sar_hr_path"])
        target_hash = row["sar_hr_sha256"]
        valid_hr_path = Path(row["optical_valid_hr_path"])
        valid_hr_hash = row["optical_valid_hr_sha256"]
        m1_prediction_path = Path(m1_rows[group]["prediction_path"])
        m1_prediction_hash = m1_rows[group]["prediction_sha256"]
        m2_prediction_path = Path(matched_rows[group]["prediction_path"])
        m2_prediction_hash = matched_rows[group]["prediction_sha256"]
        for path, expected_hash in (
            (rgb_path, rgb_hash),
            (valid_path, valid_hash),
            (sar_path, sar_hash),
            (target_path, target_hash),
            (valid_hr_path, valid_hr_hash),
            (m1_prediction_path, m1_prediction_hash),
            (m2_prediction_path, m2_prediction_hash),
        ):
            if not path.is_file() or sha256_file(path) != expected_hash:
                raise ValueError(f"F6固定输入或F5预测缺失、SHA256不匹配：{path}")
        rgb = np.load(rgb_path, allow_pickle=False)
        valid = np.load(valid_path, allow_pickle=False)
        sar = np.load(sar_path, allow_pickle=False)
        target = np.load(target_path, allow_pickle=False)
        valid_hr = np.load(valid_hr_path, allow_pickle=False)
        m1_prediction = np.load(m1_prediction_path, allow_pickle=False)
        m2_prediction = np.load(m2_prediction_path, allow_pickle=False)
        try:
            corr, edge_support = edge_correspondence(rgb, valid, sar)
            edge_corr_error = ""
        except ValueError as error:
            corr, edge_support = None, None
            edge_corr_error = f"{type(error).__name__}: {error}"
        residual = residual_diagnostics(
            target,
            m1_prediction,
            m2_prediction,
            sar,
            rgb,
            valid_hr,
            valid,
        )
        feature_rows.append(
            {
                "sample_id": row["sample_id"],
                "source_group_id": group,
                "ΔPSNR_Matched-M1_dB": float(matched_rows[group]["psnr_db"]) - float(m1_rows[group]["psnr_db"]),
                "ΔPair_Matched-Permuted_dB": delta_pair[group],
                "M1基线PSNR_dB": float(m1_rows[group]["psnr_db"]),
                "S1_S2时间差_小时": float(row["time_gap_hours"]),
                "元数据云影覆盖率_百分比": _f2_cloud_shadow_metadata_percentage(row),
                "实际Optical有效比例": float(valid.mean()),
                "粗尺度SAR_Optical边缘相关": corr,
                "边缘有效像素比例": edge_support,
                "粗尺度边缘相关缺失原因": edge_corr_error,
                **residual,
            }
        )
    if len(feature_rows) != 160:
        raise ValueError("F6未完成全部160个来源组")

    group_ids = [row["source_group_id"] for row in feature_rows]
    response = np.array([row["ΔPSNR_Matched-M1_dB"] for row in feature_rows], dtype=np.float64)
    correlations = {}
    quartile_rows = []
    for feature in FEATURES:
        available = [
            (row["source_group_id"], float(row[feature]), float(row["ΔPSNR_Matched-M1_dB"]))
            for row in feature_rows
            if row.get(feature) is not None and math.isfinite(float(row[feature]))
        ]
        available_groups = [item[0] for item in available]
        feature_values = np.array([item[1] for item in available], dtype=np.float64)
        feature_response = np.array([item[2] for item in available], dtype=np.float64)
        if len(available) < 4 or np.std(feature_values) <= 1e-12 or np.std(feature_response) <= 1e-12:
            correlations[feature] = {
                "状态": "不可计算",
                "有效组数": len(available),
                "原因": "有效样本少于4组或解释变量/ΔPSNR无变异",
            }
            continue
        correlations[feature] = spearman_bootstrap(feature_values, feature_response)
        quartiles = stable_quartiles(available_groups, feature_values)
        for quartile in range(1, 5):
            selected = [
                row for row in feature_rows
                if row["source_group_id"] in quartiles and quartiles[row["source_group_id"]] == quartile
            ]
            quartile_rows.append(
                {
                    "解释变量": feature,
                    "四分位": quartile,
                    "来源组数": len(selected),
                    "变量最小值": min(float(row[feature]) for row in selected),
                    "变量最大值": max(float(row[feature]) for row in selected),
                    "ΔPSNR均值_dB": float(np.mean([row["ΔPSNR_Matched-M1_dB"] for row in selected])),
                    "ΔPSNR中位数_dB": float(np.median([row["ΔPSNR_Matched-M1_dB"] for row in selected])),
                    "ΔPSNR正向组比例": float(np.mean([row["ΔPSNR_Matched-M1_dB"] > 0 for row in selected])),
                    "ΔPair均值_dB": float(np.mean([row["ΔPair_Matched-Permuted_dB"] for row in selected])),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "逐组解释变量.csv", feature_rows)
    write_csv(output_dir / "预登记四分位描述.csv", quartile_rows)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir()
    figure_paths = generate_visualizations(feature_rows, input_rows, f5_rows, figure_dir)
    visualization_selection = [
        {
            "sample_id": row["sample_id"],
            "source_group_id": row["source_group_id"],
            "ΔPSNR_Matched-M1_dB": row["ΔPSNR_Matched-M1_dB"],
        }
        for row in select_visualization_groups(feature_rows)
    ]
    write_json(output_dir / "定性示例选样.json", {"规则": "ΔPSNR最低、中位、最高；同值按source_group_id升序", "样本": visualization_selection})
    residual_summary = {}
    residual_fields = (
        "M1残差带符号均值",
        "M1残差标准差",
        "M1残差绝对值均值",
        "M1残差绝对值95分位",
        "M1残差低频能量比例",
        "M1残差中频能量比例",
        "M1残差高频能量比例",
        "M1残差与SAR_LR边缘相关",
        "M1残差与Optical边缘相关",
        "M1亮回波区域残差MAE",
        "M2亮回波区域残差MAE",
        "M1背景区域残差MAE",
        "M2相对M1的残差MAE比",
        "M2相对M1的残差MSE比",
        "M2误差降低率",
        "M2像素绝对误差正向比例",
        "M2改进与Optical边缘相关",
    )
    for field in residual_fields:
        values = np.array([row[field] for row in feature_rows if row.get(field) is not None], dtype=np.float64)
        residual_summary[field] = {
            "有效组数": int(values.size),
            "均值": float(values.mean()) if values.size else None,
            "中位数": float(np.median(values)) if values.size else None,
            "q05": float(np.quantile(values, 0.05)) if values.size else None,
            "q95": float(np.quantile(values, 0.95)) if values.size else None,
        }
    summary = {
        "标题": "F6 Optical信息与SAR-only残差解释分析",
        "状态": "完成",
        "记录Unix": time.time(),
        "运行代码": collect_run_provenance(Path(__file__)),
        "总耗时秒": time.perf_counter() - started,
        "F5目录": str(f5_run_dir),
        "F5清单SHA256": sha256_file(f5_manifest_path),
        "F5逐图指标SHA256": sha256_file(f5_run_dir / "逐图指标.csv"),
        "F5来源组差值SHA256": sha256_file(f5_run_dir / "来源组配对差值.csv"),
        "F4固定输入清单": str(input_manifest),
        "F4固定输入清单SHA256": input_manifest_hash,
        "来源组数": len(feature_rows),
        "Bootstrap": {"迭代次数": BOOTSTRAP_ITERATIONS, "seed": BOOTSTRAP_SEED, "区间": "双侧95% percentile"},
        "Spearman相关": correlations,
        "残差统计": residual_summary,
        "定性图": figure_paths,
        "定性图选样": visualization_selection,
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "限制": "探索性相关与分层；不作因果结论、不调整F5门槛、不晋级C3-B",
    }
    write_json(output_dir / "分析摘要.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="运行冻结的F6 Optical信息解释分析")
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--f5-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run_analysis(args.input_manifest, args.f5_run_dir, args.output_dir)
    except Exception as error:
        print(f"F6分析失败：{type(error).__name__}: {error}")
        return 2
    print(f"F6分析完成：来源组={result['来源组数']}，解释变量={len(result['Spearman相关'])}个。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
