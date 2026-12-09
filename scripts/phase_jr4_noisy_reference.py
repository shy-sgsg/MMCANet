"""在 S23E015 开发组上运行含噪时序参考下的最小恢复基线。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import phase_j_reference_analysis


PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr4_development_noisy_reference_pilot_v1_20261204.json"
INPUT_ROOT = ROOT / "experiments/phase_j_real_sar_reference_pilot_20261203"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments/phase_jr_noisy_reference_20261204_v1"


def _manifest_command(output_root: str | Path) -> str:
    output_path = Path(output_root)
    rendered = os.path.relpath(output_path, ROOT)
    return "conda run --no-capture-output -n AISAR python -m scripts.phase_jr4_noisy_reference --output-root " + shlex.quote(rendered)


def simulate_paired_reference_bias(*, seed: int, trials: int, pixels: int) -> dict[str, Any]:
    """以固定真值模拟共享含噪参考下配对 MSE 差的偏差。"""
    if trials < 100 or pixels < 16:
        raise ValueError("simulation requires at least 100 trials and 16 pixels")
    rng = np.random.default_rng(int(seed))
    truth = rng.uniform(0.5, 2.0, size=(trials, pixels))
    independent_error = rng.normal(0.0, 0.10, size=(trials, pixels))
    model0_ind = truth + independent_error
    model1_ind = truth + rng.normal(0.05, 0.09, size=(trials, pixels))

    shared_error0 = rng.normal(0.0, 0.10, size=(trials, pixels))
    shared_error1 = rng.normal(0.05, 0.09, size=(trials, pixels))
    shared_noise = rng.normal(0.0, 0.15, size=(trials, pixels))

    correlated_error0 = rng.normal(0.0, 0.10, size=(trials, pixels))
    correlated_latent = rng.normal(size=(trials, pixels))
    correlated_error1 = 0.15 * correlated_latent + rng.normal(0.05, 0.05, size=(trials, pixels))
    correlated_noise = 0.20 * correlated_latent + rng.normal(0.0, 0.06, size=(trials, pixels))

    cases = {
        "independent_unbiased": (model0_ind, model1_ind, rng.normal(0.0, 0.20, size=(trials, pixels))),
        "shared_bias": (truth + shared_error0, truth + shared_error1, shared_noise + 0.30),
        "prediction_error_correlated": (truth + correlated_error0, truth + correlated_error1, correlated_noise),
    }
    results: dict[str, Any] = {}
    for name, (prediction0, prediction1, reference_noise) in cases.items():
        clean = np.mean((prediction1 - truth) ** 2 - (prediction0 - truth) ** 2, axis=1)
        noisy_reference = truth + reference_noise
        observed = np.mean((prediction1 - noisy_reference) ** 2 - (prediction0 - noisy_reference) ** 2, axis=1)
        bias = observed - clean
        results[name] = {
            "clean_paired_mse_delta": float(clean.mean()),
            "noisy_reference_paired_mse_delta": float(observed.mean()),
            "mean_estimation_bias": float(bias.mean()),
            "bias_95_percentile_interval": np.quantile(bias, [0.025, 0.975]).astype(float).tolist(),
            "trial_count": int(trials),
            "pixels_per_trial": int(pixels),
        }
    return {
        "seed": int(seed),
        "trial_count": int(trials),
        "pixels_per_trial": int(pixels),
        "clean_paired_mse_delta": results["independent_unbiased"]["clean_paired_mse_delta"],
        "conditions": results,
    }
ALLOWED_GROUP = "S23E015"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def load_group_members(archive_path: str | Path, group: str, suffixes: Sequence[str]) -> dict[str, np.ndarray]:
    """Load only explicitly requested members from the one allowed development group."""
    if group != ALLOWED_GROUP:
        raise ValueError(f"JR4 只允许读取 {ALLOWED_GROUP} 开发组")
    requested = {str(suffix): f"{group}_{suffix}" for suffix in suffixes}
    with np.load(Path(archive_path), allow_pickle=False) as archive:
        missing = sorted(name for name in requested.values() if name not in archive.files)
        if missing:
            raise KeyError(f"授权开发组 NPZ 缺少成员：{missing}")
        return {suffix: np.array(archive[name], copy=True) for suffix, name in requested.items()}


def area_average_2x(values: np.ndarray) -> np.ndarray:
    """Apply a fixed non-overlapping 2x2 arithmetic mean in the linear domain."""
    image = np.asarray(values, dtype=np.float64)
    if image.ndim not in (2, 3) or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("2x area mean expects [H,W] or [T,H,W] with even spatial dimensions")
    if image.ndim == 2:
        h, w = image.shape
        return image.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3), dtype=np.float64)
    t, h, w = image.shape
    return image.reshape(t, h // 2, 2, w // 2, 2).mean(axis=(2, 4), dtype=np.float64)


def lee7_filter(image: np.ndarray, roi_slices: Sequence[tuple[slice, slice]]) -> tuple[np.ndarray, float]:
    """Apply the frozen 7x7 reflect-boundary Lee filter and per-date noise CV estimate."""
    values = np.asarray(image, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Lee7 requires one finite two-dimensional LR image")
    if not roi_slices:
        raise ValueError("Lee7 noise CV must use the frozen LR ROIs")
    local_mean = ndimage.uniform_filter(values, size=7, mode="reflect")
    local_second = ndimage.uniform_filter(values * values, size=7, mode="reflect")
    local_variance = np.maximum(local_second - local_mean * local_mean, 0.0)
    roi_centers = np.zeros(values.shape, dtype=bool)
    for row_slice, col_slice in roi_slices:
        roi_centers[row_slice, col_slice] = True
    ratios = local_variance[roi_centers] / (local_mean[roi_centers] ** 2 + 1e-12)
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0:
        raise ValueError("冻结 Lee7 ROI 中没有有效 noise CV 样本")
    noise_cv_squared = float(np.median(ratios))
    weight = np.clip(
        (local_variance - noise_cv_squared * local_mean**2) / (local_variance + 1e-12),
        0.0,
        1.0,
    )
    return local_mean + weight * (values - local_mean), noise_cv_squared


def bicubic_upsample(image: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Use PyTorch bicubic interpolation with align_corners=False and no clipping."""
    import torch
    import torch.nn.functional as functional

    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2 or min(output_shape) < 1:
        raise ValueError("bicubic input and output must be two-dimensional spatial arrays")
    tensor = torch.from_numpy(values)[None, None]
    result = functional.interpolate(tensor, size=output_shape, mode="bicubic", align_corners=False)
    return result[0, 0].cpu().numpy().astype(np.float64, copy=False)


def pooled_data_range(
    q_stack: np.ndarray,
    reference_a: np.ndarray,
    reference_b: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    q = np.asarray(q_stack, dtype=np.float64)
    a = np.asarray(reference_a, dtype=np.float64)
    b = np.asarray(reference_b, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool)
    if q.ndim != 3 or a.shape != q.shape[1:] or b.shape != a.shape or mask.shape != a.shape:
        raise ValueError("pooled data range requires [date,H,W] Q and matching references/mask")
    values = np.concatenate((q[:, mask].ravel(), a[mask].ravel(), b[mask].ravel()))
    values = values[np.isfinite(values)]
    if values.size < 100:
        raise ValueError("pooled display/metric range has insufficient valid samples")
    p01, p99 = np.quantile(values, [0.01, 0.99])
    data_range = float(p99 - p01)
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("pooled 1st-to-99th percentile data range is not positive")
    return {"p01": float(p01), "p99": float(p99), "data_range": data_range, "sample_count": int(values.size)}


def masked_pair_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    valid: np.ndarray,
    *,
    data_range: float,
) -> dict[str, float | None]:
    pred = np.asarray(prediction, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(pred) & np.isfinite(ref)
    if pred.ndim != 2 or ref.shape != pred.shape or mask.shape != pred.shape or mask.sum() < 100:
        raise ValueError("masked metrics require matching 2D images and at least 100 valid pixels")
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be finite and positive")
    residual = pred[mask] - ref[mask]
    mse = float(np.mean(residual**2))
    ref_mean = float(np.mean(ref[mask]))
    mu_pred = ndimage.uniform_filter(pred, size=7, mode="reflect")
    mu_ref = ndimage.uniform_filter(ref, size=7, mode="reflect")
    var_pred = np.maximum(ndimage.uniform_filter(pred**2, size=7, mode="reflect") - mu_pred**2, 0.0)
    var_ref = np.maximum(ndimage.uniform_filter(ref**2, size=7, mode="reflect") - mu_ref**2, 0.0)
    covariance = ndimage.uniform_filter(pred * ref, size=7, mode="reflect") - mu_pred * mu_ref
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2.0 * mu_pred * mu_ref + c1) * (2.0 * covariance + c2)) / (
        (mu_pred**2 + mu_ref**2 + c1) * (var_pred + var_ref + c2) + 1e-12
    )
    pred_gy, pred_gx = np.gradient(pred)
    ref_gy, ref_gx = np.gradient(ref)
    gradient_mae = float(np.mean(np.abs(np.hypot(pred_gy[mask], pred_gx[mask]) - np.hypot(ref_gy[mask], ref_gx[mask]))))
    return {
        "mse": mse,
        "psnr_db": None if mse <= 0 else float(10.0 * math.log10(data_range**2 / mse)),
        "ssim": float(np.mean(ssim_map[mask])),
        "relative_mean_bias": None if abs(ref_mean) <= 1e-12 else float((np.mean(pred[mask]) - ref_mean) / ref_mean),
        "gradient_magnitude_mae": gradient_mae,
        "reference_residual_variance": float(np.var(residual, ddof=1)),
    }


def paired_mse_delta(
    prediction_1: np.ndarray,
    prediction_2: np.ndarray,
    reference: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float | int]:
    """Compare two predictions against the same noisy reference and pixels."""
    first = np.asarray(prediction_1, dtype=np.float64)
    second = np.asarray(prediction_2, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(first) & np.isfinite(second) & np.isfinite(ref)
    if first.ndim != 2 or second.shape != first.shape or ref.shape != first.shape or mask.shape != first.shape or mask.sum() < 1:
        raise ValueError("paired MSE delta requires matching 2D arrays and at least one shared valid pixel")
    residual_1 = first[mask] - ref[mask]
    residual_2 = second[mask] - ref[mask]
    sum_difference = float(np.sum(residual_1**2 - residual_2**2, dtype=np.float64))
    count = int(mask.sum())
    return {
        "squared_error_sum_difference": sum_difference,
        "mse_difference": sum_difference / count,
        "pixel_count": count,
    }


def _enl(image: np.ndarray, valid: np.ndarray) -> float | None:
    values = np.asarray(image, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(values) & (values > 0)
    values = values[mask]
    if values.size < 2:
        return None
    variance = float(np.var(values, ddof=1))
    return None if variance <= 0 else float(np.mean(values) ** 2 / variance)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_s23e015_inputs() -> dict[str, Any]:
    protocol = _load_json(PROTOCOL_PATH)
    if protocol["scope"]["group"] != ALLOWED_GROUP or protocol["scope"]["test_set_accessed"] is not False:
        raise ValueError("JR4 协议范围不符合 S23E015 开发组边界")
    q_archive = INPUT_ROOT / protocol["source_contract"]["q_archive"]
    ab_archive = INPUT_ROOT / protocol["source_contract"]["ab_i_archive"]
    ref_archive = INPUT_ROOT / protocol["source_contract"]["reference_products"]
    q_manifest_path = INPUT_ROOT / protocol["source_contract"]["q_ingest_manifest"]
    ab_manifest_path = INPUT_ROOT / protocol["source_contract"]["ab_i_ingest_manifest"]
    qualification_path = INPUT_ROOT / protocol["source_contract"]["reference_qualification"]
    q_manifest, ab_manifest, qualification = map(_load_json, (q_manifest_path, ab_manifest_path, qualification_path))
    q_group = next(row for row in q_manifest["groups"] if row["label"] == ALLOWED_GROUP)
    ab_group = next(row for row in ab_manifest["groups"] if row["label"] == ALLOWED_GROUP)
    qualification_group = next(row for row in qualification["groups"] if row["label"] == ALLOWED_GROUP)
    if qualification_group["pilot_eligible"] is not False or qualification_group["q_stage_status"] != "Q_STAGE_PASS":
        raise ValueError("S23E015 继承资格边界与冻结 JR4 协议不符")
    q_members = load_group_members(q_archive, ALLOWED_GROUP, ("vv", "mask", "member_ids"))
    ab_members = load_group_members(ab_archive, ALLOWED_GROUP, ("vv", "mask", "member_ids", "roles"))
    ref_members = load_group_members(
        ref_archive,
        ALLOWED_GROUP,
        ("R1_A", "R1_B", "stable_mask", "Q_bright_top5_mask", "Q_median"),
    )
    q_values = np.asarray(q_members["vv"])
    q_masks = np.asarray(q_members["mask"])
    q_ids = np.asarray(q_members["member_ids"]).astype(str).tolist()
    expected_q_ids = list(q_group["member_ids"])
    if q_values.shape != (6, 256, 256) or q_masks.shape != q_values.shape or q_ids != expected_q_ids:
        raise ValueError("S23E015 Q 输入形状或冻结 member id 不匹配")
    if [row["date"] for row in q_group["member_records"]] != protocol["data_contract"]["q_dates"]:
        raise ValueError("Q 日期与 JR4 冻结清单不匹配")
    if any(row["role"] != "Q" for row in q_group["member_records"]):
        raise ValueError("Q archive 中存在非 Q 角色成员")
    for index, record in enumerate(q_group["member_records"]):
        if _array_sha256(q_values[index]) != record["vv_sha256"]:
            raise ValueError(f"S23E015 Q VV member 哈希不匹配：index={index}")
        if _array_sha256(q_masks[index]) != record["mask_sha256"]:
            raise ValueError(f"S23E015 Q mask member 哈希不匹配：index={index}")
    if _array_sha256(q_masks) != q_group["mask_stack_sha256"]:
        raise ValueError("S23E015 Q mask stack 哈希不匹配")
    if not np.isfinite(q_values).all() or not np.all(q_masks == 1):
        raise ValueError("JR4 Q development inputs contain invalid pixels outside the frozen mask contract")

    ab_values = np.asarray(ab_members["vv"])
    ab_masks = np.asarray(ab_members["mask"])
    ab_ids = np.asarray(ab_members["member_ids"]).astype(str).tolist()
    ab_roles = np.asarray(ab_members["roles"]).astype(str).tolist()
    ab_records = ab_group["member_records"]
    if ab_values.shape != (18, 256, 256) or ab_masks.shape != ab_values.shape or ab_ids != list(ab_group["member_ids"]):
        raise ValueError("S23E015 A/B/I input shape or frozen member id mismatch")
    if ab_roles != [str(row["role"]) for row in ab_records]:
        raise ValueError("S23E015 role array does not match the acquisition manifest")
    if any(qid in {ab_ids[i] for i, role in enumerate(ab_roles) if role in {"A", "B"}} for qid in q_ids):
        raise ValueError("Q dates overlap the frozen A/B reference dates")
    a_indices = [i for i, role in enumerate(ab_roles) if role == "A"]
    b_indices = [i for i, role in enumerate(ab_roles) if role == "B"]
    if len(a_indices) != 8 or len(b_indices) != 8:
        raise ValueError("JR4 requires exactly eight frozen A and eight frozen B dates")
    for index in (*a_indices, *b_indices):
        if _array_sha256(ab_values[index]) != ab_records[index]["vv_sha256"]:
            raise ValueError(f"S23E015 A/B VV member hash mismatch: index={index}")
    ref_a = np.asarray(ref_members["R1_A"], dtype=np.float64)
    ref_b = np.asarray(ref_members["R1_B"], dtype=np.float64)
    stable_mask = np.asarray(ref_members["stable_mask"], dtype=bool)
    bright_mask = np.asarray(ref_members["Q_bright_top5_mask"], dtype=bool)
    q_median = np.asarray(ref_members["Q_median"], dtype=np.float64)
    if any(array.shape != (256, 256) for array in (ref_a, ref_b, stable_mask, bright_mask, q_median)):
        raise ValueError("冻结参考产品形状不匹配")
    ab_valid = np.all((ab_masks[a_indices + b_indices] == 1) & np.isfinite(ab_values[a_indices + b_indices]), axis=0)
    common_ab = stable_mask & ab_valid
    reconstructed_a = np.divide(
        np.where(common_ab[None, :, :], ab_values[a_indices], 0.0).sum(axis=0, dtype=np.float64),
        len(a_indices), out=np.full((256, 256), np.nan), where=common_ab,
    )
    reconstructed_b = np.divide(
        np.where(common_ab[None, :, :], ab_values[b_indices], 0.0).sum(axis=0, dtype=np.float64),
        len(b_indices), out=np.full((256, 256), np.nan), where=common_ab,
    )
    if not np.allclose(reconstructed_a[common_ab], ref_a[common_ab], rtol=1e-6, atol=1e-7):
        raise ValueError("R1_A 与冻结的八期 A 参考均值不一致")
    if not np.allclose(reconstructed_b[common_ab], ref_b[common_ab], rtol=1e-6, atol=1e-7):
        raise ValueError("R1_B 与冻结的八期 B 参考均值不一致")
    eval_mask = stable_mask & np.all(q_masks == 1, axis=0) & np.isfinite(q_values).all(axis=0) & np.isfinite(ref_a) & np.isfinite(ref_b)
    if eval_mask.sum() < 0.9 * 256 * 256:
        raise ValueError("固定评价 mask 覆盖率低于 90%")
    if int(bright_mask.sum()) == 0 or np.any(bright_mask & ~eval_mask):
        raise ValueError("Q top-5% bright mask 与稳定评价域不匹配")
    input_record = {
        "q_archive_sha256_from_existing_manifest": q_manifest["archive_sha256"],
        "ab_i_archive_sha256_from_existing_manifest": ab_manifest["archive_sha256"],
        "q_ingest_manifest_sha256": _sha256(q_manifest_path),
        "ab_i_ingest_manifest_sha256": _sha256(ab_manifest_path),
        "reference_qualification_sha256": _sha256(qualification_path),
        "reference_products_archive_sha256": _sha256(ref_archive),
        "q_group_member_ids": q_ids,
        "ab_group_role_counts": {role: ab_roles.count(role) for role in sorted(set(ab_roles))},
        "q_valid_fraction": float(eval_mask.sum() / (256 * 256)),
        "q_member_hashes_verified": True,
        "ab_a_b_member_hashes_verified": True,
        "reference_means_reconstructed": True,
        "evaluation_groups_accessed": False,
    }
    return {
        "protocol": protocol,
        "q_values": q_values.astype(np.float64),
        "q_masks": q_masks,
        "q_dates": list(protocol["data_contract"]["q_dates"]),
        "reference_a": ref_a,
        "reference_b": ref_b,
        "stable_mask": stable_mask,
        "evaluation_mask": eval_mask,
        "bright_mask": bright_mask,
        "q_median": q_median,
        "input_record": input_record,
    }


def _fixed_rois(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    return list(protocol["data_contract"]["fixed_rois_hr"])


def _lr_roi_slices(protocol: dict[str, Any]) -> list[tuple[slice, slice]]:
    slices = []
    for roi in _fixed_rois(protocol):
        if any(int(roi[key]) % 2 for key in ("row_off", "col_off", "size")):
            raise ValueError("HR ROI coordinates must map exactly to the fixed 2x LR grid")
        row, col, size = int(roi["row_off"]) // 2, int(roi["col_off"]) // 2, int(roi["size"]) // 2
        slices.append((slice(row, row + size), slice(col, col + size)))
    return slices


def _roi_metrics(
    prediction: np.ndarray,
    reference: np.ndarray,
    stable: np.ndarray,
    protocol: dict[str, Any],
) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for roi in _fixed_rois(protocol):
        row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
        slices = (slice(row, row + size), slice(col, col + size))
        mask = stable[slices] & np.isfinite(prediction[slices]) & np.isfinite(reference[slices])
        mean_ref = float(np.mean(reference[slices][mask])) if mask.any() else float("nan")
        mean_pred = float(np.mean(prediction[slices][mask])) if mask.any() else float("nan")
        result[str(roi["name"])] = {
            "prediction_enl": _enl(prediction[slices], mask),
            "reference_enl": _enl(reference[slices], mask),
            "relative_mean_bias": None if not np.isfinite(mean_ref) or abs(mean_ref) <= 1e-12 else float((mean_pred - mean_ref) / mean_ref),
            "pixel_count": int(mask.sum()),
        }
    return result


def _display_figures(
    data: dict[str, Any],
    predictions: dict[str, list[np.ndarray]],
    data_range: dict[str, float],
    output_root: Path,
) -> dict[str, Any]:
    import matplotlib
    from matplotlib import font_manager

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chinese_font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not chinese_font_path.is_file():
        raise FileNotFoundError(f"未找到用于 JR4 图表的中文字体：{chinese_font_path}")
    font_manager.fontManager.addfont(str(chinese_font_path))
    chinese_font = font_manager.FontProperties(fname=str(chinese_font_path)).get_name()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [chinese_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    valid = data["evaluation_mask"]
    lo, hi = data_range["p01"], data_range["p99"]
    first = 0
    lr = area_average_2x(data["q_values"][first])
    input_panels = [
        ("Q input", data["q_values"][first]),
        ("Bicubic", predictions["bicubic"][first]),
        ("Lee7 + bicubic", predictions["lee7_bicubic"][first]),
        ("R1_A", data["reference_a"]),
        ("R1_B", data["reference_b"]),
    ]
    figure, axes = plt.subplots(1, 5, figsize=(18, 4))
    for axis, (title, image) in zip(axes, input_panels):
        axis.imshow(np.ma.masked_where(~valid, image), cmap="gray", vmin=lo, vmax=hi)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle("S23E015 开发组：统一显示范围（显示拉伸不参与指标）")
    figure.tight_layout()
    figure_path = output_root / "jr4_first_q_date_comparison.png"
    figure.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(figure)

    residuals = []
    for method in ("bicubic", "lee7_bicubic"):
        for reference_name, reference in (("R1_A", data["reference_a"]), ("R1_B", data["reference_b"])):
            residuals.append((f"{method} − {reference_name}", predictions[method][first] - reference))
    pooled = np.concatenate([np.abs(values[valid]) for _, values in residuals])
    residual_limit = float(np.quantile(pooled[np.isfinite(pooled)], 0.99)) if pooled.size else 1.0
    residual_limit = max(residual_limit, 1e-12)
    figure, axes = plt.subplots(2, 2, figsize=(9, 8))
    for axis, (title, residual) in zip(axes.flat, residuals):
        axis.imshow(np.ma.masked_where(~valid, residual), cmap="seismic", vmin=-residual_limit, vmax=residual_limit)
        axis.set_title(title)
        axis.axis("off")
    figure.suptitle("S23E015 开发组：相对含噪参考残差（对称显示范围）")
    figure.tight_layout()
    residual_path = output_root / "jr4_first_q_date_residuals.png"
    figure.savefig(residual_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return {
        "comparison_figure": figure_path.name,
        "residual_figure": residual_path.name,
        "display_range_p01_p99": [lo, hi],
        "residual_symmetric_limit_p99_abs": residual_limit,
        "sample_date": data["q_dates"][first],
        "mask_used_for_display": "frozen S23E015 stable/common-valid mask",
        "metrics_use_display_range": False,
    }


def run_pilot(output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    output_root = Path(output_root)
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite JR4 output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    started_cpu = time.process_time()
    data = load_s23e015_inputs()
    protocol = data["protocol"]
    data_range = pooled_data_range(data["q_values"], data["reference_a"], data["reference_b"], data["evaluation_mask"])
    lr_rois = _lr_roi_slices(protocol)
    predictions: dict[str, list[np.ndarray]] = {"bicubic": [], "lee7_bicubic": []}
    lee_noise_cv: list[float] = []
    rows: list[dict[str, Any]] = []
    nested_metrics: list[dict[str, Any]] = []
    references = {"R1_A": data["reference_a"], "R1_B": data["reference_b"]}
    for date_index, date in enumerate(data["q_dates"]):
        q_image = data["q_values"][date_index]
        lr = area_average_2x(q_image)
        bicubic = bicubic_upsample(lr, tuple(protocol["data_contract"]["output_shape"]))
        lee_lr, noise_cv_squared = lee7_filter(lr, lr_rois)
        lee = bicubic_upsample(lee_lr, tuple(protocol["data_contract"]["output_shape"]))
        lee_noise_cv.append(noise_cv_squared)
        predictions["bicubic"].append(bicubic)
        predictions["lee7_bicubic"].append(lee)
        for method_name, prediction in (("bicubic", bicubic), ("lee7_bicubic", lee)):
            per_reference: dict[str, Any] = {}
            for reference_name, reference in references.items():
                metrics = masked_pair_metrics(prediction, reference, data["evaluation_mask"], data_range=data_range["data_range"])
                roi = _roi_metrics(prediction, reference, data["stable_mask"], protocol)
                edge = phase_j_reference_analysis.edge_difference(data["q_median"], prediction, reference, data["evaluation_mask"])
                bright_values = data["bright_mask"] & data["evaluation_mask"]
                reference_integral = float(np.sum(reference[bright_values], dtype=np.float64))
                prediction_integral = float(np.sum(prediction[bright_values], dtype=np.float64))
                bright_difference = None if abs(reference_integral) <= 1e-12 else (prediction_integral - reference_integral) / reference_integral
                row = {
                    "date_index": date_index,
                    "date": date,
                    "method": method_name,
                    "reference": reference_name,
                    **metrics,
                    "bright_structure_signed_relative_integral_difference": bright_difference,
                    "bright_structure_pixel_count": int(bright_values.sum()),
                    "lee_noise_cv_squared": noise_cv_squared if method_name == "lee7_bicubic" else None,
                    "roi_metrics_json": json.dumps(roi, ensure_ascii=False, sort_keys=True, allow_nan=False),
                    "edge_metrics_json": json.dumps(edge, ensure_ascii=False, sort_keys=True, allow_nan=False),
                }
                rows.append(row)
                per_reference[reference_name] = {
                    **metrics,
                    "roi_metrics": roi,
                    "edge_metrics": edge,
                    "bright_structure_signed_relative_integral_difference": bright_difference,
                }
            nested_metrics.append({"date_index": date_index, "date": date, "method": method_name, "references": per_reference})

    figure_record = _display_figures(data, predictions, data_range, output_root)
    csv_path = output_root / "jr4_per_image_metrics.csv"
    paired_csv_path = output_root / "jr4_paired_mse_differences.csv"
    json_path = output_root / "jr4_pilot_summary.json"
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    paired_rows: list[dict[str, Any]] = []
    paired_summary: dict[str, Any] = {}
    for reference_name, reference in references.items():
        reference_deltas = []
        for date_index, date in enumerate(data["q_dates"]):
            delta = paired_mse_delta(
                predictions["bicubic"][date_index],
                predictions["lee7_bicubic"][date_index],
                reference,
                data["evaluation_mask"],
            )
            paired_row = {
                "date_index": date_index,
                "date": date,
                "reference": reference_name,
                "method_1": "bicubic",
                "method_2": "lee7_bicubic",
                **delta,
                "interpretation": "负值表示 Lee7+bicubic 对同一参考的平方误差较低",
            }
            paired_rows.append(paired_row)
            reference_deltas.append(float(delta["mse_difference"]))
        paired_summary[reference_name] = {
            "mse_difference_mean": float(np.mean(reference_deltas)),
            "mse_difference_std": float(np.std(reference_deltas, ddof=1)),
            "n_q_dates": len(reference_deltas),
            "scope": "同一 S23E015 组内六个日期的描述统计，不是独立场景推断",
        }
    with paired_csv_path.open("x", newline="", encoding="utf-8") as stream:
        fields = list(paired_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(paired_rows)
    by_method: dict[str, Any] = {}
    for method_name in predictions:
        by_method[method_name] = {}
        for reference_name in references:
            selected = [row for row in rows if row["method"] == method_name and row["reference"] == reference_name]
            metric_names = ("mse", "psnr_db", "ssim", "relative_mean_bias", "gradient_magnitude_mae", "reference_residual_variance", "bright_structure_signed_relative_integral_difference")
            by_method[method_name][reference_name] = {
                name: {
                    "mean": float(np.mean([float(row[name]) for row in selected if row[name] is not None])),
                    "std": float(np.std([float(row[name]) for row in selected if row[name] is not None], ddof=1)),
                    "n_q_dates": sum(row[name] is not None for row in selected),
                    "scope": "six dates from one development group; descriptive only",
                }
                for name in metric_names
            }
            for measure in ("edge_metrics_json", "roi_metrics_json"):
                if measure == "edge_metrics_json":
                    by_method[method_name][reference_name]["edge_differences_by_q_date"] = [json.loads(row[measure]) for row in selected]
                else:
                    by_method[method_name][reference_name]["fixed_roi_metrics_by_q_date"] = [json.loads(row[measure]) for row in selected]
    elapsed = time.perf_counter() - started
    elapsed_cpu = time.process_time() - started_cpu
    summary = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "group": ALLOWED_GROUP,
        "result_type": "single-group development description",
        "inherited_reference_status": "FAIL",
        "inherited_pilot_eligible": False,
        "formal_j4_status_changed": False,
        "clean_reference_claim": False,
        "independent_generalization_claim": False,
        "input_record": data["input_record"],
        "q_dates": data["q_dates"],
        "evaluation_mask_pixels": int(data["evaluation_mask"].sum()),
        "evaluation_mask_fraction": float(data["evaluation_mask"].mean()),
        "pooled_psnr_ssim_range": data_range,
        "metric_definitions": {
            "mse_psnr_ssim": "pixel averages over the fixed stable/common-valid mask; PSNR uses the pooled Q/R1_A/R1_B p1-to-p99 range; SSIM uses a 7x7 uniform-window map and the same mask.",
            "gradient_magnitude_mae": "mean absolute difference of first-order np.gradient magnitudes over the fixed mask.",
            "reference_residual_variance": "sample variance (ddof=1) of prediction minus the selected noisy reference over the fixed mask.",
            "enl": "mean squared divided by sample variance over each frozen 32x32 homogeneous ROI.",
            "bright_structure": "signed relative integral difference over the frozen Q top-5% bright mask.",
            "edge": "phase_j_reference_analysis.edge_difference at Q-median-selected edge locations.",
        },
        "lee7_noise_cv_squared_by_q_date": lee_noise_cv,
        "per_image_metrics": nested_metrics,
        "summary_by_method_and_reference": by_method,
        "paired_mse_difference_bicubic_minus_lee7_by_reference": paired_summary,
        "figures": figure_record,
        "runtime_seconds": elapsed,
        "runtime_cpu_seconds": elapsed_cpu,
        "access": {
            "groups_read": [ALLOWED_GROUP],
            "q_npz_members_read": protocol["source_contract"]["q_npz_members_read"],
            "ab_i_npz_members_read": protocol["source_contract"]["ab_i_npz_member_read"],
            "reference_product_members_read": protocol["source_contract"]["reference_product_members_read"],
            "evaluation_groups_accessed": False,
            "historical_confirmation_payload_accessed": False,
            "test_set_accessed": False,
            "test_set_used": False,
        },
    }
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    output_files = (csv_path, paired_csv_path, json_path, output_root / figure_record["comparison_figure"], output_root / figure_record["residual_figure"])
    manifest = {
        "schema_version": "1.0",
        "run_id": "JR4-DEVELOPMENT-NOISY-REFERENCE-PILOT-V1",
        "status": "COMPLETE",
        "started_and_completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "command": _manifest_command(output_root),
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(PROTOCOL_PATH),
        "source_sha256": {
            "scripts/phase_jr4_noisy_reference.py": _sha256(Path(__file__)),
            "scripts/phase_j_reference_analysis.py": _sha256(SCRIPT_DIR / "phase_j_reference_analysis.py"),
        },
        "input_record": data["input_record"],
        "output_files": {path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size} for path in output_files},
        "runtime_seconds": elapsed,
        "runtime_cpu_seconds": elapsed_cpu,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_groups_accessed": False,
        "historical_confirmation_payload_accessed": False,
    }
    (output_root / "jr4_run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 S23E015 的含噪参考开发性恢复基线")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    args = parser.parse_args(argv)
    summary = run_pilot(args.output_root)
    print(json.dumps({"group": summary["group"], "q_dates": len(summary["q_dates"]), "methods": list(summary["summary_by_method_and_reference"]), "runtime_seconds": summary["runtime_seconds"], "runtime_cpu_seconds": summary["runtime_cpu_seconds"], "mask_fraction": summary["evaluation_mask_fraction"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
