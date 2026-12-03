"""冻结 Q 门槛后的独立 A/B 参考统计与资格审查。"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage, optimize

from phase_j_q_analysis import estimate_translation


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _seed(*parts: Any) -> int:
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def enl(values: np.ndarray, valid: np.ndarray | None = None) -> float:
    x = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(x) & (x > 0)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool)
    x = x[mask]
    if x.size < 2:
        return float("nan")
    variance = float(x.var(ddof=1))
    return float(x.mean() ** 2 / variance) if variance > 0 else float("inf")


def stable_mask_from_q(group_result: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for tile in group_result.get("stable_tiles", []):
        if tile.get("status") != "PASS":
            continue
        row, col, size = int(tile["row_off"]), int(tile["col_off"]), int(tile["size"])
        if row < 0 or col < 0 or row + size > shape[0] or col + size > shape[1]:
            raise ValueError("Q stable tile lies outside the frozen window")
        mask[row : row + size, col : col + size] = True
    return mask


def reference_coverage_gates(
    a: np.ndarray,
    b: np.ndarray,
    a_mask: np.ndarray,
    b_mask: np.ndarray,
    stable_valid: np.ndarray,
    rois: list[dict[str, Any]],
    *,
    per_member_min: float,
    common_min: float,
) -> dict[str, Any]:
    """Measure per-member ROI and joint A/B coverage on the frozen Q support."""
    a_values, b_values = np.asarray(a), np.asarray(b)
    am, bm = np.asarray(a_mask), np.asarray(b_mask)
    support = np.asarray(stable_valid, dtype=bool)
    if a_values.ndim != 3 or b_values.ndim != 3 or a_values.shape != am.shape or b_values.shape != bm.shape:
        raise ValueError("A/B coverage requires matching [date, height, width] values and masks")
    if a_values.shape[1:] != b_values.shape[1:] or support.shape != a_values.shape[1:]:
        raise ValueError("A/B coverage support shape differs from member windows")
    if not 0 <= per_member_min <= 1 or not 0 <= common_min <= 1:
        raise ValueError("coverage thresholds must lie in [0, 1]")

    valid_a = (am == 1) & np.isfinite(a_values)
    valid_b = (bm == 1) & np.isfinite(b_values)
    fractions: list[dict[str, Any]] = []
    for role, stack, valid_stack in (("A", a_values, valid_a), ("B", b_values, valid_b)):
        for member_index, _ in enumerate(stack):
            for roi in rois:
                row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
                if row < 0 or col < 0 or size <= 0 or row + size > support.shape[0] or col + size > support.shape[1]:
                    raise ValueError("frozen ROI lies outside the A/B window")
                roi_valid = valid_stack[member_index, row:row + size, col:col + size]
                fractions.append({
                    "role": role,
                    "member_index": member_index,
                    "intensity_level": roi.get("intensity_level"),
                    "valid_fraction": float(roi_valid.mean()),
                })
    minimum_observed = min((row["valid_fraction"] for row in fractions), default=0.0)
    member_gate = {
        "required_min": float(per_member_min),
        "minimum_observed": float(minimum_observed),
        "per_member_roi_fractions": fractions,
        "pass": bool(fractions and minimum_observed >= per_member_min),
    }

    common = np.all(valid_a, axis=0) & np.all(valid_b, axis=0)
    denominator = int(support.sum())
    common_fraction = float((common & support).sum() / denominator) if denominator else 0.0
    common_gate = {
        "required_min": float(common_min),
        "observed": common_fraction,
        "denominator": "Q frozen stable and common-valid support",
        "support_pixels": denominator,
        "pass": bool(denominator > 0 and common_fraction >= common_min),
    }
    return {"common_mask": common & support, "per_member_valid_roi_fraction": member_gate, "common_valid_fraction": common_gate}


def _block_sums(values: np.ndarray, valid: np.ndarray, block: int = 8) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(values, dtype=np.float64)
    m = np.asarray(valid, dtype=bool) & np.isfinite(x)
    if x.ndim != 2 or x.shape != m.shape or x.shape[0] % block or x.shape[1] % block:
        raise ValueError("values/mask must be matching 2D arrays divisible by block size")
    rows, cols = x.shape[0] // block, x.shape[1] // block
    xv = np.where(m, x, 0.0).reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(rows * cols, block * block)
    mv = m.reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(rows * cols, block * block)
    return (xv.sum(axis=1), np.square(xv).sum(axis=1), int(mv.sum(axis=1).min()))


def _enl_from_sums(total: np.ndarray, total_sq: np.ndarray, count: int | np.ndarray) -> np.ndarray:
    mean = total / count
    variance = np.maximum((total_sq - np.square(total) / count) / np.maximum(np.asarray(count) - 1, 1), 0.0)
    return np.divide(np.square(mean), variance, out=np.full_like(mean, np.nan), where=variance > 0)


def bootstrap_enl_gain(
    members: np.ndarray,
    valid: np.ndarray,
    *,
    seed: int,
    block: int = 8,
    replicates: int = 2000,
) -> dict[str, Any]:
    x = np.asarray(members, dtype=np.float64)
    m = np.asarray(valid, dtype=bool)
    if x.ndim != 3 or x.shape[1:] != m.shape or x.shape[1] % block or x.shape[2] % block:
        raise ValueError("member stack/valid mask dimensions are incompatible")
    m &= np.all(np.isfinite(x), axis=0)
    if int(m.sum()) < 2:
        raise ValueError("bootstrap ROI has fewer than two common-valid pixels")
    count, height, width = x.shape
    rows, cols = height // block, width // block
    n_blocks = rows * cols
    block_values = np.where(m[None, :, :], x, 0.0).reshape(count, rows, block, cols, block).transpose(0, 1, 3, 2, 4).reshape(count, n_blocks, block * block)
    block_valid = m.reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(n_blocks, block * block)
    block_counts = block_valid.sum(axis=1)
    nonempty = block_counts > 0
    member_sum = block_values.sum(axis=2)[:, nonempty]
    member_sq = np.square(block_values).sum(axis=2)[:, nonempty]
    block_counts = block_counts[nonempty]
    ref = np.divide(np.where(m[None, :, :], x, 0.0).sum(axis=0), count, out=np.zeros((height, width), dtype=np.float64), where=m)
    ref_blocks = ref.reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(n_blocks, block * block)[nonempty]
    ref_sum, ref_sq = ref_blocks.sum(axis=1), np.square(ref_blocks).sum(axis=1)
    pixels = int(m.sum())
    member_enl = _enl_from_sums(member_sum.sum(axis=1), member_sq.sum(axis=1), pixels)
    ref_enl = float(enl(ref, m))
    point = float(ref_enl / np.nanmean(member_enl))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, block_counts.size, size=(replicates, block_counts.size))
    sampled_member_sum = member_sum[:, sampled].sum(axis=2)
    sampled_member_sq = member_sq[:, sampled].sum(axis=2)
    sampled_ref_sum = ref_sum[sampled].sum(axis=1)
    sampled_ref_sq = ref_sq[sampled].sum(axis=1)
    sampled_pixels = block_counts[sampled].sum(axis=1)
    sampled_member_enl = _enl_from_sums(sampled_member_sum, sampled_member_sq, sampled_pixels[None, :])
    sampled_ref_enl = _enl_from_sums(sampled_ref_sum, sampled_ref_sq, sampled_pixels)
    gain = sampled_ref_enl / np.nanmean(sampled_member_enl, axis=0)
    finite = gain[np.isfinite(gain)]
    if finite.size < int(0.95 * replicates):
        interval: list[float] | None = None
    else:
        interval = [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))]
    return {
        "member_count": int(count),
        "mean_single_member_enl": float(np.nanmean(member_enl)),
        "reference_enl": ref_enl,
        "enl_gain": point,
        "enl_gain_ci95": interval,
        "bootstrap_replicates": int(replicates),
        "spatial_blocks": int(block_counts.size),
        "valid_pixel_fraction": float(m.mean()),
    }


def bootstrap_relative_difference(
    a: np.ndarray,
    b: np.ndarray,
    valid: np.ndarray,
    *,
    seed: int,
    block: int = 8,
    replicates: int = 2000,
) -> dict[str, Any]:
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(xa) & np.isfinite(xb)
    sa, _, _ = _block_sums(xa, mask, block)
    sb, _, _ = _block_sums(xb, mask, block)
    valid_per_block = mask.reshape(mask.shape[0] // block, block, mask.shape[1] // block, block).transpose(0, 2, 1, 3).reshape(-1, block * block).sum(axis=1)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, sa.size, size=(replicates, sa.size))
    sum_a, sum_b = sa[sampled].sum(axis=1), sb[sampled].sum(axis=1)
    count = valid_per_block[sampled].sum(axis=1)
    mean_a, mean_b = sum_a / count, sum_b / count
    denominator = (mean_a + mean_b) / 2.0
    relative = np.divide(mean_a - mean_b, denominator, out=np.full_like(denominator, np.nan), where=denominator > 0)
    point_a, point_b = float(xa[mask].mean()), float(xb[mask].mean())
    point = (point_a - point_b) / ((point_a + point_b) / 2.0)
    finite = relative[np.isfinite(relative)]
    interval = [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))] if finite.size >= 0.95 * replicates else None
    return {"relative_difference": float(point), "ci95": interval, "bootstrap_replicates": int(replicates), "spatial_blocks": int(sa.size)}


def _date_days(dates: list[str]) -> np.ndarray:
    parsed = np.asarray([np.datetime64(value.replace("Z", ""), "ns") for value in dates])
    return ((parsed - parsed.min()) / np.timedelta64(1, "D")).astype(np.float64)


def _member_date(member: dict[str, Any]) -> str:
    value = member.get("datetime", member.get("date"))
    if not isinstance(value, str) or not value:
        raise ValueError("frozen member is missing its acquisition date")
    return value


def q_exponential_weights(q: np.ndarray, q_valid: np.ndarray, q_dates: list[str], role_dates: list[str]) -> dict[str, Any]:
    values = np.asarray(q, dtype=np.float64)
    valid_input = np.asarray(q_valid, dtype=bool)
    if valid_input.ndim == 3:
        valid_input = np.all(valid_input, axis=0)
    valid = valid_input & np.all(np.isfinite(values), axis=0)
    if values.ndim != 3 or values.shape[0] != len(q_dates) or valid.sum() < 1024:
        return {"status": "UNAVAILABLE", "reason": "Q 时间协方差的有效样本不足"}
    mean = np.mean(values[:, valid], axis=0)
    good = mean > 0
    if good.sum() < 1024:
        return {"status": "UNAVAILABLE", "reason": "Q 稳定区正强度像元不足"}
    residual = values[:, valid][:, good] / mean[good][None, :] - 1.0
    covariance = np.cov(residual, rowvar=True, ddof=1)
    diagonal = np.sqrt(np.maximum(np.diag(covariance), 1e-15))
    empirical = covariance / diagonal[:, None] / diagonal[None, :]
    dates = _date_days(q_dates)
    delta = np.abs(dates[:, None] - dates[None, :])
    upper = np.triu_indices(len(dates), 1)
    empirical_pairs = empirical[upper]
    delta_pairs = delta[upper]
    if float(np.mean(empirical_pairs)) <= 0:
        return {"status": "UNAVAILABLE", "reason": "Q 残差没有正的平均时序相关，指数相关权重不适用", "empirical_pair_correlation_mean": float(np.mean(empirical_pairs))}
    tau_grid = np.geomspace(1.0, 10000.0, 4096)
    model_grid = np.exp(-delta_pairs[None, :] / tau_grid[:, None])
    losses = np.mean(np.square(model_grid - empirical_pairs[None, :]), axis=1)
    best_index = int(np.argmin(losses))
    tau = float(tau_grid[best_index])
    fitted_pairs = model_grid[best_index]
    baseline = float(np.mean(np.square(empirical_pairs - np.mean(empirical_pairs))))
    fit_r2 = float(1.0 - losses[best_index] / baseline) if baseline > 1e-15 else float("nan")
    if not np.isfinite(fit_r2) or fit_r2 < 0:
        return {"status": "UNAVAILABLE", "reason": "指数时间协方差对 Q 经验相关的拟合不优于常数相关模型", "tau_days": tau, "fit_r_squared": fit_r2}

    def weights_for(days: np.ndarray) -> tuple[np.ndarray | None, float]:
        d = np.abs(days[:, None] - days[None, :])
        sigma = np.exp(-d / tau)
        condition = float(np.linalg.cond(sigma))
        if not np.isfinite(condition) or condition > 1e10:
            return None, condition
        objective = lambda w: float(w @ sigma @ w)
        result = optimize.minimize(
            objective,
            np.full(len(days), 1.0 / len(days)),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(days),
            constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
            options={"ftol": 1e-12, "maxiter": 1000},
        )
        if not result.success or np.any(result.x < -1e-8) or not np.isclose(result.x.sum(), 1.0, atol=1e-7):
            return None, condition
        return np.maximum(result.x, 0.0) / np.maximum(result.x, 0.0).sum(), condition

    role_weights, role_condition = weights_for(_date_days(role_dates))
    if role_weights is None:
        return {"status": "UNAVAILABLE", "reason": "按 A/B 日期构造的协方差病态或 GLS 优化失败", "tau_days": tau, "fit_r_squared": fit_r2, "condition_number": role_condition}
    return {
        "status": "AVAILABLE",
        "tau_days": tau,
        "fit_r_squared": fit_r2,
        "empirical_pair_correlation_mean": float(np.mean(empirical_pairs)),
        "empirical_pair_correlation_rmse": float(np.sqrt(losses[best_index])),
        "weights": role_weights.tolist(),
        "condition_number": role_condition,
    }


def _edge_center_width(image: np.ndarray, row: float, col: float, normal: tuple[float, float]) -> tuple[float, float] | None:
    distance = np.arange(-5.0, 5.0001, 0.25)
    coords = np.vstack((row + normal[0] * distance, col + normal[1] * distance))
    smooth = ndimage.gaussian_filter(np.log1p(np.maximum(image.astype(np.float64), 0.0)), sigma=1.0, mode="nearest")
    profile = ndimage.map_coordinates(smooth, coords, order=1, mode="nearest")
    derivative = np.abs(np.gradient(profile, distance))
    search = np.flatnonzero(np.abs(distance) <= 3.0)
    peak = int(search[np.argmax(derivative[search])])
    half = derivative[peak] / 2.0
    left = peak
    while left > 0 and derivative[left - 1] >= half:
        left -= 1
    right = peak
    while right + 1 < derivative.size and derivative[right + 1] >= half:
        right += 1
    if left == 0 or right == derivative.size - 1 or derivative[peak] <= 1e-10:
        return None
    return float(distance[peak]), float(distance[right] - distance[left])


def edge_difference(q_median: np.ndarray, a: np.ndarray, b: np.ndarray, stable_valid: np.ndarray) -> dict[str, Any]:
    q = np.log1p(np.maximum(q_median.astype(np.float64), 0.0))
    smooth = ndimage.gaussian_filter(q, sigma=1.0, mode="nearest")
    gy, gx = np.gradient(smooth)
    magnitude = np.hypot(gy, gx)
    pool = magnitude[np.asarray(stable_valid, dtype=bool) & np.isfinite(magnitude)]
    if pool.size < 100:
        return {"status": "UNCERTAIN", "reason": "Q 稳定区有效梯度不足", "edge_count": 0}
    threshold = float(np.quantile(pool, 0.99))
    maxima = (magnitude >= threshold) & (magnitude == ndimage.maximum_filter(magnitude, size=3, mode="nearest")) & stable_valid
    coords = np.argwhere(maxima)
    coords = sorted(coords.tolist(), key=lambda rc: (-magnitude[rc[0], rc[1]], rc[0], rc[1]))
    selected: list[tuple[int, int]] = []
    margin = 7
    for row, col in coords:
        if row < margin or col < margin or row >= q.shape[0] - margin or col >= q.shape[1] - margin:
            continue
        if all((row - rr) ** 2 + (col - cc) ** 2 >= 64 for rr, cc in selected):
            selected.append((row, col))
        if len(selected) == 128:
            break
    position_delta, width_delta = [], []
    for row, col in selected:
        norm = float(magnitude[row, col])
        if norm <= 1e-12:
            continue
        normal = (float(gy[row, col] / norm), float(gx[row, col] / norm))
        edge_a = _edge_center_width(a, row, col, normal)
        edge_b = _edge_center_width(b, row, col, normal)
        if edge_a is None or edge_b is None:
            continue
        position_delta.append(abs(edge_a[0] - edge_b[0]))
        width_delta.append(abs(edge_a[1] - edge_b[1]))
    if not position_delta:
        return {"status": "UNCERTAIN", "reason": "Q 选择的边缘上没有足够可测的 A/B 梯度剖面", "q_edge_count": len(selected), "edge_count": 0}
    return {
        "status": "MEASURED",
        "q_edge_count": int(len(selected)),
        "edge_count": int(len(position_delta)),
        "position_difference_p95_pixels": float(np.quantile(position_delta, 0.95)),
        "width_difference_p95_pixels": float(np.quantile(width_delta, 0.95)),
    }


def _select_indices(total: int, requested: int) -> np.ndarray | None:
    if requested > total:
        return None
    indices = np.rint(np.linspace(0, total - 1, requested)).astype(int)
    if np.unique(indices).size != requested:
        return None
    return indices


def render_reference_figure(
    *, products_path: str | Path, q_analysis_path: str | Path, output_path: str | Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.patches import Rectangle

    products_path, q_analysis_path, output_path = Path(products_path), Path(q_analysis_path), Path(output_path)
    group = json.loads(q_analysis_path.read_text(encoding="utf-8"))["groups"]
    group = next(row for row in group if row["label"] == "S23E015")
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite {output_path}")
    try:
        font_manager.findfont("Noto Sans CJK JP", fallback_to_default=False)
        matplotlib.rcParams["font.family"] = "Noto Sans CJK JP"
    except Exception:
        try:
            font_manager.findfont("WenQuanYi Zen Hei", fallback_to_default=False)
            matplotlib.rcParams["font.family"] = "WenQuanYi Zen Hei"
        except Exception:
            pass
    with np.load(products_path, allow_pickle=False) as archive:
        q = np.asarray(archive["S23E015_Q_median"], dtype=np.float64)
        ra = np.asarray(archive["S23E015_R1_A"], dtype=np.float64)
        rb = np.asarray(archive["S23E015_R1_B"], dtype=np.float64)
        difference = np.asarray(archive["S23E015_R_A_minus_R_B"], dtype=np.float64)
        stable = np.asarray(archive["S23E015_stable_mask"], dtype=bool)
    pooled = np.concatenate([x[np.isfinite(x) & stable] for x in (q, ra, rb)])
    vmin, vmax = np.quantile(pooled, [0.01, 0.99])
    diff_lim = float(np.quantile(np.abs(difference[np.isfinite(difference) & stable]), 0.99))
    diff_lim = max(diff_lim, 1e-6)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    panels = [(q, "Q 六期中位图", "viridis", vmin, vmax), (ra, "A 组八期参考", "viridis", vmin, vmax), (rb, "B 组八期参考", "viridis", vmin, vmax), (difference, "R_A − R_B（线性强度）", "coolwarm", -diff_lim, diff_lim)]
    for ax, (data, title, cmap, lo, hi) in zip(axes.flat, panels):
        im = ax.imshow(np.where(stable, data, np.nan), cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(title)
        ax.set_xlabel("列像元")
        ax.set_ylabel("行像元")
        ax.set_aspect("equal")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for roi in group.get("rois", []):
            ax.add_patch(Rectangle((roi["col_off"], roi["row_off"]), roi["size"], roi["size"], fill=False, linewidth=1.5, edgecolor={"low": "cyan", "mid": "yellow", "high": "magenta"}[roi["intensity_level"]]))
    fig.suptitle("S23E015 开发组：独立 RTC 时序参考（统一线性显示范围）")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def analyze_reference_group(
    *,
    label: str,
    role: str,
    q: np.ndarray,
    q_mask: np.ndarray,
    q_dates: list[str],
    q_result: dict[str, Any],
    a: np.ndarray,
    b: np.ndarray,
    a_mask: np.ndarray,
    b_mask: np.ndarray,
    a_dates: list[str],
    b_dates: list[str],
    member_counts: list[int] = [4, 8, 11],
    replicates: int = 2000,
    qualification_thresholds: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    stable = stable_mask_from_q(q_result, q.shape[1:])
    q_valid = (q_mask == 1) & np.isfinite(q) & (q > 0)
    q_common = np.all(q_valid, axis=0)
    stable_valid = stable & q_common
    if a.shape[0] != len(a_dates) or b.shape[0] != len(b_dates) or a.shape[1:] != q.shape[1:] or b.shape[1:] != q.shape[1:]:
        raise ValueError("frozen member dates and Q/A/B array shapes do not match")
    thresholds = qualification_thresholds or {"per_member_valid_roi_fraction_min": 0.95, "common_valid_fraction_min": 0.90}
    coverage = reference_coverage_gates(
        a, b, a_mask, b_mask, stable_valid, q_result.get("rois", []),
        per_member_min=float(thresholds["per_member_valid_roi_fraction_min"]),
        common_min=float(thresholds["common_valid_fraction_min"]),
    )
    common_ab = coverage["common_mask"]
    q_median = np.nanmedian(np.where(q_valid, q, np.nan), axis=0)
    ra = np.divide(np.where(common_ab, a, 0.0).sum(axis=0, dtype=np.float64), len(a), out=np.full(q.shape[1:], np.nan), where=common_ab)
    rb = np.divide(np.where(common_ab, b, 0.0).sum(axis=0, dtype=np.float64), len(b), out=np.full(q.shape[1:], np.nan), where=common_ab)
    r0_valid = np.all((a_mask == 1) & (b_mask == 1) & np.isfinite(a) & np.isfinite(b), axis=0)
    r0a = np.divide(np.where(r0_valid, a, 0.0).sum(axis=0, dtype=np.float64), len(a), out=np.full(q.shape[1:], np.nan), where=r0_valid)
    r0b = np.divide(np.where(r0_valid, b, 0.0).sum(axis=0, dtype=np.float64), len(b), out=np.full(q.shape[1:], np.nan), where=r0_valid)
    stable_coverage = float(stable_valid.sum() / max(q_common.sum(), 1))

    from phase_j_q_analysis import estimate_translation as _estimate_translation

    q_ref = q_median
    registration = {}
    for name, stack, mask_stack in (("A", a, a_mask), ("B", b, b_mask)):
        shifts = []
        for image, mask in zip(stack, mask_stack):
            try:
                dr, dc = _estimate_translation(q_ref, image, stable_valid & (mask == 1))
                shifts.append(float(np.hypot(dr, dc)))
            except ValueError:
                shifts.append(float("inf"))
        registration[name] = {"maximum_translation_pixels": float(max(shifts)), "per_member_translation_pixels": shifts, "pass": bool(max(shifts, default=float("inf")) <= 0.5)}

    roi_results = []
    reference_images: dict[str, np.ndarray] = {"R0_A": r0a.astype(np.float32), "R0_B": r0b.astype(np.float32), "R1_A": ra.astype(np.float32), "R1_B": rb.astype(np.float32), "stable_mask": stable_valid.astype(np.uint8)}
    for roi in q_result.get("rois", []):
        row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
        sl = (slice(row, row + size), slice(col, col + size))
        roi_mask = common_ab[sl]
        roi_info: dict[str, Any] = {"intensity_level": roi["intensity_level"], "row_off": row, "col_off": col, "size": size, "method_counts": {}}
        for role_name, members, dates in (("A", a, a_dates), ("B", b, b_dates)):
            roi_members = members[:, sl[0], sl[1]]
            counts_rows = {}
            for count in member_counts:
                idx = _select_indices(roi_members.shape[0], int(count))
                if idx is None:
                    counts_rows[str(count)] = {"status": "UNAVAILABLE", "available_members": int(roi_members.shape[0])}
                    continue
                selected = roi_members[idx]
                summary = bootstrap_enl_gain(selected, roi_mask, seed=_seed(label, role_name, row, col, count), replicates=replicates)
                summary["selected_member_dates"] = [dates[int(i)] for i in idx]
                summary["qualification_pass"] = bool(summary["enl_gain"] >= 1.5 and summary["enl_gain_ci95"] is not None and summary["enl_gain_ci95"][0] > 1.0)
                counts_rows[str(count)] = summary
            roi_info["method_counts"][role_name] = counts_rows
        roi_results.append(roi_info)

    ab_radiometry = []
    for roi in q_result.get("rois", []):
        row, col, size = int(roi["row_off"]), int(roi["col_off"]), int(roi["size"])
        sl = (slice(row, row + size), slice(col, col + size))
        result = bootstrap_relative_difference(ra[sl], rb[sl], common_ab[sl], seed=_seed(label, "AB-radiometry", row, col), replicates=replicates)
        result.update({"intensity_level": roi["intensity_level"], "row_off": row, "col_off": col, "size": size})
        result["pass"] = bool(result["ci95"] is not None and result["ci95"][0] >= -0.1 and result["ci95"][1] <= 0.1)
        ab_radiometry.append(result)

    edge = edge_difference(q_median, ra, rb, common_ab)
    q_flat = q_median[common_ab]
    bright_count = max(1, int(np.ceil(0.05 * q_flat.size)))
    q_order = np.argsort(q_median[common_ab], kind="stable")
    bright = np.zeros_like(common_ab)
    bright_indices = np.flatnonzero(common_ab)[q_order[-bright_count:]]
    bright.flat[bright_indices] = True
    bright_stats = bootstrap_relative_difference(ra, rb, bright, seed=_seed(label, "Q-bright-top5"), replicates=replicates)
    bright_stats["q_mask_pixels"] = int(bright.sum())
    bright_stats["pass"] = bool(abs(bright_stats["relative_difference"]) <= 0.2 and bright_stats["ci95"] is not None and max(abs(bright_stats["ci95"][0]), abs(bright_stats["ci95"][1])) <= 0.2)
    reference_difference = (ra - rb).astype(np.float32)
    reference_images["R_A_minus_R_B"] = reference_difference
    reference_images["Q_bright_top5_mask"] = bright.astype(np.uint8)
    reference_images["Q_median"] = q_median.astype(np.float32)

    reference_a_dates, reference_b_dates = a_dates, b_dates
    exp_a = q_exponential_weights(q, q_valid, q_dates, reference_a_dates)
    exp_b = q_exponential_weights(q, q_valid, q_dates, reference_b_dates)
    r2: dict[str, Any] = {"status": "UNAVAILABLE"}
    if exp_a.get("status") == exp_b.get("status") == "AVAILABLE":
        wa, wb = np.asarray(exp_a["weights"]), np.asarray(exp_b["weights"])
        r2a = np.tensordot(wa, a.astype(np.float64), axes=(0, 0))
        r2b = np.tensordot(wb, b.astype(np.float64), axes=(0, 0))
        r2a[~common_ab] = np.nan
        r2b[~common_ab] = np.nan
        reference_images["R2_A"] = r2a.astype(np.float32)
        reference_images["R2_B"] = r2b.astype(np.float32)
        r2 = {"status": "AVAILABLE", "A": exp_a, "B": exp_b}
    else:
        r2 = {"status": "UNAVAILABLE", "A": exp_a, "B": exp_b}

    enl_gates = [
        row["method_counts"][role_name].get("8", {}).get("qualification_pass", False)
        for row in roi_results for role_name in ("A", "B")
    ]
    gate_summary = {
        "q_stage": q_result.get("q_stage_status") == "Q_STAGE_PASS",
        "stable_coverage": {"observed": stable_coverage, "required_min": 0.7, "pass": stable_coverage >= 0.7},
        "per_member_valid_roi_fraction": coverage["per_member_valid_roi_fraction"],
        "common_valid_fraction": coverage["common_valid_fraction"],
        "a_registration": registration["A"],
        "b_registration": registration["B"],
        "enl_gain_8_members_all_roi_role_pairs_pass": bool(enl_gates and all(enl_gates)),
        "ab_radiometry_all_roi_ci_within_10_percent": bool(ab_radiometry and all(row["pass"] for row in ab_radiometry)),
        "edge_position_p95_le_2px": {"observed": edge.get("position_difference_p95_pixels"), "pass": edge.get("status") == "MEASURED" and edge["position_difference_p95_pixels"] <= 2.0, "status": "UNCERTAIN" if edge.get("status") != "MEASURED" else "PASS" if edge["position_difference_p95_pixels"] <= 2.0 else "FAIL"},
        "edge_width_p95_le_2px": {"observed": edge.get("width_difference_p95_pixels"), "pass": edge.get("status") == "MEASURED" and edge["width_difference_p95_pixels"] <= 2.0, "status": "UNCERTAIN" if edge.get("status") != "MEASURED" else "PASS" if edge["width_difference_p95_pixels"] <= 2.0 else "FAIL"},
        "bright_integral_relative_difference_le_20_percent": bright_stats["pass"],
    }
    local_gate_values = [gate_summary["q_stage"], gate_summary["stable_coverage"]["pass"], gate_summary["per_member_valid_roi_fraction"]["pass"], gate_summary["common_valid_fraction"]["pass"], registration["A"]["pass"], registration["B"]["pass"], gate_summary["enl_gain_8_members_all_roi_role_pairs_pass"], gate_summary["ab_radiometry_all_roi_ci_within_10_percent"], gate_summary["bright_integral_relative_difference_le_20_percent"]]
    edge_statuses = [gate_summary["edge_position_p95_le_2px"]["status"], gate_summary["edge_width_p95_le_2px"]["status"]]
    local_status = "FAIL" if not all(local_gate_values) or "FAIL" in edge_statuses else "UNCERTAIN" if "UNCERTAIN" in edge_statuses else "PASS"
    result = {
        "label": label,
        "role": role,
        "reference_status": local_status,
        "pilot_eligible": bool(role == "evaluation" and local_status == "PASS"),
        "q_stage_status": q_result.get("q_stage_status"),
        "stable_coverage_fraction": stable_coverage,
        "common_ab_valid_fraction": coverage["common_valid_fraction"]["observed"],
        "r0_r1_pixel_identical_on_stable_mask": bool(np.allclose(ra[common_ab], r0a[common_ab], rtol=0.0, atol=0.0) and np.allclose(rb[common_ab], r0b[common_ab], rtol=0.0, atol=0.0)),
        "registration": registration,
        "rois": roi_results,
        "ab_radiometry": ab_radiometry,
        "edge_structure": edge,
        "bright_structure": bright_stats,
        "r2_exponential_gls": r2,
        "qualification_gates": gate_summary,
        "limitations": [
            "当前只获得开发组 S23E015 的 A/B/I；该组不能代替独立评价组。",
            "24 期冻结设计每个 A/B 角色只有 8 期，11 期比较按协议标记不可用。",
            "参考影像是 RTC 时序统计估计，不是 clean SAR ground truth。",
            "R2 时间协方差仅由 6 期 Q 估计，属于探索性诊断。",
        ],
    }
    return result, reference_images


def analyze_reference_archives(
    *,
    q_archive_path: str | Path,
    q_manifest_path: str | Path,
    q_analysis_path: str | Path,
    ab_archive_path: str | Path,
    ab_manifest_path: str | Path,
    freeze_path: str | Path,
    metrics_protocol_path: str | Path,
    output_archive_path: str | Path,
    output_json_path: str | Path,
    output_csv_path: str | Path,
) -> dict[str, Any]:
    paths = [Path(x) for x in (q_archive_path, q_manifest_path, q_analysis_path, ab_archive_path, ab_manifest_path, freeze_path, metrics_protocol_path)]
    q_archive_path, q_manifest_path, q_analysis_path, ab_archive_path, ab_manifest_path, freeze_path, metrics_protocol_path = paths
    q_manifest = json.loads(q_manifest_path.read_text(encoding="utf-8"))
    ab_manifest = json.loads(ab_manifest_path.read_text(encoding="utf-8"))
    q_analysis = json.loads(q_analysis_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    protocol = json.loads(metrics_protocol_path.read_text(encoding="utf-8"))
    if _sha256(q_archive_path) != q_manifest.get("archive_sha256") or _sha256(ab_archive_path) != ab_manifest.get("archive_sha256"):
        raise ValueError("Q/A/B archive SHA-256 does not match its acquisition manifest")
    if _sha256(freeze_path) != ab_manifest.get("freeze_sha256") or _sha256(freeze_path) != q_manifest.get("freeze_sha256"):
        raise ValueError("archive manifests do not match the frozen dates/roles")
    if _sha256(q_analysis_path) != ab_manifest.get("q_analysis_sha256"):
        raise ValueError("A/B/I acquisition manifest does not match the Q machine decision")
    allowed_protocols = {
        "PHASE-J-J3-REFERENCE-METRICS-V1",
        "PHASE-J-J3-REFERENCE-METRICS-V2-COVERAGE-GATE",
        "PHASE-J-J3-REFERENCE-METRICS-EVALUATION-V1",
    }
    if protocol.get("protocol_id") not in allowed_protocols:
        raise ValueError("unexpected reference metric protocol")
    allowed_roles = set(protocol.get("roles_to_analyze", ["development"]))
    freeze_groups = {row["label"]: row for row in freeze.get("groups", [])}
    q_groups = {row["label"]: row for row in q_analysis.get("groups", [])}
    ab_groups = {row["label"]: row for row in ab_manifest.get("groups", [])}
    output_arrays: dict[str, np.ndarray] = {}
    analyzed = []
    with np.load(q_archive_path, allow_pickle=False) as qz, np.load(ab_archive_path, allow_pickle=False) as abz:
        for label, group in freeze_groups.items():
            q_result = q_groups.get(label)
            if q_result is None or q_result.get("q_stage_status") != "Q_STAGE_PASS":
                continue
            if label not in ab_groups:
                continue
            if group.get("role") not in allowed_roles:
                raise ValueError(f"group role {group.get('role')} is outside the frozen analysis scope")
            qvv, qmask = np.asarray(qz[f"{label}_vv"]), np.asarray(qz[f"{label}_mask"])
            qids = qz[f"{label}_member_ids"].astype(str).tolist()
            expected_q = [str(row["item_id"]) for row in group["role_assignment"]["members"]["Q"]]
            if qids != expected_q:
                raise ValueError("Q member order differs from frozen dates")
            member_ids = abz[f"{label}_member_ids"].astype(str).tolist()
            roles = abz[f"{label}_roles"].astype(str).tolist()
            vv, masks = np.asarray(abz[f"{label}_vv"]), np.asarray(abz[f"{label}_mask"])
            if len(member_ids) != len(roles) or vv.shape != masks.shape or len(member_ids) != vv.shape[0]:
                raise ValueError("A/B archive array dimensions are inconsistent")
            expected_a = [str(row["item_id"]) for row in group["role_assignment"]["members"]["A"]]
            expected_b = [str(row["item_id"]) for row in group["role_assignment"]["members"]["B"]]
            actual_a = [mid for mid, r in zip(member_ids, roles) if r == "A"]
            actual_b = [mid for mid, r in zip(member_ids, roles) if r == "B"]
            if actual_a != expected_a or actual_b != expected_b or any(r not in {"A", "B", "I"} for r in roles):
                raise ValueError("A/B member order or role does not match the frozen assignment")
            aidx, bidx = [i for i, r in enumerate(roles) if r == "A"], [i for i, r in enumerate(roles) if r == "B"]
            q_dates = [_member_date(row) for row in group["role_assignment"]["members"]["Q"]]
            a_dates = [_member_date(row) for row in group["role_assignment"]["members"]["A"]]
            b_dates = [_member_date(row) for row in group["role_assignment"]["members"]["B"]]
            result, images = analyze_reference_group(
                label=label,
                role=str(group["role"]),
                q=qvv,
                q_mask=qmask,
                q_dates=q_dates,
                q_result=q_result,
                a=vv[aidx],
                b=vv[bidx],
                a_mask=masks[aidx],
                b_mask=masks[bidx],
                a_dates=a_dates,
                b_dates=b_dates,
                qualification_thresholds=protocol["qualification_thresholds_inherited_without_change"],
            )
            for key, value in images.items():
                output_arrays[f"{label}_{key}"] = value
            analyzed.append(result)
    if not analyzed:
        raise ValueError("no Q_STAGE_PASS group has a verified A/B archive")
    primary_eval_groups = [
        {"label": label, "q_stage_status": row.get("q_stage_status"), "ab_pixels_read": label in ab_groups}
        for label, row in q_groups.items() if row.get("role") == "evaluation"
    ]
    output = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256(metrics_protocol_path),
        "freeze_sha256": _sha256(freeze_path),
        "q_archive_sha256": _sha256(q_archive_path),
        "q_analysis_sha256": _sha256(q_analysis_path),
        "ab_archive_sha256": _sha256(ab_archive_path),
        "ab_manifest_sha256": _sha256(ab_manifest_path),
        "scope": protocol.get("scope"),
        "groups": analyzed,
        "evaluation_groups": primary_eval_groups,
        "overall_pilot_decision": "NOT_ELIGIBLE_NO_EVALUATION_GROUP_PASSED_Q_STAGE" if not any(row["role"] == "evaluation" and row.get("q_stage_status") == "Q_STAGE_PASS" for row in q_groups.values()) else "REQUIRES_FULL_REFERENCE_QUALIFICATION",
        "cpu_pilot_run": False,
        "cpu_pilot_reason": "J4 冻结激活条件要求至少一个独立评价组完成 Q 阶段并通过完整 A/B 参考资格；当前没有评价组通过 Q 阶段。开发组结果仅用于方法开发。",
        "created_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    out_npz, out_json, out_csv = Path(output_archive_path), Path(output_json_path), Path(output_csv_path)
    for path in (out_npz, out_json, out_csv):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **output_arrays)
    output["reference_products_sha256"] = _sha256(out_npz)
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    import csv

    with out_csv.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["group", "role", "roi_level", "reference_role", "member_count", "reference_enl", "mean_member_enl", "enl_gain", "ci95_low", "ci95_high", "qualification_pass"])
        writer.writeheader()
        for group in analyzed:
            for roi in group["rois"]:
                for reference_role in ("A", "B"):
                    for count, row in roi["method_counts"][reference_role].items():
                        ci = row.get("enl_gain_ci95") or [None, None]
                        writer.writerow({"group": group["label"], "role": group["role"], "roi_level": roi["intensity_level"], "reference_role": reference_role, "member_count": count, "reference_enl": row.get("reference_enl"), "mean_member_enl": row.get("mean_single_member_enl"), "enl_gain": row.get("enl_gain"), "ci95_low": ci[0], "ci95_high": ci[1], "qualification_pass": row.get("qualification_pass")})
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="按冻结 J3 规则评估独立 A/B 时序参考")
    base = "experiments/phase_j_real_sar_reference_pilot_20261203/"
    parser.add_argument("--q-archive", default=base + "q_windows_v3.npz")
    parser.add_argument("--q-manifest", default=base + "q_ingest_manifest_v3.json")
    parser.add_argument("--q-analysis", default=base + "q_analysis_v3.json")
    parser.add_argument("--ab-archive", default=base + "ab_i_windows_v3.npz")
    parser.add_argument("--ab-manifest", default=base + "ab_i_ingest_manifest_v3.json")
    parser.add_argument("--freeze", default=base + "group_date_freeze_v3.json")
    parser.add_argument("--metrics-protocol", default="protocols/mmcanet_phase_j/j3_reference_metrics_v1_20261203.json")
    parser.add_argument("--output-archive", default=base + "reference_products_v3.npz")
    parser.add_argument("--output-json", default=base + "reference_qualification_v3.json")
    parser.add_argument("--output-csv", default=base + "reference_enl_gain_v3.csv")
    args = parser.parse_args()
    result = analyze_reference_archives(
        q_archive_path=args.q_archive,
        q_manifest_path=args.q_manifest,
        q_analysis_path=args.q_analysis,
        ab_archive_path=args.ab_archive,
        ab_manifest_path=args.ab_manifest,
        freeze_path=args.freeze,
        metrics_protocol_path=args.metrics_protocol,
        output_archive_path=args.output_archive,
        output_json_path=args.output_json,
        output_csv_path=args.output_csv,
    )
    print(json.dumps({"decision": result["overall_pilot_decision"], "groups": [(g["label"], g["reference_status"]) for g in result["groups"]], "cpu_pilot_run": result["cpu_pilot_run"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
