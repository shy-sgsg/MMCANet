"""Phase L 独立合成队列与表示域乘性噪声生成。"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.special import gammaincinv, ndtr


HR_SIZE = 128
SCALE = 2
LR_SIZE = HR_SIZE // SCALE
LOOKS_LEVELS = (1, 2, 4, 8)
SCENE_TYPES = (
    "uniform_background",
    "continuous_texture",
    "multilevel_steps",
    "thin_lines",
    "geometric_shapes",
    "sparse_bright_points",
    "texture_bright_mixture",
    "multiscale_nonstationary",
)
PHASE_L_GROUP_RANGES: dict[str, tuple[int, int]] = {
    "train": (1_000_000_000, 1_000_001_024),
    "development": (1_010_000_000, 1_010_000_256),
    "development_l2": (1_010_000_256, 1_010_000_512),
    "development_l3": (1_010_000_512, 1_010_000_768),
    "development_l4": (1_010_000_768, 1_010_001_024),
    "development_l1_formal": (1_010_001_024, 1_010_001_280),
    "evaluation": (1_020_000_000, 1_020_000_512),
    "evaluation_l4": (1_020_000_512, 1_020_001_024),
    "stress": (1_030_000_000, 1_030_004_096),
}


def derive_seed(key: str) -> int:
    if not isinstance(key, str) or not key:
        raise ValueError("seed key 必须为非空字符串")
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") & ((1 << 63) - 1)


def phase_l_group_ids(role: str) -> tuple[int, ...]:
    if role not in PHASE_L_GROUP_RANGES:
        raise ValueError(f"未知 Phase L 数据角色：{role}")
    start, stop = PHASE_L_GROUP_RANGES[role]
    return tuple(range(start, stop))


def phase_l_role(group_id: int) -> str | None:
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id 必须为整数")
    for role, (start, stop) in PHASE_L_GROUP_RANGES.items():
        if start <= int(group_id) < stop:
            return role
    return None


def _validate_looks(looks: int) -> int:
    if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)) or int(looks) not in LOOKS_LEVELS:
        raise ValueError(f"looks 必须属于 {LOOKS_LEVELS}")
    return int(looks)


def sample_gamma_multiplier(shape: tuple[int, ...], *, looks: int, seed: int) -> np.ndarray:
    """采样均值为 1、方差为 1/L 的强度域 Gamma 乘数。"""
    looks = _validate_looks(looks)
    if not isinstance(shape, tuple) or not shape or any(
        isinstance(size, bool) or not isinstance(size, (int, np.integer)) or int(size) < 1
        for size in shape
    ):
        raise ValueError("shape 必须是由正整数组成的非空 tuple")
    rng = np.random.default_rng(int(seed))
    values = rng.gamma(shape=float(looks), scale=1.0 / float(looks), size=shape).astype(np.float32)
    if not np.isfinite(values).all() or (values < 0).any():
        raise FloatingPointError("Gamma speckle 采样产生非有限值或负值")
    return values


def _normal_to_gamma(normal: np.ndarray, looks: int) -> np.ndarray:
    uniform = np.clip(ndtr(normal.astype(np.float64)), 1e-12, 1.0 - 1e-12)
    return (gammaincinv(float(looks), uniform) / float(looks)).astype(np.float32)


def _scene(group_id: int, role: str) -> tuple[str, int, np.ndarray]:
    offset = int(group_id) - PHASE_L_GROUP_RANGES[role][0]
    scene_type = SCENE_TYPES[offset % len(SCENE_TYPES)]
    seed = derive_seed(f"phase-l:scene:v1:{group_id}")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:HR_SIZE, :HR_SIZE].astype(np.float32)
    base = float(rng.uniform(0.12, 0.32))
    field = np.full((HR_SIZE, HR_SIZE), base, dtype=np.float32)

    if scene_type == "uniform_background":
        field += float(rng.uniform(-0.10, 0.10)) * (xx / (HR_SIZE - 1) - 0.5)
        field += float(rng.uniform(-0.10, 0.10)) * (yy / (HR_SIZE - 1) - 0.5)
        field += 0.02 * ndimage.gaussian_filter(rng.normal(size=field.shape).astype(np.float32), 12)
    elif scene_type == "continuous_texture":
        white = rng.normal(size=field.shape)
        spectrum = np.fft.fft2(white)
        fy = np.fft.fftfreq(HR_SIZE)[:, None]
        fx = np.fft.fftfreq(HR_SIZE)[None, :]
        radius = np.sqrt(fx * fx + fy * fy)
        spectrum *= (radius >= 0.02) & (radius <= 0.18)
        texture = np.fft.ifft2(spectrum).real.astype(np.float32)
        texture /= np.float32(max(float(texture.std()), 1e-6))
        field += 0.10 * texture
    elif scene_type == "multilevel_steps":
        angle = float(rng.uniform(0.0, np.pi))
        coordinate = xx * np.cos(angle) + yy * np.sin(angle)
        cuts = np.sort(rng.uniform(HR_SIZE * 0.2, HR_SIZE * 0.8, size=2))
        levels = rng.uniform(0.10, 0.82, size=3).astype(np.float32)
        field = np.where(
            coordinate < cuts[0],
            levels[0],
            np.where(coordinate < cuts[1], levels[1], levels[2]),
        ).astype(np.float32)
    elif scene_type == "thin_lines":
        for _ in range(int(rng.integers(2, 8))):
            angle = float(rng.uniform(0.0, np.pi))
            cx, cy = rng.uniform(12, HR_SIZE - 12, size=2)
            width = float(rng.uniform(0.5, 1.8))
            distance = np.abs((xx - cx) * np.sin(angle) - (yy - cy) * np.cos(angle))
            along = np.abs((xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle))
            field += (distance <= width) * (along <= float(rng.uniform(12, 48))) * float(rng.uniform(0.12, 0.42))
    elif scene_type == "geometric_shapes":
        for _ in range(int(rng.integers(3, 9))):
            cx, cy = rng.uniform(10, HR_SIZE - 10, size=2)
            rx, ry = rng.uniform(4, 24, size=2)
            angle = float(rng.uniform(0.0, np.pi))
            u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
            v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
            if rng.random() < 0.5:
                mask = (u / rx) ** 2 + (v / ry) ** 2 <= 1
            else:
                mask = (np.abs(u) <= rx) & (np.abs(v) <= ry)
            field = np.where(mask, float(rng.uniform(0.15, 0.88)), field)
    elif scene_type == "sparse_bright_points":
        for _ in range(int(rng.integers(4, 12))):
            cx, cy = rng.uniform(4, HR_SIZE - 4, size=2)
            sigma = float(rng.uniform(0.6, 2.3))
            field += float(rng.uniform(0.18, 0.62)) * np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
            )
    elif scene_type == "texture_bright_mixture":
        texture = ndimage.gaussian_filter(rng.normal(size=field.shape).astype(np.float32), float(rng.uniform(1.5, 6.0)))
        texture /= np.float32(max(float(texture.std()), 1e-6))
        field += 0.10 * texture
        for _ in range(int(rng.integers(3, 8))):
            cx, cy = rng.uniform(4, HR_SIZE - 4, size=2)
            sigma = float(rng.uniform(0.7, 2.4))
            field += float(rng.uniform(0.16, 0.52)) * np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)
            )
    else:
        coarse = ndimage.zoom(rng.normal(size=(16, 16)).astype(np.float32), 8.0, order=3)
        fine = ndimage.gaussian_filter(rng.normal(size=field.shape).astype(np.float32), 1.2)
        coarse /= np.float32(max(float(coarse.std()), 1e-6))
        fine /= np.float32(max(float(fine.std()), 1e-6))
        modulation = 0.65 + 0.6 * xx / (HR_SIZE - 1)
        field += modulation * (0.08 * coarse + 0.04 * fine)

    clean = np.clip(field, 0.0, 1.0).astype(np.float32)
    if not np.isfinite(clean).all():
        raise FloatingPointError("clean synthetic scene 必须为 finite")
    return scene_type, seed, clean


def _blur_area_downsample(image: np.ndarray, psf_sigma: float) -> np.ndarray:
    radius = max(1, int(math.ceil(3.0 * psf_sigma)))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * psf_sigma * psf_sigma))
    kernel /= kernel.sum()
    blurred = ndimage.convolve(image, kernel.astype(np.float32), mode="reflect")
    return blurred.reshape(LR_SIZE, SCALE, LR_SIZE, SCALE).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def _reference_scene(
    clean: np.ndarray,
    *,
    group_id: int,
    intensity_scale: float,
    shift_px: float,
    local_change_fraction: float,
    local_change_sign: float,
    shift_direction: tuple[float, float],
) -> np.ndarray:
    reference = np.clip(clean * np.float32(intensity_scale), 0.0, 1.0).astype(np.float32)
    if local_change_fraction > 0.0:
        # 固定中央 32×64 像素区域，占整图 12.5%；变化量表示局部强度倍率。
        reference = reference.copy()
        y0, y1 = HR_SIZE // 2 - 16, HR_SIZE // 2 + 16
        x0, x1 = HR_SIZE // 2 - 32, HR_SIZE // 2 + 32
        reference[y0:y1, x0:x1] *= np.float32(1.0 + local_change_sign * local_change_fraction)
    if shift_px > 0.0:
        reference = ndimage.shift(
            reference,
            shift=(shift_px * shift_direction[0], shift_px * shift_direction[1]),
            order=1,
            mode="reflect",
            prefilter=False,
        ).astype(np.float32)
    if not np.isfinite(reference).all():
        raise FloatingPointError(f"group {group_id} reference 必须为 finite")
    return reference


def make_phase_l_group(
    group_id: int,
    *,
    looks: int = 4,
    reference_count: int = 1,
    psf_sigma: float = 0.8,
    intensity_scale: float = 1.0,
    input_noise_spatial_sigma: float = 0.0,
    input_reference_noise_correlation: float = 0.0,
    reference_noise_correlation: float | None = None,
    shift_px: float = 0.0,
    local_change_fraction: float = 0.0,
) -> dict[str, Any]:
    looks = _validate_looks(looks)
    role = phase_l_role(group_id)
    if role is None:
        raise ValueError(f"group_id {group_id} 超出 Phase L namespace")
    if isinstance(reference_count, bool) or not isinstance(reference_count, int) or reference_count < 1:
        raise ValueError("reference_count 必须为正整数")
    if not math.isfinite(psf_sigma) or psf_sigma <= 0.0:
        raise ValueError("psf_sigma 必须为正 finite")
    if not math.isfinite(intensity_scale) or intensity_scale <= 0.0:
        raise ValueError("intensity_scale 必须为正 finite")
    if not math.isfinite(input_noise_spatial_sigma) or input_noise_spatial_sigma < 0.0:
        raise ValueError("input_noise_spatial_sigma 必须为 non-negative finite")
    if not math.isfinite(input_reference_noise_correlation) or not 0.0 <= input_reference_noise_correlation <= 1.0:
        raise ValueError("input_reference_noise_correlation 必须位于 [0,1]")
    if reference_noise_correlation is None:
        reference_noise_correlation = input_reference_noise_correlation**2
    if (
        not math.isfinite(reference_noise_correlation)
        or input_reference_noise_correlation**2 - 1e-12 > reference_noise_correlation
        or reference_noise_correlation > 1.0
    ):
        raise ValueError(
            "reference_noise_correlation 必须满足 input_reference_noise_correlation² ≤ 值 ≤ 1"
        )
    if not math.isfinite(shift_px) or shift_px < 0.0:
        raise ValueError("shift_px 必须为 non-negative finite")
    if not math.isfinite(local_change_fraction) or not 0.0 <= local_change_fraction <= 0.2:
        raise ValueError("local_change_fraction 必须位于 [0,0.2]")

    scene_type, scene_seed, clean_hr = _scene(int(group_id), role)
    clean_hr = np.clip(clean_hr * np.float32(intensity_scale), 0.0, 1.0).astype(np.float32)
    clean_lr = _blur_area_downsample(clean_hr, float(psf_sigma))
    shared_rng = np.random.default_rng(derive_seed(f"phase-l:noise:v1:{group_id}:input-shared"))
    shared_lr = shared_rng.standard_normal((LR_SIZE, LR_SIZE)).astype(np.float64)
    if input_noise_spatial_sigma > 0.0:
        shared_lr = ndimage.gaussian_filter(
            shared_lr,
            sigma=float(input_noise_spatial_sigma),
            mode="reflect",
        )
        shared_lr = (shared_lr - shared_lr.mean()) / max(float(shared_lr.std()), 1e-12)
    input_multiplier = _normal_to_gamma(shared_lr, looks)
    input_lr = clean_lr * input_multiplier

    common_rng = np.random.default_rng(derive_seed(f"phase-l:noise:v2:{group_id}:reference-common"))
    common_hr = common_rng.standard_normal((HR_SIZE, HR_SIZE))
    common_lr = common_rng.standard_normal((LR_SIZE, LR_SIZE))

    hr_references = []
    lr_references = []
    hr_reference_scenes = []
    lr_reference_scenes = []
    hr_noise_multipliers = []
    input_reference_correlations = []
    for reference_index in range(reference_count):
        geometry_rng = np.random.default_rng(
            derive_seed(f"phase-l:reference-geometry:v1:{group_id}:{reference_index}")
        )
        change_sign = float(geometry_rng.choice((-1.0, 1.0))) if local_change_fraction > 0.0 else 1.0
        direction = geometry_rng.normal(size=2).astype(np.float64)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        reference_hr = _reference_scene(
            clean_hr,
            group_id=int(group_id),
            intensity_scale=1.0,
            shift_px=float(shift_px),
            local_change_fraction=float(local_change_fraction),
            local_change_sign=change_sign,
            shift_direction=(float(direction[0]), float(direction[1])),
        )
        reference_lr_clean = _blur_area_downsample(reference_hr, float(psf_sigma))
        hr_reference_scenes.append(reference_hr)
        lr_reference_scenes.append(reference_lr_clean)
        private_rng = np.random.default_rng(
            derive_seed(f"phase-l:noise:v1:{group_id}:reference:{reference_index}")
        )
        shared_hr = np.repeat(np.repeat(shared_lr, SCALE, axis=0), SCALE, axis=1)
        private_hr = private_rng.standard_normal((HR_SIZE, HR_SIZE))
        private_lr = private_rng.standard_normal((LR_SIZE, LR_SIZE))
        input_rho = float(input_reference_noise_correlation)
        pair_rho = float(reference_noise_correlation)
        common_weight = math.sqrt(max(0.0, pair_rho - input_rho * input_rho))
        private_weight = math.sqrt(max(0.0, 1.0 - pair_rho))
        reference_z_hr = input_rho * shared_hr + common_weight * common_hr + private_weight * private_hr
        reference_z_lr = input_rho * shared_lr + common_weight * common_lr + private_weight * private_lr
        hr_multiplier = _normal_to_gamma(reference_z_hr, looks)
        lr_multiplier = _normal_to_gamma(reference_z_lr, looks)
        hr_noise_multipliers.append(hr_multiplier)
        hr_references.append(reference_hr * hr_multiplier)
        lr_references.append(reference_lr_clean * lr_multiplier)
        reference_hr_mean_lr = hr_multiplier.reshape(LR_SIZE, SCALE, LR_SIZE, SCALE).mean(axis=(1, 3))
        input_flat = input_multiplier.astype(np.float64).ravel()
        reference_flat = reference_hr_mean_lr.astype(np.float64).ravel()
        if float(input_flat.std()) > 1e-12 and float(reference_flat.std()) > 1e-12:
            input_reference_correlations.append(float(np.corrcoef(input_flat, reference_flat)[0, 1]))

    input_reference_observed = float(np.mean(input_reference_correlations)) if input_reference_correlations else 0.0
    reference_pair_correlations = []
    for first_index in range(reference_count):
        for second_index in range(first_index + 1, reference_count):
            first = hr_noise_multipliers[first_index].astype(np.float64).ravel()
            second = hr_noise_multipliers[second_index].astype(np.float64).ravel()
            if float(first.std()) > 1e-12 and float(second.std()) > 1e-12:
                reference_pair_correlations.append(float(np.corrcoef(first, second)[0, 1]))
    reference_pair_observed = float(np.mean(reference_pair_correlations)) if reference_pair_correlations else None
    spatial_correlations = []
    for first, second in (
        (input_multiplier[:, :-1], input_multiplier[:, 1:]),
        (input_multiplier[:-1, :], input_multiplier[1:, :]),
    ):
        spatial_correlations.append(float(np.corrcoef(first.ravel(), second.ravel())[0, 1]))
    input_spatial_lag1_observed = float(np.mean(spatial_correlations))

    outputs = {
        "group_id": int(group_id),
        "role": role,
        "scene_type": scene_type,
        "scene_seed": scene_seed,
        "looks": looks,
        "reference_count": reference_count,
        "psf_sigma": float(psf_sigma),
        "intensity_scale": float(intensity_scale),
        "input_noise_spatial_sigma": float(input_noise_spatial_sigma),
        "input_noise_spatial_lag1_observed": input_spatial_lag1_observed,
        "input_reference_noise_correlation_requested": float(input_reference_noise_correlation),
        "input_reference_noise_correlation_observed": input_reference_observed,
        "reference_noise_correlation_requested": float(reference_noise_correlation),
        "reference_noise_correlation_observed": reference_pair_observed,
        "shift_px": float(shift_px),
        "local_change_fraction": float(local_change_fraction),
        "clean_hr": clean_hr,
        "reference_hr_clean": np.stack(hr_reference_scenes).astype(np.float32),
        "clean_lr": clean_lr,
        "reference_lr_clean": np.stack(lr_reference_scenes).astype(np.float32),
        "input_noise_multiplier_lr": input_multiplier,
        "input_lr": input_lr.astype(np.float32),
        "noisy_reference_hr": np.stack(hr_references).astype(np.float32),
        "noisy_reference_lr": np.stack(lr_references).astype(np.float32),
    }
    for key in (
        "clean_hr",
        "reference_hr_clean",
        "clean_lr",
        "reference_lr_clean",
        "input_lr",
        "noisy_reference_hr",
        "noisy_reference_lr",
    ):
        if not np.isfinite(outputs[key]).all():
            raise FloatingPointError(f"group {group_id} 的 {key} 包含非有限值")
    return outputs


def make_phase_l_bank(
    role: str,
    *,
    reference_count: int = 1,
    group_ids: Any | None = None,
    **conditions: Any,
) -> dict[str, Any]:
    selected_ids = phase_l_group_ids(role) if group_ids is None else tuple(int(value) for value in group_ids)
    if not selected_ids:
        raise ValueError("group_ids 必须非空")
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError("group_ids 不得重复")
    if any(phase_l_role(group_id) != role for group_id in selected_ids):
        raise ValueError("group_ids 必须全部属于指定 role")
    groups = [
        make_phase_l_group(group_id, reference_count=reference_count, **conditions)
        for group_id in selected_ids
    ]
    return {
        "role": role,
        "group_ids": np.asarray(selected_ids, dtype=np.int64),
        "scene_types": np.asarray([item["scene_type"] for item in groups], dtype="U40"),
        "clean_hr": np.stack([item["clean_hr"] for item in groups]),
        "reference_hr_clean": np.stack([item["reference_hr_clean"] for item in groups]),
        "clean_lr": np.stack([item["clean_lr"] for item in groups]),
        "reference_lr_clean": np.stack([item["reference_lr_clean"] for item in groups]),
        "input_lr": np.stack([item["input_lr"] for item in groups]),
        "noisy_reference_hr": np.stack([item["noisy_reference_hr"] for item in groups]),
        "noisy_reference_lr": np.stack([item["noisy_reference_lr"] for item in groups]),
        "input_reference_noise_correlation_observed": np.asarray(
            [item["input_reference_noise_correlation_observed"] for item in groups], dtype=np.float32
        ),
        "reference_noise_correlation_observed": np.asarray(
            [item["reference_noise_correlation_observed"] for item in groups], dtype=np.float32
        ),
        "input_noise_spatial_lag1_observed": np.asarray(
            [item["input_noise_spatial_lag1_observed"] for item in groups], dtype=np.float32
        ),
    }
