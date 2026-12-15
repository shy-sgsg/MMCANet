"""Phase K 新 cohort 的确定性合成场景与表示域退化。"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy import ndimage

HR_SIZE = 128
SCALE = 2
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
GENERATOR_VERSIONS = {
    "numpy_scipy": "phase_k_numpy_scipy_v1",
    "fourier_analytic": "phase_k_fourier_analytic_v1",
}
PHASE_K_GROUP_RANGES: dict[str, tuple[int, int]] = {
    "train": (700_000_000, 700_008_192),
    "selection": (710_000_000, 710_000_512),
    "screen_a": (720_000_000, 720_000_512),
    "screen_b": (730_000_000, 730_000_512),
    "screen_c": (740_000_000, 740_000_512),
    "noisy_validation": (750_000_000, 750_000_512),
}


def derive_seed(key: str) -> int:
    if not isinstance(key, str) or not key:
        raise ValueError("seed key 必须为非空字符串")
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") & ((1 << 63) - 1)


def phase_k_group_ids(role: str) -> tuple[int, ...]:
    if role not in PHASE_K_GROUP_RANGES:
        raise ValueError(f"未知 Phase K 数据角色：{role}")
    start, stop = PHASE_K_GROUP_RANGES[role]
    return tuple(range(start, stop))


def group_role(group_id: int) -> str | None:
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id 必须是整数")
    for role, (start, stop) in PHASE_K_GROUP_RANGES.items():
        if start <= int(group_id) < stop:
            return role
    return None


def _role_scene_index(group_id: int, role: str) -> int:
    return (int(group_id) - PHASE_K_GROUP_RANGES[role][0]) % len(SCENE_TYPES)


def _mesh(size: int) -> tuple[np.ndarray, np.ndarray]:
    return np.mgrid[0:size, 0:size].astype(np.float32)


def _random_fourier_field(rng: np.random.Generator, size: int, *, band_low: float, band_high: float) -> np.ndarray:
    white = rng.normal(size=(size, size)).astype(np.float32)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    radius = np.sqrt(fx * fx + fy * fy)
    mask = (radius >= band_low) & (radius <= band_high)
    spectrum = np.fft.fft2(white) * mask
    field = np.fft.ifft2(spectrum).real.astype(np.float32)
    field -= np.float32(field.mean())
    scale = float(field.std())
    return field / np.float32(max(scale, 1e-6))


def _numpy_scipy_scene(scene_type: str, rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = _mesh(size)
    base = float(rng.uniform(0.12, 0.34))
    field = np.full((size, size), base, dtype=np.float32)
    if scene_type == "uniform_background":
        field += float(rng.uniform(-0.14, 0.14)) * (xx / (size - 1) - 0.5)
        field += float(rng.uniform(-0.14, 0.14)) * (yy / (size - 1) - 0.5)
        field += ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), 14) * 0.025
    elif scene_type == "continuous_texture":
        texture = np.zeros((size, size), dtype=np.float32)
        for _ in range(int(rng.integers(4, 9))):
            angle = float(rng.uniform(0, np.pi))
            cycles = float(rng.uniform(1.0, 10.0))
            phase = float(rng.uniform(0, 2 * np.pi))
            texture += np.sin((xx * np.cos(angle) + yy * np.sin(angle)) * (2 * np.pi * cycles / size) + phase)
        field += 0.11 * texture / max(float(np.std(texture)), 1e-6)
    elif scene_type == "multilevel_steps":
        angle = float(rng.uniform(0, np.pi))
        coordinate = xx * np.cos(angle) + yy * np.sin(angle)
        cuts = np.sort(rng.uniform(size * 0.2, size * 0.8, size=2))
        level = rng.uniform(0.12, 0.82, size=3).astype(np.float32)
        field = np.where(coordinate < cuts[0], level[0], np.where(coordinate < cuts[1], level[1], level[2])).astype(np.float32)
    elif scene_type == "thin_lines":
        for _ in range(int(rng.integers(2, 8))):
            angle = float(rng.uniform(0, np.pi))
            cx, cy = rng.uniform(size * 0.15, size * 0.85, size=2)
            width = float(rng.uniform(0.5, 2.0))
            distance = np.abs((xx - cx) * np.sin(angle) - (yy - cy) * np.cos(angle))
            along = np.abs((xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle))
            line = np.exp(-(distance**2) / (2 * width**2)) * (along <= float(rng.uniform(16, 55)))
            field += line.astype(np.float32) * float(rng.uniform(0.12, 0.46))
    elif scene_type == "geometric_shapes":
        for _ in range(int(rng.integers(3, 9))):
            cx, cy = rng.uniform(8, size - 8, size=2)
            rx, ry = rng.uniform(4, 24, size=2)
            angle = float(rng.uniform(0, np.pi))
            u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
            v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
            if rng.random() < 0.5:
                shape = (u / rx) ** 2 + (v / ry) ** 2 <= 1
            else:
                shape = (np.abs(u) <= rx) & (np.abs(v) <= ry)
            field = np.where(shape, float(rng.uniform(0.15, 0.9)), field)
    elif scene_type == "sparse_bright_points":
        for _ in range(int(rng.integers(4, 12))):
            cx, cy = rng.uniform(4, size - 4, size=2)
            sigma = float(rng.uniform(0.6, 2.5))
            field += float(rng.uniform(0.18, 0.65)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    elif scene_type == "texture_bright_mixture":
        texture = ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), float(rng.uniform(1.5, 6)))
        field += 0.13 * texture / max(float(texture.std()), 1e-6)
        for _ in range(int(rng.integers(3, 8))):
            cx, cy = rng.uniform(4, size - 4, size=2)
            sigma = float(rng.uniform(0.7, 2.4))
            field += float(rng.uniform(0.17, 0.55)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    else:
        coarse = ndimage.zoom(rng.normal(0, 1, (16, 16)).astype(np.float32), size / 16, order=3)[:size, :size]
        fine = ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), 1.3)
        field += 0.09 * coarse / max(float(coarse.std()), 1e-6) + 0.05 * fine / max(float(fine.std()), 1e-6)
        field *= 0.65 + 0.6 * (xx / (size - 1))
    return np.clip(field, 0.0, 1.0).astype(np.float32)


def _fourier_analytic_scene(scene_type: str, rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = _mesh(size)
    base = float(rng.uniform(0.10, 0.32))
    field = np.full((size, size), base, dtype=np.float32)
    if scene_type == "uniform_background":
        field += float(rng.uniform(-0.12, 0.12)) * (xx / (size - 1) - 0.5)
        field += float(rng.uniform(-0.12, 0.12)) * (yy / (size - 1) - 0.5)
        field += 0.025 * _random_fourier_field(rng, size, band_low=0.0, band_high=0.06)
    elif scene_type == "continuous_texture":
        field += 0.10 * _random_fourier_field(rng, size, band_low=0.02, band_high=0.18)
    elif scene_type == "multilevel_steps":
        count = int(rng.integers(2, 5))
        level = rng.uniform(0.10, 0.85, size=count + 1)
        for boundary in range(count):
            angle = float(rng.uniform(0, np.pi))
            offset = float(rng.uniform(-size * 0.35, size * 0.35))
            region = xx * np.cos(angle) + yy * np.sin(angle) > size / 2 + offset
            field = np.where(region, level[boundary + 1], field)
        field = np.where(field == base, level[0], field)
    elif scene_type == "thin_lines":
        for _ in range(int(rng.integers(2, 8))):
            angle = float(rng.uniform(0, np.pi))
            cx, cy = rng.uniform(size * 0.15, size * 0.85, size=2)
            width = float(rng.uniform(0.5, 2.0))
            distance = np.abs((xx - cx) * np.sin(angle) - (yy - cy) * np.cos(angle))
            along = np.abs((xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle))
            field += float(rng.uniform(0.1, 0.4)) * (distance <= width) * (along <= float(rng.uniform(12, 48)))
    elif scene_type == "geometric_shapes":
        for _ in range(int(rng.integers(3, 9))):
            cx, cy = rng.uniform(8, size - 8, size=2)
            rx, ry = rng.uniform(5, 22, size=2)
            angle = float(rng.uniform(0, np.pi))
            u = (xx - cx) * np.cos(angle) + (yy - cy) * np.sin(angle)
            v = -(xx - cx) * np.sin(angle) + (yy - cy) * np.cos(angle)
            kind = int(rng.integers(0, 3))
            shape = ((u / rx) ** 2 + (v / ry) ** 2 <= 1) if kind == 0 else ((np.abs(u) <= rx) & (np.abs(v) <= ry))
            field = np.where(shape, float(rng.uniform(0.1, 0.88)), field)
    elif scene_type == "sparse_bright_points":
        for _ in range(int(rng.integers(4, 12))):
            cx, cy = rng.uniform(4, size - 4, size=2)
            sigma = float(rng.uniform(0.6, 2.5))
            field += float(rng.uniform(0.16, 0.62)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    elif scene_type == "texture_bright_mixture":
        field += 0.10 * _random_fourier_field(rng, size, band_low=0.025, band_high=0.2)
        for _ in range(int(rng.integers(3, 8))):
            cx, cy = rng.uniform(4, size - 4, size=2)
            sigma = float(rng.uniform(0.7, 2.4))
            field += float(rng.uniform(0.15, 0.52)) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
    else:
        broad = _random_fourier_field(rng, size, band_low=0.0, band_high=0.045)
        fine = _random_fourier_field(rng, size, band_low=0.07, band_high=0.22)
        modulation = 0.55 + 0.8 / (1.0 + np.exp(-(xx - size / 2) / 9.0))
        field += modulation * (0.08 * broad + 0.045 * fine)
    return np.clip(field, 0.0, 1.0).astype(np.float32)


def make_phase_k_scene(
    group_id: int,
    *,
    generator: str | None = None,
    size: int = HR_SIZE,
    intensity_scale: float = 1.0,
    structure_scale: float = 1.0,
) -> dict[str, Any]:
    role = group_role(group_id)
    if role is None:
        raise ValueError(f"group_id {group_id} 超出 Phase K namespace")
    if isinstance(size, bool) or not isinstance(size, int) or size != HR_SIZE:
        raise ValueError(f"Phase K 冻结场景尺寸为 {HR_SIZE}×{HR_SIZE}")
    selected_generator = generator or ("fourier_analytic" if role == "screen_b" else "numpy_scipy")
    if selected_generator not in GENERATOR_VERSIONS:
        raise ValueError("未知场景生成器")
    if not math.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale 必须为正有限值")
    if not math.isfinite(structure_scale) or structure_scale <= 0:
        raise ValueError("structure_scale 必须为正有限值")
    scene_type = SCENE_TYPES[_role_scene_index(group_id, role)]
    seed = derive_seed(f"phase-k:{selected_generator}:scene:{int(group_id)}")
    rng = np.random.default_rng(seed)
    if selected_generator == "numpy_scipy":
        reference = _numpy_scipy_scene(scene_type, rng, size)
    else:
        reference = _fourier_analytic_scene(scene_type, rng, size)
    if structure_scale != 1.0:
        zoomed = ndimage.zoom(reference, float(structure_scale), order=1, mode="reflect", prefilter=False)
        if zoomed.shape[0] >= size:
            y0 = (zoomed.shape[0] - size) // 2
            x0 = (zoomed.shape[1] - size) // 2
            reference = zoomed[y0 : y0 + size, x0 : x0 + size]
        else:
            pad_y = size - zoomed.shape[0]
            pad_x = size - zoomed.shape[1]
            reference = np.pad(zoomed, ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2)), mode="reflect")
    reference = np.clip(reference * float(intensity_scale), 0.0, 1.0).astype(np.float32)
    if not np.isfinite(reference).all() or float(reference.min()) < 0 or float(reference.max()) > 1:
        raise ValueError("生成的 reference 超出 finite [0,1] 域")
    return {
        "group_id": int(group_id),
        "role": role,
        "scene_seed": seed,
        "scene_type": scene_type,
        "generator_mode": selected_generator,
        "generator_version": GENERATOR_VERSIONS[selected_generator],
        "reference": reference,
    }


def gaussian_kernel(sigma: float, *, radius: int = 2) -> np.ndarray:
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须为正有限值")
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
        raise ValueError("radius 必须为正整数")
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def apply_blur_area_operator(reference: np.ndarray, *, psf_sigma: float = 0.8) -> np.ndarray:
    image = np.asarray(reference, dtype=np.float32)
    if image.ndim != 2 or image.shape != (HR_SIZE, HR_SIZE) or not np.isfinite(image).all():
        raise ValueError(f"reference 必须是 finite {HR_SIZE}×{HR_SIZE} 图像")
    blurred = ndimage.convolve(image, gaussian_kernel(psf_sigma), mode="reflect")
    return blurred.reshape(HR_SIZE // 2, 2, HR_SIZE // 2, 2).mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def sample_gamma_noise(shape: tuple[int, ...], *, looks: int, seed: int) -> np.ndarray:
    if isinstance(looks, bool) or looks not in LOOKS_LEVELS:
        raise ValueError(f"looks 必须属于 {LOOKS_LEVELS}")
    rng = np.random.default_rng(int(seed))
    return rng.gamma(shape=float(looks), scale=1.0 / float(looks), size=shape).astype(np.float32)


def _correlate_unit_gamma(noise: np.ndarray, sigma: float) -> np.ndarray:
    smooth = ndimage.gaussian_filter(noise, sigma=float(sigma), mode="reflect")
    smooth /= max(float(smooth.mean()), 1e-12)
    # Convex mixture preserves non-negativity and unit mean; distribution is no longer Gamma.
    result = 0.5 * noise + 0.5 * smooth
    return (result / max(float(result.mean()), 1e-12)).astype(np.float32)


def screen_c_condition(group_id: int) -> dict[str, float]:
    if group_role(group_id) != "screen_c":
        raise ValueError("screen_c_condition 仅接受 Screen-C group_id")
    conditions = (
        {"psf_sigma": 0.5, "noise_correlation_scale": 0.5, "intensity_scale": 0.6, "structure_scale": 0.75},
        {"psf_sigma": 1.2, "noise_correlation_scale": 1.0, "intensity_scale": 1.4, "structure_scale": 1.25},
        {"psf_sigma": 0.5, "noise_correlation_scale": 1.0, "intensity_scale": 1.4, "structure_scale": 0.75},
        {"psf_sigma": 1.2, "noise_correlation_scale": 0.5, "intensity_scale": 0.6, "structure_scale": 1.25},
    )
    start, _ = PHASE_K_GROUP_RANGES["screen_c"]
    return dict(conditions[(int(group_id) - start) % len(conditions)])


def make_phase_k_sample(
    group_id: int,
    *,
    generator: str | None = None,
    looks: int = 4,
    psf_sigma: float | None = None,
    input_noise_seed: int | None = None,
    reference_looks: int = 4,
    reference_noise_seed: int | None = None,
    reference_replicates: int = 1,
    reference_input_correlation: float = 0.0,
    noise_correlation_scale: float | None = None,
    intensity_scale: float | None = None,
    structure_scale: float | None = None,
) -> dict[str, Any]:
    if looks not in LOOKS_LEVELS:
        raise ValueError(f"looks 必须属于 {LOOKS_LEVELS}")
    if reference_looks not in LOOKS_LEVELS:
        raise ValueError(f"reference_looks 必须属于 {LOOKS_LEVELS}")
    if isinstance(reference_replicates, bool) or not isinstance(reference_replicates, int) or reference_replicates < 1:
        raise ValueError("reference_replicates 必须为正整数")
    if not math.isfinite(reference_input_correlation) or not 0.0 <= reference_input_correlation < 1.0:
        raise ValueError("reference_input_correlation 必须位于 [0,1)")
    defaults = screen_c_condition(group_id) if group_role(group_id) == "screen_c" else {
        "psf_sigma": 0.8, "noise_correlation_scale": 0.0, "intensity_scale": 1.0, "structure_scale": 1.0
    }
    psf_sigma = defaults["psf_sigma"] if psf_sigma is None else float(psf_sigma)
    noise_correlation_scale = defaults["noise_correlation_scale"] if noise_correlation_scale is None else float(noise_correlation_scale)
    intensity_scale = defaults["intensity_scale"] if intensity_scale is None else float(intensity_scale)
    structure_scale = defaults["structure_scale"] if structure_scale is None else float(structure_scale)
    if not math.isfinite(psf_sigma) or psf_sigma <= 0:
        raise ValueError("psf_sigma 必须为正有限值")
    if not math.isfinite(noise_correlation_scale) or noise_correlation_scale < 0:
        raise ValueError("noise_correlation_scale 必须是非负有限值")
    scene = make_phase_k_scene(group_id, generator=generator, intensity_scale=intensity_scale, structure_scale=structure_scale)
    reference = scene["reference"]
    clean_lr = apply_blur_area_operator(reference, psf_sigma=psf_sigma)
    input_seed = int(input_noise_seed) if input_noise_seed is not None else derive_seed(f"phase-k:input-noise:{group_id}:{looks}:{psf_sigma}")
    ref_seed = int(reference_noise_seed) if reference_noise_seed is not None else derive_seed(f"phase-k:reference-noise:{group_id}:{reference_looks}:0")
    if input_seed == ref_seed:
        raise ValueError("输入与参考散斑必须使用不同 seed")
    input_noise = sample_gamma_noise(clean_lr.shape, looks=looks, seed=input_seed)
    if noise_correlation_scale > 0:
        input_noise = _correlate_unit_gamma(input_noise, noise_correlation_scale)
    noise_draws = []
    for replicate in range(reference_replicates):
        seed = ref_seed if reference_noise_seed is not None and replicate == 0 else derive_seed(f"phase-k:reference-noise:{group_id}:{reference_looks}:{replicate}")
        if seed == input_seed:
            raise ValueError("输入与参考散斑必须使用不同 seed")
        noise_draws.append(sample_gamma_noise(reference.shape, looks=reference_looks, seed=seed))
    reference_noise_draws = np.stack(noise_draws, axis=0)
    if reference_input_correlation > 0:
        input_up = np.repeat(np.repeat(input_noise, 2, axis=0), 2, axis=1)
        input_std = float(np.std(input_up, dtype=np.float64))
        ref_std = math.sqrt(1.0 / float(reference_looks))
        rho = float(reference_input_correlation)
        ratio = rho / math.sqrt(max(1.0 - rho * rho, 1e-12))
        alpha = ratio * ref_std / max(input_std + ratio * ref_std, 1e-12)
        reference_noise_draws = alpha * input_up[None] + (1.0 - alpha) * reference_noise_draws
        reference_noise_draws = (reference_noise_draws / reference_noise_draws.mean(axis=(1, 2), keepdims=True)).astype(np.float32)
    ref_noise = reference_noise_draws[0]
    noisy_targets = reference[None] * reference_noise_draws
    if reference_input_correlation > 0:
        expanded_input = np.broadcast_to(input_up, reference_noise_draws.shape[1:])
        correlation_empirical = float(np.corrcoef(expanded_input.ravel(), ref_noise.ravel())[0, 1])
    else:
        correlation_empirical = None
    return {
        **{key: value for key, value in scene.items() if key != "reference"},
        "reference": reference,
        "clean_lr": clean_lr,
        "input_noise": input_noise,
        "observation": (clean_lr * input_noise).astype(np.float32),
        "reference_noise": ref_noise,
        "reference_noise_draws": reference_noise_draws,
        "noisy_target_draws": noisy_targets.astype(np.float32),
        "noisy_target": noisy_targets.mean(axis=0, dtype=np.float64).astype(np.float32),
        "looks": int(looks),
        "psf_sigma": float(psf_sigma),
        "input_noise_seed": input_seed,
        "reference_looks": int(reference_looks),
        "reference_noise_seed": ref_seed,
        "noise_correlation_scale": float(noise_correlation_scale),
        "reference_replicates": int(reference_replicates),
        "reference_input_correlation": float(reference_input_correlation),
        "reference_noise_distribution": "gamma" if reference_input_correlation == 0 else "correlated_gamma_mixture",
        "reference_input_correlation_empirical": correlation_empirical,
        "intensity_scale": float(intensity_scale),
        "structure_scale": float(structure_scale),
    }


def materialize_cohort(
    role: str,
    *,
    count: int | None = None,
    target_mode: str = "clean",
    reference_replicates: int = 1,
    reference_input_correlation: float = 0.0,
    noise_correlation_scale: float | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """按固定 ID 生成内存 cohort；不写大数组到磁盘。"""
    group_ids = phase_k_group_ids(role)
    selected_count = len(group_ids) if count is None else int(count)
    if selected_count < 1 or selected_count > len(group_ids):
        raise ValueError("count 超出该角色的冻结 cohort 大小")
    if target_mode not in {"clean", "noisy", "multi_noisy_mean"}:
        raise ValueError("target_mode 必须是 clean、noisy 或 multi_noisy_mean")
    if target_mode == "multi_noisy_mean" and reference_replicates != 4:
        raise ValueError("multi_noisy_mean 固定使用四份独立 noisy target")
    if target_mode != "multi_noisy_mean" and reference_replicates != 1:
        raise ValueError("只有 multi_noisy_mean 允许 reference_replicates 大于 1")
    selected = group_ids[:selected_count]
    references = np.empty((selected_count, 1, HR_SIZE, HR_SIZE), dtype=np.float32)
    observations = np.empty((selected_count, 1, HR_SIZE // 2, HR_SIZE // 2), dtype=np.float32)
    targets = references if target_mode == "clean" else np.empty_like(references)
    looks = np.empty((selected_count,), dtype=np.int16)
    scene_types: list[str] = []
    scene_seeds: list[int] = []
    generator_modes: list[str] = []
    psf_sigmas: list[float] = []
    noise_correlation_scales: list[float] = []
    empirical_target_correlations: list[float | None] = []
    intensity_scales: list[float] = []
    structure_scales: list[float] = []
    for index, group_id in enumerate(selected):
        look = LOOKS_LEVELS[index % len(LOOKS_LEVELS)]
        sample = make_phase_k_sample(
            group_id, looks=look, reference_looks=4,
            reference_replicates=reference_replicates if target_mode == "multi_noisy_mean" else 1,
            reference_input_correlation=reference_input_correlation,
            noise_correlation_scale=noise_correlation_scale,
        )
        references[index, 0] = sample["reference"]
        observations[index, 0] = sample["observation"]
        if target_mode == "noisy":
            targets[index, 0] = sample["noisy_target"]
        elif target_mode == "multi_noisy_mean":
            targets[index, 0] = sample["noisy_target"]
        looks[index] = look
        scene_types.append(sample["scene_type"])
        scene_seeds.append(sample["scene_seed"])
        generator_modes.append(sample["generator_mode"])
        psf_sigmas.append(float(sample["psf_sigma"]))
        noise_correlation_scales.append(float(sample["noise_correlation_scale"]))
        empirical_target_correlations.append(sample["reference_input_correlation_empirical"])
        intensity_scales.append(float(sample["intensity_scale"]))
        structure_scales.append(float(sample["structure_scale"]))
    arrays = {
        "group_ids": np.asarray(selected, dtype=np.int64),
        "inputs": observations,
        "references": references,
        "targets": targets,
        "looks": looks,
        "psf_sigmas": np.asarray(psf_sigmas, dtype=np.float32),
        "noise_correlation_scales": np.asarray(noise_correlation_scales, dtype=np.float32),
        "reference_input_correlations_empirical": np.asarray([np.nan if value is None else value for value in empirical_target_correlations], dtype=np.float32),
        "intensity_scales": np.asarray(intensity_scales, dtype=np.float32),
        "structure_scales": np.asarray(structure_scales, dtype=np.float32),
    }
    digest = hashlib.sha256()
    for name in ("group_ids", "inputs", "references", "targets", "looks", "psf_sigmas", "noise_correlation_scales", "reference_input_correlations_empirical", "intensity_scales", "structure_scales"):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(arrays[name]).view(np.uint8))
    manifest = {
        "role": role, "count": selected_count, "target_mode": target_mode,
        "reference_replicates": int(reference_replicates),
        "group_id_start": int(selected[0]), "group_id_stop_exclusive": int(selected[-1]) + 1,
        "scene_types": scene_types, "scene_seeds": scene_seeds,
        "generator_modes": generator_modes, "looks": looks.astype(int).tolist(),
        "psf_sigmas": psf_sigmas, "noise_correlation_scales": noise_correlation_scales,
        "reference_input_correlation_requested": float(reference_input_correlation),
        "reference_input_correlations_empirical": empirical_target_correlations,
        "intensity_scales": intensity_scales, "structure_scales": structure_scales,
        "array_sha256": digest.hexdigest(), "test_set_accessed": False, "test_set_used": False,
    }
    return arrays, manifest
