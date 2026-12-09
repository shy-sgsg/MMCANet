"""新 namespace 下可复现的 Phase I 合成强度场与退化。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from scipy import ndimage

from experiments.phase_g_sar_jdsr_20261201 import task_a_data as phase_g_data

GENERATOR_VERSION = "phase_i_global_domain_six_scene_v1"
SEED_NAMESPACE = "phase-i-structure-speckle-v1"
HR_SIZE = 128
SCALE = 2
LOOKS_LEVELS = (1, 2, 4, 8)
SCENE_TYPES = (
    "uniform_slow",
    "step_edge",
    "isolated_bright",
    "clustered_bright",
    "oriented_texture",
    "complex_mixed",
)
PHASE_I_GROUP_RANGES: dict[str, tuple[int, int]] = {
    "train": (10_000_000, 10_008_192),
    "selection": (20_000_000, 20_000_256),
    "i0_diagnostic": (30_000_000, 30_000_384),
    "diagnostic": (31_000_000, 31_000_256),
    "screen": (40_000_000, 40_000_512),
    "final_independent": (50_000_000, 50_000_512),
    "i1_train_v2": (110_000_000, 110_008_192),
    "i1_selection_v2": (120_000_000, 120_000_256),
    "i1_diagnostic_v2": (130_000_000, 130_000_256),
    "i1_screen_v2": (140_000_000, 140_000_512),
    "i1_final_v2": (150_000_000, 150_000_512),
    "jr6_train": (210_000_000, 210_008_192),
    "jr6_selection": (220_000_000, 220_000_256),
    "screen_same_generator": (230_000_000, 230_000_512),
    "screen_second_generator": (240_000_000, 240_000_512),
}


def derive_seed(key: str) -> int:
    if not isinstance(key, str) or not key:
        raise ValueError("seed key must be a non-empty string")
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little") & ((1 << 63) - 1)


def group_role(group_id: int) -> str | None:
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id must be an integer")
    for role, (start, stop) in PHASE_I_GROUP_RANGES.items():
        if start <= int(group_id) < stop:
            return role
    return None


def _scene_type(group_id: int) -> str:
    return SCENE_TYPES[(int(group_id) - 1) % len(SCENE_TYPES)]


def stratified_generator_modes(group_ids: Iterable[int]) -> dict[int, str]:
    """Balance both generator mechanisms within each scene type and overall."""
    ids = [int(group_id) for group_id in group_ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("group_ids must be non-empty and unique")
    by_type: dict[str, list[int]] = {scene_type: [] for scene_type in SCENE_TYPES}
    for group_id in ids:
        by_type[_scene_type(group_id)].append(group_id)
    ordered = {scene_type: sorted(values) for scene_type, values in by_type.items()}
    odd_types = [scene_type for scene_type in SCENE_TYPES if len(ordered[scene_type]) % 2]
    phase_extra_count = len(ids) // 2 - sum(len(values) // 2 for values in ordered.values())
    phase_extra_types = set(odd_types[:phase_extra_count])
    modes: dict[int, str] = {}
    for scene_type, values in ordered.items():
        phase_count = len(values) // 2 + (scene_type in phase_extra_types)
        phase_positions = set(range(0, len(values), 2))
        if len(phase_positions) > phase_count:
            phase_positions.remove(max(phase_positions))
        elif len(phase_positions) < phase_count:
            phase_positions.add(len(values) - 1)
        for index, group_id in enumerate(values):
            modes[group_id] = "phase_g_port" if index in phase_positions else "independent"
    return modes


def select_balanced_group_subset(
    group_ids: Iterable[int],
    generator_modes: Mapping[int, str],
    count: int,
) -> list[int]:
    """Select a deterministic subset balanced across six scene types × two generators."""
    ids = [int(group_id) for group_id in group_ids]
    if isinstance(count, bool) or not isinstance(count, int) or count < len(SCENE_TYPES) * 2 or count > len(ids):
        raise ValueError("cannot construct a balanced subset for the requested count")
    if not ids or len(set(ids)) != len(ids) or any(group_id not in generator_modes for group_id in ids):
        raise ValueError("cannot construct a balanced subset from invalid group IDs")
    mode_names = ("phase_g_port", "independent")
    by_cell: dict[tuple[str, str], list[int]] = {
        (scene_type, mode): [] for scene_type in SCENE_TYPES for mode in mode_names
    }
    for group_id in ids:
        mode = generator_modes[group_id]
        if mode not in mode_names:
            raise ValueError("cannot construct a balanced subset with an unknown generator mode")
        by_cell[(_scene_type(group_id), mode)].append(group_id)
    for values in by_cell.values():
        values.sort()
    base, remainder = divmod(count, len(by_cell))
    if remainder > len(SCENE_TYPES) * len(mode_names):
        raise ValueError("cannot construct a balanced subset across the requested strata")
    extras_by_mode = {
        mode_names[0]: (remainder + 1) // 2,
        mode_names[1]: remainder // 2,
    }
    extra_types_by_mode: dict[str, set[str]] = {}
    for mode in mode_names:
        eligible = [scene_type for scene_type in SCENE_TYPES if len(by_cell[(scene_type, mode)]) > base]
        quota = extras_by_mode[mode]
        if len(eligible) < quota:
            raise ValueError("cannot construct a balanced subset because a stratum is too small")
        extra_types_by_mode[mode] = set(eligible[:quota])
    selected: list[int] = []
    for mode in mode_names:
        extra_types = extra_types_by_mode[mode]
        for scene_type in SCENE_TYPES:
            needed = base + (scene_type in extra_types)
            selected.extend(by_cell[(scene_type, mode)][:needed])
    return sorted(selected)


def _bright_components(
    rng: np.random.Generator,
    size: int,
    *,
    clustered: bool,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    design = np.full((size, size), 0.07, dtype=np.float32)
    regions: list[dict[str, float]] = []
    if clustered:
        cluster_count = int(rng.integers(2, 5))
        for _ in range(cluster_count):
            cx, cy = rng.uniform(8, size - 8, size=2)
            for _ in range(int(rng.integers(2, 6))):
                px = float(np.clip(cx + rng.normal(0, 4.0), 1, size - 2))
                py = float(np.clip(cy + rng.normal(0, 4.0), 1, size - 2))
                sigma = float(rng.uniform(0.7, 2.8))
                amplitude = float(rng.uniform(0.18, 0.68))
                design += amplitude * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * sigma**2))
                regions.append({"x": px, "y": py, "sigma": sigma, "amplitude": amplitude})
    else:
        point_count = int(rng.integers(3, 9))
        for _ in range(point_count):
            px, py = rng.uniform(3, size - 3, size=2)
            sigma = float(rng.uniform(0.55, 2.5))
            amplitude = float(rng.uniform(0.28, 0.82))
            design += amplitude * np.exp(-((xx - px) ** 2 + (yy - py) ** 2) / (2 * sigma**2))
            regions.append({"x": float(px), "y": float(py), "sigma": sigma, "amplitude": amplitude})
    return design, regions


def _texture(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    field = np.zeros((size, size), dtype=np.float32)
    weights: list[float] = []
    waves: list[np.ndarray] = []
    for _ in range(int(rng.integers(4, 9))):
        frequency = float(rng.uniform(1.0, 14.0))
        angle = float(rng.uniform(0.0, np.pi))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        weight = float(rng.uniform(0.15, 1.0) / (frequency**0.35))
        coordinate = xx * np.cos(angle) + yy * np.sin(angle)
        waves.append(np.sin(2 * np.pi * frequency * coordinate / size + phase))
        weights.append(weight)
    denominator = sum(weights)
    for weight, wave in zip(weights, waves):
        field += (weight / denominator) * wave
    return field


def _historical_structure_field(
    rng: np.random.Generator,
    scene_type: str,
    size: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Port Phase G structure families with a fixed tanh mapping, never per-image min–max."""
    regions: list[dict[str, float]] = []
    if scene_type == "uniform_slow":
        base = rng.uniform(0.2, 0.8)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        field = base + 0.18 * (xx / max(size - 1, 1) - 0.5) + 0.15 * (yy / max(size - 1, 1) - 0.5)
        field += ndimage.gaussian_filter(rng.normal(0, 0.2, (size, size)).astype(np.float32), sigma=10) * 0.2
    elif scene_type == "step_edge":
        field = phase_g_data._geometry_field(rng, size)
        yy, xx = np.mgrid[0:size, 0:size]
        angle = float(rng.uniform(0, np.pi))
        offset = float(rng.uniform(-size * 0.2, size * 0.2))
        edge = xx * np.cos(angle) + yy * np.sin(angle) > size * 0.5 + offset
        field += edge.astype(np.float32) * rng.uniform(0.2, 0.5)
    elif scene_type == "isolated_bright":
        field, regions = _bright_components(rng, size, clustered=False)
    elif scene_type == "clustered_bright":
        field, regions = _bright_components(rng, size, clustered=True)
    elif scene_type == "oriented_texture":
        field = phase_g_data._multiscale_field(rng, size)
    else:
        field = 0.55 * phase_g_data._geometry_field(rng, size) + 0.45 * phase_g_data._multiscale_field(rng, size)
        point_field, regions = _bright_components(rng, size, clustered=True)
        field = field + 0.2 * point_field
    return np.asarray(field, dtype=np.float32), regions


def _independent_structure_field(
    rng: np.random.Generator,
    scene_type: str,
    size: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    regions: list[dict[str, float]] = []
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if scene_type == "uniform_slow":
        field = 0.5 + rng.uniform(-0.12, 0.12) * (xx / (size - 1) - 0.5)
        field += rng.uniform(-0.12, 0.12) * (yy / (size - 1) - 0.5)
        field += ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), sigma=float(rng.uniform(5, 16))) * 0.07
    elif scene_type == "step_edge":
        angle = float(rng.uniform(0, np.pi))
        offset = float(rng.uniform(-0.25, 0.25)) * size
        distance = (xx - size / 2) * np.cos(angle) + (yy - size / 2) * np.sin(angle) - offset
        width = float(rng.uniform(0.5, 4.0))
        field = 0.23 + 0.58 / (1.0 + np.exp(-distance / width))
        # A second partially overlapping edge makes compound boundaries.
        if rng.random() < 0.6:
            angle2 = angle + rng.uniform(-0.5, 0.5)
            d2 = (xx - size * 0.5) * np.cos(angle2) + (yy - size * 0.5) * np.sin(angle2)
            field += (d2 > rng.uniform(-15, 15)).astype(np.float32) * rng.uniform(-0.08, 0.12)
    elif scene_type == "isolated_bright":
        field, regions = _bright_components(rng, size, clustered=False)
    elif scene_type == "clustered_bright":
        field, regions = _bright_components(rng, size, clustered=True)
    elif scene_type == "oriented_texture":
        texture = _texture(rng, size)
        field = 0.5 + float(rng.uniform(0.18, 0.37)) * texture
        if rng.random() < 0.5:
            angle = float(rng.uniform(0, np.pi))
            band = np.sin((xx * np.cos(angle) + yy * np.sin(angle)) * np.pi / rng.uniform(8, 24))
            field += 0.08 * band
    else:
        smooth = ndimage.gaussian_filter(rng.normal(0, 1, (size, size)).astype(np.float32), sigma=float(rng.uniform(2, 9)))
        smooth = np.tanh(smooth * 1.5)
        angle = float(rng.uniform(0, np.pi))
        distance = (xx - size / 2) * np.cos(angle) + (yy - size / 2) * np.sin(angle)
        edge = np.tanh(distance / rng.uniform(1, 5))
        texture = _texture(rng, size)
        field = 0.45 + 0.17 * smooth + 0.16 * edge + 0.15 * texture
        point_field, regions = _bright_components(rng, size, clustered=True)
        field += 0.24 * point_field
    return np.asarray(field, dtype=np.float32), regions


def make_phase_i_scene(
    group_id: int,
    *,
    generator_mode: str = "independent",
    size: int = HR_SIZE,
) -> dict[str, Any]:
    if group_role(group_id) is None:
        raise ValueError(f"group_id {group_id} is outside the Phase I namespace")
    if isinstance(size, bool) or not isinstance(size, int) or size < 32 or size % SCALE:
        raise ValueError("size must be an even integer >=32")
    if generator_mode not in {"phase_g_port", "independent"}:
        raise ValueError("generator_mode must be 'phase_g_port' or 'independent'")
    scene_seed = derive_seed(f"{SEED_NAMESPACE}:scene:{int(group_id)}:{generator_mode}:{size}")
    rng = np.random.default_rng(scene_seed)
    scene_type = _scene_type(group_id)
    if generator_mode == "phase_g_port":
        field, bright_regions = _historical_structure_field(rng, scene_type, size)
        mapped = 0.5 + 0.44 * np.tanh(field / 2.5)
    else:
        field, bright_regions = _independent_structure_field(rng, scene_type, size)
        # Fixed, predeclared affine intensity transform; no image-wise extrema are used.
        scene_offset = float(rng.uniform(0.025, 0.15))
        scene_gain = float(rng.uniform(0.75, 1.05))
        mapped = scene_offset + scene_gain * field
    reference = np.clip(mapped, 0.01, 0.99).astype(np.float32)
    if not np.isfinite(reference).all() or float(reference.max() - reference.min()) <= 1e-6:
        raise ValueError("generated scene is non-finite or constant")
    return {
        "group_id": int(group_id),
        "reference_role": group_role(group_id),
        "scene_seed": int(scene_seed),
        "scene_type": scene_type,
        "generator_mode": generator_mode,
        "generator_version": GENERATOR_VERSION,
        "reference": reference,
        "bright_regions": bright_regions,
    }


def sample_gamma_noise(shape: tuple[int, ...], *, looks: int, seed: int) -> np.ndarray:
    if isinstance(looks, (bool, np.bool_)) or not isinstance(looks, (int, np.integer)) or int(looks) < 1:
        raise ValueError("looks must be a positive integer")
    looks = int(looks)
    if not shape or any(isinstance(v, bool) or int(v) < 1 for v in shape):
        raise ValueError("shape must contain positive dimensions")
    return np.random.default_rng(int(seed)).gamma(shape=looks, scale=1.0 / looks, size=shape).astype(np.float32)


def make_phase_i_sample(
    group_id: int,
    *,
    looks: int = 4,
    noise_seed: int | None = None,
    generator_mode: str = "independent",
    size: int = HR_SIZE,
) -> dict[str, Any]:
    scene = make_phase_i_scene(group_id, generator_mode=generator_mode, size=size)
    reference = scene["reference"]
    kernel = phase_g_data.gaussian_psf()
    clean_lr = phase_g_data.area_downsample2(phase_g_data.blur_reflect(reference, kernel))
    seed = derive_seed(f"{SEED_NAMESPACE}:noise:{group_id}:L={looks}") if noise_seed is None else int(noise_seed)
    speckle = sample_gamma_noise(clean_lr.shape, looks=looks, seed=seed)
    return {
        **scene,
        "clean_lr": clean_lr,
        "looks": looks,
        "noise_seed": seed,
        "speckle": speckle,
        "observation": (clean_lr * speckle).astype(np.float32),
    }


def torch_forward_operator(image: Any) -> Any:
    """Torch HR→LR operator matching the frozen reflect/PSF/area implementation."""
    import torch
    import torch.nn.functional as functional

    if not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[1] != 1:
        raise ValueError("image must have shape [B,1,H,W]")
    if not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("image must be finite floating point")
    if image.shape[-2] < 4 or image.shape[-1] < 4 or image.shape[-2] % 2 or image.shape[-1] % 2:
        raise ValueError("image spatial dimensions must be even and >=4")
    kernel = torch.as_tensor(phase_g_data.gaussian_psf(), dtype=image.dtype, device=image.device)[None, None]
    blurred = functional.conv2d(functional.pad(image, (2, 2, 2, 2), mode="reflect"), kernel)
    return functional.avg_pool2d(blurred, kernel_size=2, stride=2)


def array_sha256(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f4"))
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def write_scene_bank(
    path: str | Path,
    group_ids: Iterable[int],
    *,
    generator_modes: Mapping[int, str] | None = None,
    size: int = HR_SIZE,
) -> dict[str, Any]:
    """Create-only `.npy` bank and JSON scene manifest for a frozen role cohort."""
    destination = Path(path)
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    if destination.exists() or manifest_path.exists():
        raise FileExistsError(destination if destination.exists() else manifest_path)
    ids = [int(group_id) for group_id in group_ids]
    if not ids or len(set(ids)) != len(ids) or any(group_role(group_id) is None for group_id in ids):
        raise ValueError("group_ids must be non-empty, unique Phase I ids")
    destination.parent.mkdir(parents=True, exist_ok=True)
    bank = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=(len(ids), 1, size, size))
    records: list[dict[str, Any]] = []
    for index, group_id in enumerate(ids):
        mode = generator_modes[group_id] if generator_modes is not None else ("phase_g_port" if group_id % 2 == 0 else "independent")
        scene = make_phase_i_scene(group_id, generator_mode=mode, size=size)
        bank[index, 0] = scene["reference"]
        records.append({
            "group_id": group_id,
            "role": scene["reference_role"],
            "scene_type": scene["scene_type"],
            "generator_mode": mode,
            "scene_seed": scene["scene_seed"],
            "reference_sha256": array_sha256(scene["reference"]),
            "bright_regions": scene["bright_regions"],
        })
    bank.flush()
    del bank
    bank_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "generator_version": GENERATOR_VERSION,
        "seed_namespace": SEED_NAMESPACE,
        "image_size": [size, size],
        "records": records,
        "bank_path": str(destination),
        "bank_sha256": bank_hash,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    with manifest_path.open("xb") as stream:
        stream.write(payload)
    return manifest


def write_fixed_noise_bank(
    path: str | Path,
    group_ids: Iterable[int],
    *,
    looks_levels: Iterable[int] = LOOKS_LEVELS,
    size: int = HR_SIZE,
) -> dict[str, Any]:
    """Create-only fixed Gamma realizations, indexed by scene and looks level."""
    destination = Path(path)
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    if destination.exists() or manifest_path.exists():
        raise FileExistsError(destination if destination.exists() else manifest_path)
    ids = [int(group_id) for group_id in group_ids]
    raw_levels = tuple(looks_levels)
    if any(isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer)) for level in raw_levels):
        raise ValueError("looks_levels must contain positive integers")
    levels = tuple(int(level) for level in raw_levels)
    if not ids or len(set(ids)) != len(ids) or any(group_role(group_id) is None for group_id in ids):
        raise ValueError("group_ids must be non-empty, unique Phase I ids")
    if not levels or any(level < 1 for level in levels) or len(set(levels)) != len(levels):
        raise ValueError("looks_levels must be a non-empty set of unique positive integers")
    if size < 32 or size % 2:
        raise ValueError("size must be an even integer >=32")
    destination.parent.mkdir(parents=True, exist_ok=True)
    lr_size = size // 2
    bank = np.lib.format.open_memmap(
        destination,
        mode="w+",
        dtype=np.float32,
        shape=(len(ids), len(levels), 1, lr_size, lr_size),
    )
    records: list[dict[str, Any]] = []
    for row, group_id in enumerate(ids):
        for look_index, look in enumerate(levels):
            seed = derive_seed(f"{SEED_NAMESPACE}:fixed-speckle:{group_id}:L={look}")
            values = sample_gamma_noise((lr_size, lr_size), looks=look, seed=seed)
            bank[row, look_index, 0] = values
            records.append({
                "group_id": group_id,
                "looks": look,
                "noise_seed": seed,
                "noise_sha256": array_sha256(values),
            })
    bank.flush()
    del bank
    bank_hash = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "noise_model": "Gamma(shape=L, scale=1/L)",
        "looks_levels": list(levels),
        "group_ids": ids,
        "records": records,
        "bank_path": str(destination),
        "bank_sha256": bank_hash,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    with manifest_path.open("xb") as stream:
        stream.write(payload)
    return manifest
