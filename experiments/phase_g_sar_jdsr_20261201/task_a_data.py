"""可重复生成 Phase G Task A 合成强度数据。"""
from __future__ import annotations

import hashlib
import csv
from typing import Any
from pathlib import Path

import numpy as np


SCENE_TYPES = (
    "piecewise_regions",
    "continuous_geometry",
    "multiscale_texture",
    "sparse_bright_points",
    "mixed_structures",
)
BASELINE_GROUPS = 768
TOTAL_GROUPS = 960
HR_SIZE = 64
SCALE = 2
LOOKS = (1, 4)
_MASK64 = (1 << 64) - 1


def _splitmix64(state: int) -> int:
    """Return a stable 64-bit SplitMix64 output for an integer state."""
    value = (int(state) + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def derive_seed(key: str) -> int:
    """Map a protocol key to a stable, process-independent 64-bit seed."""
    if not isinstance(key, str) or not key:
        raise ValueError("seed key must be a non-empty string")
    prefix = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")
    return _splitmix64(prefix)


def group_role(group_id: int) -> str:
    """Return the frozen split role for a Phase G Task A group id."""
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id must be an integer")
    if not 0 <= int(group_id) < TOTAL_GROUPS:
        raise ValueError(f"group_id must be in [0, {TOTAL_GROUPS - 1}]")
    index = int(group_id)
    if index < 512:
        return "train"
    if index < 576:
        return "selection"
    if index < 640:
        return "diagnostic"
    if index < BASELINE_GROUPS:
        return "screen"
    if index < 832:
        return "replication_selection"
    return "replication_confirmation"


def group_scene_type(group_id: int) -> str:
    group_role(group_id)
    return SCENE_TYPES[int(group_id) % len(SCENE_TYPES)]


def _normalize_scene(field: np.ndarray) -> np.ndarray:
    values = np.asarray(field, dtype=np.float64)
    low = float(values.min())
    high = float(values.max())
    if not np.isfinite(values).all() or high - low <= 1e-12:
        raise ValueError("generated scene field must be finite and non-constant")
    scaled = (values - low) / (high - low)
    return (0.02 + 0.96 * scaled).astype(np.float32)


def _piecewise_field(rng: np.random.Generator, size: int) -> np.ndarray:
    rows = np.linspace(0, size, int(rng.integers(3, 7)), dtype=int)
    cols = np.linspace(0, size, int(rng.integers(3, 7)), dtype=int)
    field = np.zeros((size, size), dtype=np.float32)
    for y0, y1 in zip(rows[:-1], rows[1:]):
        for x0, x1 in zip(cols[:-1], cols[1:]):
            field[y0:y1, x0:x1] = rng.uniform(0.0, 1.0)
    return field + rng.normal(0.0, 0.025, (size, size)).astype(np.float32)


def _geometry_field(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    xx /= max(size - 1, 1)
    yy /= max(size - 1, 1)
    field = 0.18 + 0.26 * xx + 0.16 * yy
    for _ in range(5):
        cx, cy = rng.uniform(0.12, 0.88, size=2)
        rx, ry = rng.uniform(0.08, 0.32, size=2)
        angle = rng.uniform(0.0, np.pi)
        dx, dy = xx - cx, yy - cy
        along = dx * np.cos(angle) + dy * np.sin(angle)
        across = -dx * np.sin(angle) + dy * np.cos(angle)
        shape = (along / rx) ** 2 + (across / ry) ** 2 <= 1.0
        field += shape.astype(np.float32) * rng.uniform(-0.35, 0.5)
    return field


def _multiscale_field(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    field = np.zeros((size, size), dtype=np.float32)
    for frequency in (1, 2, 4, 8, 12):
        angle = rng.uniform(0.0, 2.0 * np.pi)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        coordinate = xx * np.cos(angle) + yy * np.sin(angle)
        amplitude = 1.0 / (frequency**0.8)
        field += amplitude * np.sin(2.0 * np.pi * frequency * coordinate / size + phase)
    return field + rng.normal(0.0, 0.08, (size, size)).astype(np.float32)


def _bright_point_field(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    field = 0.15 + rng.normal(0.0, 0.025, (size, size)).astype(np.float32)
    for _ in range(int(rng.integers(2, 8))):
        cx, cy = rng.uniform(0, size, size=2)
        sigma = rng.uniform(0.5, 2.2)
        strength = rng.uniform(0.5, 1.5)
        field += strength * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    return field


def generate_scene(group_id: int, size: int = HR_SIZE) -> np.ndarray:
    """Generate one normalized HR reference scene with a fixed group seed."""
    group_role(group_id)
    if isinstance(size, bool) or not isinstance(size, int) or size < 16 or size % SCALE:
        raise ValueError("size must be an even integer of at least 16")
    seed = derive_seed(f"phase-g-task-a-v1:group:{int(group_id):04d}")
    rng = np.random.default_rng(seed)
    scene_type = group_scene_type(group_id)
    if scene_type == "piecewise_regions":
        field = _piecewise_field(rng, size)
    elif scene_type == "continuous_geometry":
        field = _geometry_field(rng, size)
    elif scene_type == "multiscale_texture":
        field = _multiscale_field(rng, size)
    elif scene_type == "sparse_bright_points":
        field = _bright_point_field(rng, size)
    else:
        field = 0.55 * _geometry_field(rng, size) + 0.45 * _multiscale_field(rng, size)
    return _normalize_scene(field)


def gaussian_psf(size: int = 5, sigma: float = 0.65) -> np.ndarray:
    if size != 5 or sigma != 0.65:
        raise ValueError("Task A v1 freezes a 5x5 Gaussian PSF with sigma 0.65 HR pixels")
    coordinates = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    one_d = np.exp(-(coordinates**2) / (2.0 * sigma**2))
    kernel = np.outer(one_d, one_d)
    kernel /= kernel.sum(dtype=np.float64)
    return kernel.astype(np.float32)


def blur_reflect(image: np.ndarray, kernel: np.ndarray | None = None) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError("blur input must be a finite 2D image")
    source = source.astype(np.float32, copy=False)
    kernel = gaussian_psf() if kernel is None else np.asarray(kernel, dtype=np.float32)
    if kernel.shape != (5, 5) or not np.isfinite(kernel).all() or not np.isclose(kernel.sum(), 1.0, atol=1e-6):
        raise ValueError("PSF must be a finite normalized 5x5 kernel")
    if min(source.shape) <= 2:
        raise ValueError("reflect blur requires both image dimensions greater than 2")
    padded = np.pad(source, ((2, 2), (2, 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
    return np.einsum("ijab,ab->ij", windows, kernel, optimize=True).astype(np.float32)


def area_downsample2(image: np.ndarray) -> np.ndarray:
    source = np.asarray(image)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError("area downsample input must be a finite 2D image")
    height, width = source.shape
    if height % 2 or width % 2:
        raise ValueError("area downsample dimensions must be divisible by 2")
    return source.astype(np.float32, copy=False).reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3), dtype=np.float32)


def sample_gamma_speckle(shape: tuple[int, ...], looks: int, seed: int) -> np.ndarray:
    if not shape or any(int(dim) < 1 for dim in shape):
        raise ValueError("speckle shape must contain positive dimensions")
    if isinstance(looks, bool) or not isinstance(looks, (int, np.integer)) or int(looks) not in LOOKS:
        raise ValueError("Task A v1 supports looks L in {1, 4}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    looks = int(looks)
    noise = np.random.default_rng(int(seed)).gamma(shape=looks, scale=1.0 / looks, size=shape)
    return noise.astype(np.float32)


def make_degraded_sample(group_id: int, looks: int = 4) -> dict[str, Any]:
    """Return a fixed x, z, Gamma realization, and unclipped LR observation y."""
    reference = generate_scene(group_id)
    clean_lr = area_downsample2(blur_reflect(reference, gaussian_psf()))
    noise_seed = derive_seed(f"phase-g-task-a-v1:noise:{int(group_id):04d}:L={int(looks)}")
    speckle = sample_gamma_speckle(clean_lr.shape, looks=looks, seed=noise_seed)
    observation = (clean_lr * speckle).astype(np.float32)
    return {
        "group_id": int(group_id),
        "role": group_role(group_id),
        "scene_type": group_scene_type(group_id),
        "scene_seed": derive_seed(f"phase-g-task-a-v1:group:{int(group_id):04d}"),
        "noise_seed": noise_seed,
        "looks": int(looks),
        "reference": reference,
        "clean_lr": clean_lr,
        "speckle": speckle,
        "observation": observation,
    }


def _array_sha256(array: np.ndarray) -> str:
    """Hash the canonical contiguous little-endian float32 representation."""
    canonical = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def write_input_manifest(
    path: str | Path,
    group_ids: list[int] | tuple[int, ...] | None = None,
    looks_levels: list[int] | tuple[int, ...] = LOOKS,
) -> dict[str, Any]:
    """Write immutable per-group hashes for x, z, Gamma noise and noisy LR y.

    Hashes cover C-order little-endian float32 arrays before any display
    conversion. Group rows and looks are written in ascending order so the
    manifest bytes are stable across processes.
    """
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    selected_groups = list(range(BASELINE_GROUPS)) if group_ids is None else list(group_ids)
    if not selected_groups:
        raise ValueError("group_ids must not be empty")
    for group_id in selected_groups:
        group_role(group_id)
    if len(set(int(group_id) for group_id in selected_groups)) != len(selected_groups):
        raise ValueError("group_ids must be unique")
    selected_looks = list(looks_levels)
    if not selected_looks:
        raise ValueError("looks_levels must not be empty")
    if any(
        isinstance(looks, bool)
        or not isinstance(looks, (int, np.integer))
        or int(looks) not in LOOKS
        for looks in selected_looks
    ):
        raise ValueError(f"looks_levels must be selected from {LOOKS}")
    if len(set(int(looks) for looks in selected_looks)) != len(selected_looks):
        raise ValueError("looks_levels must be unique")

    rows: list[dict[str, Any]] = []
    for group_id in sorted(int(value) for value in selected_groups):
        for looks in sorted(int(value) for value in selected_looks):
            sample = make_degraded_sample(group_id, looks)
            rows.append(
                {
                    "group_id": group_id,
                    "role": sample["role"],
                    "scene_type": sample["scene_type"],
                    "looks": looks,
                    "scene_seed": sample["scene_seed"],
                    "noise_seed": sample["noise_seed"],
                    "x_reference_sha256": _array_sha256(sample["reference"]),
                    "z_clean_lr_sha256": _array_sha256(sample["clean_lr"]),
                    "n_gamma_sha256": _array_sha256(sample["speckle"]),
                    "y_noisy_lr_sha256": _array_sha256(sample["observation"]),
                }
            )

    fieldnames = list(rows[0])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    payload = destination.read_bytes()
    return {
        "path": str(destination),
        "rows": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "array_hash_encoding": "C-order little-endian float32 before display conversion",
    }
