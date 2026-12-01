"""Phase H 新命名空间数据；复用 Phase G 固定退化实现。"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from experiments.phase_g_sar_jdsr_20261201 import task_a_data as phase_g_data
from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import high_intensity_pixel_roi


GENERATOR_VERSION = "phase_h_same_generator_v1"
SEED_NAMESPACE = "phase-h-task-a-v1"
PHASE_H_GROUP_RANGES = {
    "train": (200000, 200512),
    "selection": (200512, 200576),
    "diagnostic": (200576, 200640),
    # Extend only the evaluation ID namespace for the frozen SwinIR addendum;
    # original H1 IDs and generated tensors remain unchanged.
    "evaluation": (200640, 200896),
}
SCENE_TYPES = phase_g_data.SCENE_TYPES
HR_SIZE = phase_g_data.HR_SIZE
LOOKS = phase_g_data.LOOKS


def phase_h_group_role(group_id: int) -> str:
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id 必须为整数")
    index = int(group_id)
    for role, (start, stop) in PHASE_H_GROUP_RANGES.items():
        if start <= index < stop:
            return role
    raise ValueError(f"Phase H group_id {index} 不在冻结的 H1 组范围内")


def phase_g_generator_source_sha256() -> str:
    path = Path(phase_g_data.__file__).resolve()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phase_h_source_hashes() -> dict[str, str]:
    phase_h_path = Path(__file__).resolve()
    phase_g_path = Path(phase_g_data.__file__).resolve()
    return {
        "phase_h_data_sha256": hashlib.sha256(phase_h_path.read_bytes()).hexdigest(),
        "phase_g_generator_degradation_sha256": hashlib.sha256(phase_g_path.read_bytes()).hexdigest(),
    }


def sample_phase_h_speckle(
    shape: tuple[int, ...],
    *,
    looks: int,
    seed: int,
) -> np.ndarray:
    """使用原 Task A Gamma(L, rate=L) 实现生成全新 H namespace 噪声。"""
    return phase_g_data.sample_gamma_speckle(shape, looks=looks, seed=seed)


def _bright_point_field_with_parameters(
    rng: np.random.Generator,
    size: int,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    field = 0.15 + rng.normal(0.0, 0.025, (size, size)).astype(np.float32)
    parameters: list[dict[str, float]] = []
    for _ in range(int(rng.integers(2, 8))):
        cx, cy = rng.uniform(0, size, size=2)
        sigma = rng.uniform(0.5, 2.2)
        strength = rng.uniform(0.5, 1.5)
        field += strength * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
        parameters.append(
            {
                "cx": float(cx),
                "cy": float(cy),
                "sigma": float(sigma),
                "strength": float(strength),
            }
        )
    return field, parameters


def _generator_point_mask(
    shape: tuple[int, int],
    parameters: Iterable[dict[str, float]],
) -> np.ndarray:
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    mask = np.zeros(shape, dtype=bool)
    for point in parameters:
        cx, cy, sigma = float(point["cx"]), float(point["cy"]), float(point["sigma"])
        mask |= (xx - cx) ** 2 + (yy - cy) ** 2 <= (2.0 * sigma) ** 2
    return mask


def _generate_scene(group_id: int, size: int) -> tuple[np.ndarray, list[dict[str, float]]]:
    role = phase_h_group_role(group_id)
    if isinstance(size, bool) or not isinstance(size, int) or size < 16 or size % phase_g_data.SCALE:
        raise ValueError("size 必须为可被 2 整除且至少为 16 的整数")
    seed = phase_g_data.derive_seed(f"{SEED_NAMESPACE}:group:{int(group_id):06d}")
    rng = np.random.default_rng(seed)
    scene_type = SCENE_TYPES[int(group_id) % len(SCENE_TYPES)]
    point_parameters: list[dict[str, float]] = []
    if scene_type == "piecewise_regions":
        field = phase_g_data._piecewise_field(rng, size)
    elif scene_type == "continuous_geometry":
        field = phase_g_data._geometry_field(rng, size)
    elif scene_type == "multiscale_texture":
        field = phase_g_data._multiscale_field(rng, size)
    elif scene_type == "sparse_bright_points":
        field, point_parameters = _bright_point_field_with_parameters(rng, size)
    else:
        field = 0.55 * phase_g_data._geometry_field(rng, size) + 0.45 * phase_g_data._multiscale_field(rng, size)
    return phase_g_data._normalize_scene(field), point_parameters


def make_phase_h_sample(
    group_id: int,
    looks: int = 4,
    generator_version: str = GENERATOR_VERSION,
) -> dict[str, Any]:
    """生成一组 H1 HR 参考、固定退化输入和 generator-defined ROI。"""
    if generator_version != GENERATOR_VERSION:
        raise ValueError(f"不支持的 H1 generator_version：{generator_version}")
    role = phase_h_group_role(group_id)
    group_id = int(group_id)
    reference, point_parameters = _generate_scene(group_id, HR_SIZE)
    clean_lr = phase_g_data.area_downsample2(
        phase_g_data.blur_reflect(reference, phase_g_data.gaussian_psf())
    )
    scene_seed = phase_g_data.derive_seed(f"{SEED_NAMESPACE}:group:{group_id:06d}")
    noise_seed = phase_g_data.derive_seed(f"{SEED_NAMESPACE}:noise:{group_id:06d}:L={int(looks)}")
    speckle = sample_phase_h_speckle(clean_lr.shape, looks=looks, seed=noise_seed)
    observation = (clean_lr * speckle).astype(np.float32)
    return {
        "group_id": group_id,
        "role": role,
        "scene_type": SCENE_TYPES[group_id % len(SCENE_TYPES)],
        "generator_version": generator_version,
        "scene_seed": scene_seed,
        "noise_seed": noise_seed,
        "looks": int(looks),
        "reference": reference,
        "clean_lr": clean_lr,
        "speckle": speckle,
        "observation": observation,
        "point_parameters": point_parameters,
        "generator_point_mask": _generator_point_mask(reference.shape, point_parameters),
    }


def _array_sha256(array: np.ndarray, *, dtype: str = "<f4") -> str:
    canonical = np.ascontiguousarray(np.asarray(array, dtype=dtype))
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _mask_sha256(mask: np.ndarray) -> str:
    canonical = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
    payload = f"{canonical.shape[0]}x{canonical.shape[1]}:".encode("ascii") + canonical.tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def write_phase_h_manifest(
    path: str | Path,
    group_ids: list[int] | tuple[int, ...],
    looks_levels: list[int] | tuple[int, ...],
    *,
    role: str,
    mask_manifest_path: str | Path | None = None,
    samples: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Create-only 写入 Phase H 输入与生成器 mask 的逐组 hash 清单。"""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    mask_destination = None if mask_manifest_path is None else Path(mask_manifest_path)
    if mask_destination is not None and mask_destination.exists():
        raise FileExistsError(mask_destination)
    if role not in PHASE_H_GROUP_RANGES:
        raise ValueError(f"未知 Phase H split role：{role}")
    selected_groups = list(group_ids)
    if not selected_groups or len({int(value) for value in selected_groups}) != len(selected_groups):
        raise ValueError("group_ids 必须非空且唯一")
    if any(phase_h_group_role(value) != role for value in selected_groups):
        raise ValueError("group_ids 中存在与 role 不匹配的分组")
    selected_looks = list(looks_levels)
    if not selected_looks or len(set(selected_looks)) != len(selected_looks):
        raise ValueError("looks_levels 必须非空且唯一")
    if any(isinstance(value, bool) or value not in LOOKS for value in selected_looks):
        raise ValueError(f"looks_levels 必须属于 {LOOKS}")
    expected_sample_keys = {
        (int(group_id), int(looks))
        for group_id in selected_groups
        for looks in selected_looks
    }
    if samples is not None and set(samples) != expected_sample_keys:
        raise ValueError("预生成 samples 必须精确覆盖 manifest 的 group_id/looks 组合")

    rows: list[dict[str, Any]] = []
    mask_rows: list[dict[str, Any]] = []
    for group_id in sorted(int(value) for value in selected_groups):
        for looks in sorted(int(value) for value in selected_looks):
            sample = (
                make_phase_h_sample(group_id, looks=looks)
                if samples is None
                else samples[(group_id, looks)]
            )
            if int(sample["group_id"]) != group_id or int(sample["looks"]) != looks or sample["role"] != role:
                raise ValueError("预生成 sample 的 group_id、looks 或 role 与 manifest 不匹配")
            rows.append(
                {
                    "group_id": group_id,
                    "role": role,
                    "scene_type": sample["scene_type"],
                    "looks": looks,
                    "generator_version": sample["generator_version"],
                    "scene_seed": sample["scene_seed"],
                    "noise_seed": sample["noise_seed"],
                    "x_reference_sha256": _array_sha256(sample["reference"]),
                    "z_clean_lr_sha256": _array_sha256(sample["clean_lr"]),
                    "n_gamma_sha256": _array_sha256(sample["speckle"]),
                    "y_noisy_lr_sha256": _array_sha256(sample["observation"]),
                    "generator_point_mask_sha256": _mask_sha256(sample["generator_point_mask"]),
                    "point_parameters_json": json.dumps(
                        sample["point_parameters"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                }
            )
            mask_rows.append(
                {
                    "group_id": group_id,
                    "role": role,
                    "scene_type": sample["scene_type"],
                    "looks": looks,
                    "high_intensity_pixel_roi_sha256": _mask_sha256(
                        high_intensity_pixel_roi(sample["reference"])
                    ),
                    "generator_point_mask_sha256": _mask_sha256(sample["generator_point_mask"]),
                    "point_parameters_json": json.dumps(
                        sample["point_parameters"],
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                }
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    payload = destination.read_bytes()
    result = {
        "path": str(destination),
        "rows": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "group_ids": sorted(int(value) for value in selected_groups),
        "looks": sorted(int(value) for value in selected_looks),
        "role": role,
    }
    if mask_destination is not None:
        mask_destination.parent.mkdir(parents=True, exist_ok=True)
        with mask_destination.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(mask_rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(mask_rows)
        mask_payload = mask_destination.read_bytes()
        result["mask_manifest_path"] = str(mask_destination)
        result["mask_manifest_sha256"] = hashlib.sha256(mask_payload).hexdigest()
    return result
