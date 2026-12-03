"""Diagnostic-only reanalysis of I0 edge localization with amplitude-independent thresholds."""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from experiments.phase_g_sar_jdsr_20261201 import task_a_data as phase_g_data
from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    HR_SIZE,
    LOOKS_LEVELS,
    PHASE_I_GROUP_RANGES,
    derive_seed,
    make_phase_i_scene,
    sample_gamma_noise,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    create_run_manifest,
    verify_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_i0 import _bicubic
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import _edge_diagnostics
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run01"
CODE_PATHS = [
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_i0.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_models.py"),
    Path(__file__).with_name("phase_i_training.py"),
    Path(__file__).with_name("phase_i_governance.py"),
]


def _write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if path.exists():
        raise FileExistsError(path)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _bootstrap_mean(values: np.ndarray, *, seed: int, resamples: int = 2000) -> dict[str, float | int]:
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("bootstrap values must be finite one-dimensional group metrics")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    means = values[indices].mean(axis=1)
    return {
        "n_groups": int(values.size),
        "mean": float(values.mean(dtype=np.float64)),
        "ci95_lower": float(np.quantile(means, 0.025)),
        "ci95_upper": float(np.quantile(means, 0.975)),
    }


def _summarize(rows: Sequence[Mapping[str, Any]], *, resamples: int = 2000) -> list[dict[str, Any]]:
    metric_names = ("edge_position_error_px", "edge_amplitude_mae", "edge_width_abs_error_px", "edge_direction_alignment")
    scene_types = ("uniform_slow", "step_edge", "isolated_bright", "clustered_bright", "oriented_texture", "complex_mixed")
    keys = sorted({(str(row["degradation"]), int(row["looks"])) for row in rows})
    output: list[dict[str, Any]] = []
    for degradation, look in keys:
        for metric in metric_names:
            per_type: list[tuple[str, np.ndarray]] = []
            for scene_type in scene_types:
                values = np.asarray([
                    float(row[metric]) for row in rows
                    if row["degradation"] == degradation and int(row["looks"]) == look
                    and row["scene_type"] == scene_type and row.get(metric) not in (None, "")
                    and math.isfinite(float(row[metric]))
                ], dtype=np.float64)
                if not values.size:
                    continue
                per_type.append((scene_type, values))
                stats = _bootstrap_mean(values, seed=derive_seed(f"phase-i-edge-reanalysis:{degradation}:L{look}:{scene_type}:{metric}"), resamples=resamples)
                output.append({"degradation": degradation, "looks": look, "scene_type": scene_type, "metric": metric, **stats, "statistical_unit": "base_scene_group"})
            if not per_type:
                continue
            bootstrap_means = []
            for scene_type, values in per_type:
                rng = np.random.default_rng(derive_seed(f"phase-i-edge-reanalysis:{degradation}:L{look}:{scene_type}:{metric}:overall"))
                indexes = rng.integers(0, values.size, size=(resamples, values.size))
                bootstrap_means.append(values[indexes].mean(axis=1))
            stratified = np.mean(np.stack(bootstrap_means), axis=0)
            output.append({
                "degradation": degradation,
                "looks": look,
                "scene_type": "all_scene_types_equal_weight",
                "metric": metric,
                "n_groups": int(sum(len(values) for _, values in per_type)),
                "mean": float(np.mean([values.mean(dtype=np.float64) for _, values in per_type])),
                "ci95_lower": float(np.quantile(stratified, 0.025)),
                "ci95_upper": float(np.quantile(stratified, 0.975)),
                "statistical_unit": "base_scene_group; six scene types stratified and equally weighted",
            })
    return output


def run_edge_reanalysis(
    *,
    diagnostic_dir: Path = RUN_ROOT / "runs/i0_error_diagnosis_v2",
    data_root: Path = RUN_ROOT / "data",
    run_root: Path = RUN_ROOT,
    protocol_path: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    protocol_path = protocol_path or REPO / "protocols/mmcanet_phase_i/phase_i_i0_edge_position_reanalysis_v1.json"
    protocol = verify_frozen_protocol(protocol_path)
    parent = json.loads((diagnostic_dir / "diagnostics.json").read_text(encoding="utf-8"))
    if parent["protocol_sha256"] != protocol["parent_i0_protocol_sha256"]:
        raise ValueError("I0 parent protocol SHA does not match the frozen edge reanalysis protocol")
    if parent["status"] != "COMPLETE_DESCRIPTIVE_DIAGNOSTIC":
        raise ValueError("parent I0 diagnostic run is not complete")
    output_dir = run_root / "runs/i0_edge_position_reanalysis_v1"
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    device_obj = torch.device(device)
    if device_obj.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model = make_model("edsr", channels=16, blocks=4).to(device_obj)
    checkpoint_path = Path(parent["baseline_checkpoint"])
    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    if device_obj.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device_obj)

    scene_manifest_path = data_root / "i0_diagnostic_scenes.npy.manifest.json"
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    bank = np.load(data_root / "i0_diagnostic_scenes.npy", mmap_mode="r")
    role_start, role_stop = PHASE_I_GROUP_RANGES["i0_diagnostic"]
    group_ids = list(range(role_start, role_stop))
    if bank.shape != (384, 1, HR_SIZE, HR_SIZE) or len(scene_manifest["records"]) != 384:
        raise ValueError("I0 diagnostic cohort shape/count mismatch")

    rows: list[dict[str, Any]] = []
    for index, group_id in enumerate(group_ids):
        record = scene_manifest["records"][index]
        if int(record["group_id"]) != group_id:
            raise ValueError("I0 diagnostic scene manifest order mismatch")
        scene = make_phase_i_scene(group_id, generator_mode=str(record["generator_mode"]), size=HR_SIZE)
        reference = np.asarray(bank[index, 0], dtype=np.float32)
        if not np.array_equal(reference, scene["reference"]):
            raise ValueError(f"I0 reference regeneration mismatch for group {group_id}")
        downsample_only = phase_g_data.area_downsample2(reference)
        clean_lr = phase_g_data.area_downsample2(phase_g_data.blur_reflect(reference, phase_g_data.gaussian_psf()))
        deterministic = {
            "downsample_only_bicubic": _bicubic(downsample_only),
            "blur_downsample_clean_bicubic": _bicubic(clean_lr),
        }
        clean_lr_tensor = torch.from_numpy(clean_lr.copy())[None, None].to(device_obj)
        with torch.inference_mode():
            deterministic["clean_lr_baseline"] = model(clean_lr_tensor)[0, 0].float().cpu().numpy()

        for look in LOOKS_LEVELS:
            lr_observations = []
            hr_observations = []
            for replicate in range(16):
                seed_key = f"phase-i-i0:{group_id}:L={look}:rep={replicate}"
                lr_noise = sample_gamma_noise(clean_lr.shape, looks=look, seed=derive_seed(seed_key + ":lr"))
                hr_noise = sample_gamma_noise(reference.shape, looks=look, seed=derive_seed(seed_key + ":hr"))
                lr_observations.append((clean_lr * lr_noise).astype(np.float32))
                hr_observations.append((reference * hr_noise).astype(np.float32))
            lr_stack = np.stack(lr_observations)
            lr_tensor = torch.from_numpy(lr_stack[:, None]).to(device_obj)
            draws = []
            with torch.inference_mode():
                for start in range(0, len(lr_stack), 8):
                    draws.extend(model(lr_tensor[start : start + 8])[:, 0].float().cpu().numpy())
            candidates = {
                **deterministic,
                "speckle_only_hr": np.mean(np.stack(hr_observations), axis=0, dtype=np.float64).astype(np.float32),
                "combined_bicubic": np.mean(np.stack([_bicubic(item) for item in lr_observations]), axis=0, dtype=np.float64).astype(np.float32),
                "combined_baseline": np.mean(np.stack(draws), axis=0, dtype=np.float64).astype(np.float32),
            }
            for degradation, prediction in candidates.items():
                metrics = _edge_diagnostics(prediction, reference)
                rows.append({
                    "group_id": group_id,
                    "scene_type": str(record["scene_type"]),
                    "generator_mode": str(record["generator_mode"]),
                    "looks": int(look),
                    "replicate_count_for_mean": 16 if degradation in {"speckle_only_hr", "combined_bicubic", "combined_baseline"} else 0,
                    "degradation": degradation,
                    **metrics,
                })
        if device_obj.type == "cuda" and (index + 1) % 32 == 0:
            torch.cuda.synchronize(device_obj)

    summary_rows = _summarize(rows)
    _write_rows(output_dir / "edge_metrics.csv", rows)
    _write_rows(output_dir / "summary.csv", summary_rows)
    input_files = {
        "parent_i0_diagnostics": diagnostic_dir / "diagnostics.json",
        "parent_i0_manifest": diagnostic_dir / "manifest.json",
        "parent_i0_group_metrics": diagnostic_dir / "group_metrics.csv",
        "i0_scene_bank": data_root / "i0_diagnostic_scenes.npy",
        "i0_scene_manifest": scene_manifest_path,
        "baseline_checkpoint": checkpoint_path,
    }
    create_run_manifest(
        output_dir / "manifest.json",
        protocol_path=protocol_path,
        code_paths=CODE_PATHS,
        input_files=input_files,
        role="i0_diagnostic_edge_position_metric_reanalysis",
        configuration={"groups": group_ids, "looks": list(LOOKS_LEVELS), "replicates_per_look": 16, "selection_or_promotion": False},
    )
    result = {
        "status": "COMPLETE_DIAGNOSTIC_ONLY_REANALYSIS",
        "protocol_sha256": protocol["protocol_sha256"],
        "parent_i0_protocol_sha256": parent["protocol_sha256"],
        "group_count": len(group_ids),
        "group_metric_rows": len(rows),
        "summary_rows": len(summary_rows),
        "elapsed_s": time.perf_counter() - started,
        "gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(device_obj) if device_obj.type == "cuda" else None,
        "selection_or_promotion": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "outputs": {"edge_metrics": str(output_dir / "edge_metrics.csv"), "summary": str(output_dir / "summary.csv")},
    }
    (output_dir / "reanalysis.json").write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_edge_reanalysis(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
