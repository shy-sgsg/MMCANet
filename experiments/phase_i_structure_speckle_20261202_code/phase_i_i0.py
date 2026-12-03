"""Execute I0 error-source diagnostics on a new 384-scene cohort."""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch
from torch.nn import functional as F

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
    sha256_file,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import (
    evaluate_recovery,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import (
    make_model,
    train_model,
)

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run01"
DATA_ROOT = RUN_ROOT / "data"
CODE_PATHS = [
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_models.py"),
    Path(__file__).with_name("phase_i_training.py"),
    Path(__file__).with_name("phase_i_governance.py"),
]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))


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


def _bootstrap_ci(values: Sequence[float], *, seed: int, resamples: int = 2000) -> dict[str, float | int]:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size < 2 or not np.isfinite(data).all():
        return {"n_groups": int(data.size), "mean": float(np.mean(data)) if data.size else float("nan"), "ci95_lower": float("nan"), "ci95_upper": float("nan")}
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, data.size, size=(resamples, data.size))
    means = data[indexes].mean(axis=1)
    return {
        "n_groups": int(data.size),
        "mean": float(data.mean()),
        "ci95_lower": float(np.quantile(means, 0.025)),
        "ci95_upper": float(np.quantile(means, 0.975)),
    }


def _bicubic(image: np.ndarray, *, size: int = HR_SIZE) -> np.ndarray:
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32))[None, None]
    return F.interpolate(tensor, size=(size, size), mode="bicubic", align_corners=False)[0, 0].numpy()


def _repeat_diagnostics(draws: np.ndarray, reference: np.ndarray, bright_regions: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    mean_prediction = np.mean(draws, axis=0, dtype=np.float64).astype(np.float32)
    variance = np.var(draws, axis=0, ddof=1 if len(draws) > 1 else 0, dtype=np.float64)
    result = evaluate_recovery(mean_prediction, reference, bright_regions=bright_regions)
    result["output_draw_mean_pixel_variance"] = float(np.mean(variance, dtype=np.float64))
    result["output_draw_p95_pixel_variance"] = float(np.quantile(variance, 0.95))
    result["output_draw_mean_image_sd"] = float(np.mean(np.sqrt(variance), dtype=np.float64))
    return result


def _basic_draw_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    error = np.clip(prediction.astype(np.float64), 0.0, 1.0) - reference.astype(np.float64)
    mse = float(np.mean(error**2))
    return {
        "psnr_db": float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse),
        "rmse": math.sqrt(mse),
        "mae": float(np.mean(np.abs(error))),
    }


def _save_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    normalized = []
    for row in rows:
        normalized.append({key: ("" if value is None else value) for key, value in row.items()})
    _write_rows(path, normalized)


def _summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    metrics = (
        "psnr_db", "ssim", "rmse", "mae", "flat_region_mae", "edge_position_error_px",
        "edge_amplitude_mae", "edge_width_abs_error_px", "edge_direction_alignment",
        "bright_point_pixel_mae", "bright_point_absolute_mean_bias", "bright_peak_abs_error",
        "bright_local_integral_signed_relative_error", "false_bright_structure_rate",
        "high_frequency_structure_correlation", "residual_high_frequency_energy",
        "flat_residual_noise_energy", "output_draw_mean_pixel_variance", "single_draw_psnr_mean",
    )
    summary: list[dict[str, Any]] = []
    groupings = sorted({(str(row["degradation"]), int(row["looks"]), str(row["scene_type"])) for row in rows})
    for degradation, looks, scene_type in groupings:
        matched = [row for row in rows if (str(row["degradation"]), int(row["looks"]), str(row["scene_type"])) == (degradation, looks, scene_type)]
        for metric_index, metric in enumerate(metrics):
            values = [float(row[metric]) for row in matched if row.get(metric) not in (None, "") and math.isfinite(float(row[metric]))]
            if not values:
                continue
            stats = _bootstrap_ci(values, seed=derive_seed(f"phase-i-i0-bootstrap:{degradation}:{looks}:{scene_type}:{metric}"))
            summary.append({
                "degradation": degradation,
                "looks": looks,
                "scene_type": scene_type,
                "metric": metric,
                **stats,
                "statistical_unit": "base_scene_group; repeated noise realizations summarized within group",
            })
    return summary


def _configure_plot_font() -> None:
    cjk_font_path = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    if cjk_font_path.is_file():
        font_manager.fontManager.addfont(str(cjk_font_path))
        cjk_font = font_manager.FontProperties(fname=str(cjk_font_path)).get_name()
    else:
        try:
            prop = font_manager.FontProperties(family="Noto Sans CJK SC")
            font_manager.findfont(prop, fallback_to_default=False)
            cjk_font = "Noto Sans CJK SC"
        except ValueError:
            cjk_font = "DejaVu Sans"
    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _plot_summary(output_dir: Path, summary: Sequence[Mapping[str, Any]]) -> None:
    _configure_plot_font()
    metric_map = {(str(row["degradation"]), int(row["looks"]), str(row["scene_type"]), str(row["metric"])): row for row in summary}
    degradation_order = ["downsample_only_bicubic", "blur_downsample_clean_bicubic", "speckle_only_hr", "combined_bicubic", "combined_baseline", "clean_lr_baseline"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    # Connect each degradation's per-look aggregate so the legend stays readable.
    for degradation in degradation_order:
        ys = []
        for look in LOOKS_LEVELS:
            vals = [metric_map.get((degradation, look, scene_type, "psnr_db"), {}).get("mean") for scene_type in ("uniform_slow", "step_edge", "isolated_bright", "clustered_bright", "oriented_texture", "complex_mixed")]
            vals = [float(value) for value in vals if value is not None and np.isfinite(value)]
            ys.append(float(np.mean(vals)) if vals else np.nan)
        if np.isfinite(ys).any():
            label = degradation
            if degradation in {"speckle_only_hr", "combined_bicubic", "combined_baseline"}:
                label += "（16 次输出像素均值）"
            ax.plot(LOOKS_LEVELS, ys, marker="o", linewidth=1.2, label=label)
    single_draw = []
    for look in LOOKS_LEVELS:
        vals = [metric_map.get(("combined_baseline", look, scene_type, "single_draw_psnr_mean"), {}).get("mean") for scene_type in ("uniform_slow", "step_edge", "isolated_bright", "clustered_bright", "oriented_texture", "complex_mixed")]
        vals = [float(value) for value in vals if value is not None and np.isfinite(value)]
        single_draw.append(float(np.mean(vals)) if vals else np.nan)
    if np.isfinite(single_draw).any():
        ax.plot(LOOKS_LEVELS, single_draw, marker="x", linestyle="--", linewidth=1.2, label="combined_baseline（单次输出 PSNR 均值）")
    ax.set_xscale("log", base=2)
    ax.set_xticks(LOOKS_LEVELS, labels=[str(value) for value in LOOKS_LEVELS])
    ax.set_xlabel("Gamma 散斑参数 L（仅合成设置）")
    ax.set_ylabel("组均值 PSNR（dB；像素均值与单次输出分开）")
    ax.set_title("I0 退化因素与恢复误差（按基础场景组汇总）")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(output_dir / "i0_psnr_degradation_by_looks.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for degradation in ("combined_baseline", "combined_bicubic", "clean_lr_baseline", "blur_downsample_clean_bicubic"):
        x, y = [], []
        for look in LOOKS_LEVELS:
            edge = metric_map.get((degradation, look, "step_edge", "edge_amplitude_mae"), {}).get("mean")
            residual = metric_map.get((degradation, look, "uniform_slow", "flat_residual_noise_energy"), {}).get("mean")
            if edge is not None and residual is not None and np.isfinite(edge) and np.isfinite(residual):
                x.append(float(edge)); y.append(float(residual))
        if x:
            ax.plot(x, y, marker="o", label=degradation)
    ax.set_xlabel("step_edge 组 edge amplitude MAE")
    ax.set_ylabel("uniform_slow 组 residual high-frequency energy")
    ax.set_title("I0 边缘偏差与平坦区残余高频噪声")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "i0_edge_noise_tradeoff.png", dpi=160)
    plt.close(fig)


def _plot_examples_grid(output_path: Path, examples: Mapping[str, Mapping[str, np.ndarray]]) -> None:
    _configure_plot_font()
    scene_types = sorted(examples)
    columns = ("reference", "clean_lr_bicubic", "combined_bicubic", "combined_model", "residual")
    labels = ("已知潜在 HR reference", "clean LR + bicubic", "noisy LR + bicubic", "EDSR I0 baseline", "绝对残差")
    fig, axes = plt.subplots(len(scene_types), len(columns), figsize=(12, 2.25 * len(scene_types)))
    for row_index, scene_type in enumerate(scene_types):
        for col_index, (key, label) in enumerate(zip(columns, labels)):
            ax = axes[row_index, col_index] if len(scene_types) > 1 else axes[col_index]
            ax.imshow(examples[scene_type][key], cmap="magma", vmin=0, vmax=1)
            ax.set_title(f"{scene_type}\n{label}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def render_completed_i0_figures(
    *,
    diagnostic_dir: Path,
    figure_dir: Path,
    data_root: Path = DATA_ROOT,
    checkpoint_path: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Rebuild only the report figures from completed I0 evidence, without rerunning training or metrics."""
    if figure_dir.exists():
        raise FileExistsError(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=False)
    run_record = json.loads((diagnostic_dir / "diagnostics.json").read_text(encoding="utf-8"))
    checkpoint_path = checkpoint_path or Path(run_record["baseline_checkpoint"])
    summary_rows = list(csv.DictReader((diagnostic_dir / "summary_by_scene_type_looks.csv").open(encoding="utf-8", newline="")))
    for row in summary_rows:
        for key in ("looks", "n_groups", "mean", "ci95_lower", "ci95_upper"):
            if row.get(key, "") != "":
                row[key] = float(row[key])
    _plot_summary(figure_dir, summary_rows)

    device_obj = torch.device(device)
    model = make_model("edsr", channels=16, blocks=4).to(device_obj)
    checkpoint = torch.load(checkpoint_path, map_location=device_obj, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    bank = np.load(data_root / "i0_diagnostic_scenes.npy", mmap_mode="r")
    manifest = json.loads((data_root / "i0_diagnostic_scenes.npy.manifest.json").read_text(encoding="utf-8"))
    examples: dict[str, dict[str, np.ndarray]] = {}
    with torch.inference_mode():
        for index, record in enumerate(manifest["records"]):
            scene_type = str(record["scene_type"])
            if scene_type in examples:
                continue
            group_id = int(record["group_id"])
            scene = make_phase_i_scene(group_id, generator_mode=str(record["generator_mode"]), size=HR_SIZE)
            reference = np.asarray(bank[index, 0], dtype=np.float32)
            if not np.array_equal(reference, scene["reference"]):
                raise ValueError(f"I0 reference regeneration hash mismatch for group {group_id}")
            clean_lr = phase_g_data.area_downsample2(phase_g_data.blur_reflect(reference, phase_g_data.gaussian_psf()))
            seed_key = f"phase-i-i0:{group_id}:L=4:rep=0"
            noise = sample_gamma_noise(clean_lr.shape, looks=4, seed=derive_seed(seed_key + ":lr"))
            noisy_lr = (clean_lr * noise).astype(np.float32)
            noisy_prediction = model(torch.from_numpy(noisy_lr)[None, None].to(device_obj))[0, 0].float().cpu().numpy()
            examples[scene_type] = {
                "reference": reference,
                "clean_lr_bicubic": _bicubic(clean_lr),
                "combined_bicubic": _bicubic(noisy_lr),
                "combined_model": noisy_prediction,
                "residual": np.abs(noisy_prediction - reference),
            }
            if set(examples) == {"uniform_slow", "step_edge", "isolated_bright", "clustered_bright", "oriented_texture", "complex_mixed"}:
                break
    required = {"uniform_slow", "step_edge", "isolated_bright", "clustered_bright", "oriented_texture", "complex_mixed"}
    if set(examples) != required:
        raise ValueError(f"I0 example set mismatch: {sorted(examples)}")
    _plot_examples_grid(figure_dir / "i0_fixed_examples.png", examples)

    protocol_path = Path(run_record["protocol_path"])
    input_files = {
        "diagnostics_summary": diagnostic_dir / "summary_by_scene_type_looks.csv",
        "i0_group_metrics": diagnostic_dir / "group_metrics.csv",
        "i0_scene_bank": data_root / "i0_diagnostic_scenes.npy",
        "i0_scene_manifest": data_root / "i0_diagnostic_scenes.npy.manifest.json",
        "baseline_checkpoint": checkpoint_path,
    }
    create_run_manifest(
        figure_dir / "manifest.json",
        protocol_path=protocol_path,
        code_paths=CODE_PATHS,
        input_files=input_files,
        role="i0_report_figure_cjk_and_draw_semantics_rebuild",
        configuration={"render_only": True, "single_noise_realization_for_examples": 0, "examples_look_level": 4, "test_set_accessed": False, "test_set_used": False},
    )
    output_hashes = {path.name: sha256_file(path) for path in figure_dir.glob("*.png")}
    figure_record = {
        "source_diagnostics": str(diagnostic_dir),
        "figure_sha256": output_hashes,
        "figure_files": sorted(output_hashes),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    (figure_dir / "figure_outputs.json").write_text(json.dumps(figure_record, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    return figure_record


def run_i0(
    *,
    data_root: Path = DATA_ROOT,
    run_root: Path = RUN_ROOT,
    protocol_path: Path | None = None,
    device: str = "cuda",
    noise_replicates: int = 16,
) -> dict[str, Any]:
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import verify_frozen_protocol

    protocol_path = protocol_path or REPO / "protocols/mmcanet_phase_i/phase_i_i0_protocol_v2.json"
    protocol = verify_frozen_protocol(protocol_path)
    baseline = protocol["baseline"]
    train_bank = np.load(data_root / "train_scenes.npy", mmap_mode="r")[:512]
    train_ids = list(range(*PHASE_I_GROUP_RANGES["train"]))[:512]
    selection_bank = np.load(data_root / "selection_scenes.npy", mmap_mode="r")
    selection_noise = np.load(data_root / "selection_fixed_speckle.npy", mmap_mode="r")
    train_run = run_root / "runs" / "i0_baseline_16f4_seed20261203_5000_amp32768"
    train_result = train_model(
        run_dir=train_run,
        train_bank=train_bank,
        train_group_ids=train_ids,
        selection_bank=selection_bank,
        selection_fixed_noise=selection_noise,
        seed=int(baseline["seed"]),
        updates=int(baseline["updates"]),
        batch_size=8,
        learning_rate=float(baseline["learning_rate"]),
        model_name="edsr",
        loss_name="pixel",
        look_levels=(4,),
        online_noise=True,
        channels=16,
        blocks=4,
        selection_every=500,
        device=device,
        use_amp=True,
        amp_initial_scale=float(baseline["amp_initial_scale"]),
    )
    checkpoint_path = train_run / "best.pt"
    model = make_model("edsr", channels=16, blocks=4).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    i0_manifest_path = data_root / "i0_diagnostic_scenes.npy.manifest.json"
    i0_manifest = json.loads(i0_manifest_path.read_text(encoding="utf-8"))
    records = i0_manifest["records"]
    bank = np.load(data_root / "i0_diagnostic_scenes.npy", mmap_mode="r")
    role_start, role_stop = PHASE_I_GROUP_RANGES["i0_diagnostic"]
    group_ids = list(range(role_start, role_stop))
    if len(bank) != 384 or len(records) != 384:
        raise ValueError("I0 cohort must contain exactly 384 new diagnostic scenes")
    if noise_replicates < 1:
        raise ValueError("noise_replicates must be positive")
    output_dir = run_root / "runs" / "i0_error_diagnosis_v2"
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    device_obj = torch.device(device)
    metric_rows: list[dict[str, Any]] = []
    draw_rows: list[dict[str, Any]] = []
    examples: dict[str, dict[str, np.ndarray]] = {}
    for index, group_id in enumerate(group_ids):
        record = records[index]
        if int(record["group_id"]) != group_id:
            raise ValueError("I0 data manifest row order does not match its group ids")
        reference = np.asarray(bank[index, 0], dtype=np.float32)
        source_info = record
        scene = make_phase_i_scene(group_id, generator_mode=source_info["generator_mode"], size=HR_SIZE)
        if not np.array_equal(reference, scene["reference"]):
            raise ValueError(f"I0 reference regeneration hash mismatch for group {group_id}")
        points = scene["bright_regions"]
        downsample_only = phase_g_data.area_downsample2(reference)
        clean_lr = phase_g_data.area_downsample2(phase_g_data.blur_reflect(reference, phase_g_data.gaussian_psf()))
        downsample_prediction = _bicubic(downsample_only)
        clean_bicubic_prediction = _bicubic(clean_lr)
        clean_lr_t = torch.from_numpy(clean_lr)[None, None].to(device_obj)
        with torch.inference_mode():
            clean_prediction = model(clean_lr_t)[0, 0].float().cpu().numpy()
        for look in LOOKS_LEVELS:
            hr_noisy: list[np.ndarray] = []
            lr_observations: list[np.ndarray] = []
            for replicate in range(noise_replicates):
                seed_key = f"phase-i-i0:{group_id}:L={look}:rep={replicate}"
                noise = sample_gamma_noise(clean_lr.shape, looks=look, seed=derive_seed(seed_key + ":lr"))
                lr_observations.append((clean_lr * noise).astype(np.float32))
                hr_noise = sample_gamma_noise(reference.shape, looks=look, seed=derive_seed(seed_key + ":hr"))
                hr_noisy.append((reference * hr_noise).astype(np.float32))
            obs_tensor = torch.from_numpy(np.stack(lr_observations)[:, None]).to(device_obj)
            pred_draws: list[np.ndarray] = []
            with torch.inference_mode():
                for start in range(0, noise_replicates, 8):
                    output = model(obs_tensor[start : start + 8])
                    pred_draws.extend(output[:, 0].float().cpu().numpy())
            combined = np.stack(pred_draws).astype(np.float32)
            bicubic_draws = np.stack([_bicubic(item) for item in lr_observations]).astype(np.float32)
            hr_noisy_array = np.stack(hr_noisy).astype(np.float32)
            metrics_by_degradation = {
                "downsample_only_bicubic": (downsample_prediction, None),
                "blur_downsample_clean_bicubic": (clean_bicubic_prediction, None),
                "speckle_only_hr": (np.mean(hr_noisy_array, axis=0, dtype=np.float64).astype(np.float32), hr_noisy_array),
                "combined_bicubic": (np.mean(bicubic_draws, axis=0, dtype=np.float64).astype(np.float32), bicubic_draws),
                "combined_baseline": (np.mean(combined, axis=0, dtype=np.float64).astype(np.float32), combined),
                "clean_lr_baseline": (clean_prediction.astype(np.float32), None),
            }
            for degradation, (prediction, draws) in metrics_by_degradation.items():
                if draws is not None:
                    metrics = _repeat_diagnostics(draws, reference, points)
                    draw_psnr = []
                    for replicate, draw in enumerate(draws):
                        draw_metrics = _basic_draw_metrics(draw, reference)
                        draw_psnr.append(float(draw_metrics["psnr_db"]))
                        draw_rows.append({
                            "group_id": group_id,
                            "scene_type": record["scene_type"],
                            "generator_mode": record["generator_mode"],
                            "looks": look,
                            "replicate": replicate,
                            "degradation": degradation,
                            "psnr_db": float(draw_metrics["psnr_db"]),
                            "rmse": float(draw_metrics["rmse"]),
                            "mae": float(draw_metrics["mae"]),
                        })
                    metrics["single_draw_psnr_mean"] = float(np.mean(draw_psnr, dtype=np.float64))
                    metrics["single_draw_psnr_std"] = float(np.std(draw_psnr, ddof=1, dtype=np.float64)) if len(draw_psnr) > 1 else 0.0
                else:
                    metrics = evaluate_recovery(prediction, reference, bright_regions=points)
                    metrics["output_draw_mean_pixel_variance"] = None
                    metrics["output_draw_p95_pixel_variance"] = None
                    metrics["output_draw_mean_image_sd"] = None
                    metrics["single_draw_psnr_mean"] = None
                    metrics["single_draw_psnr_std"] = None
                metric_rows.append({
                    "group_id": group_id,
                    "scene_type": record["scene_type"],
                    "generator_mode": record["generator_mode"],
                    "looks": look,
                    "replicate_count": noise_replicates if draws is not None else 0,
                    "degradation": degradation,
                    **metrics,
                })
            if record["scene_type"] not in examples:
                examples[record["scene_type"]] = {
                    "reference": reference,
                    "clean_lr_bicubic": clean_bicubic_prediction,
                    "combined_bicubic": _bicubic(lr_observations[0]),
                    "combined_model": combined[0],
                    "residual": np.abs(combined[0] - reference),
                }
        if device_obj.type == "cuda" and (index + 1) % 32 == 0:
            torch.cuda.synchronize(device_obj)
    summary_rows = _summarize(metric_rows)
    _write_rows(output_dir / "group_metrics.csv", metric_rows)
    _write_rows(output_dir / "single_draw_metrics.csv", draw_rows)
    _write_rows(output_dir / "summary_by_scene_type_looks.csv", summary_rows)
    _plot_summary(output_dir, summary_rows)
    grid_path = output_dir / "i0_fixed_examples.png"
    _plot_examples_grid(grid_path, examples)
    elapsed = time.perf_counter() - started
    summary = {
        "phase": "I0",
        "status": "COMPLETE_DESCRIPTIVE_DIAGNOSTIC",
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol["protocol_sha256"],
        "diagnostic_group_count": len(group_ids),
        "scene_types": sorted({record["scene_type"] for record in records}),
        "groups_per_scene_type": 64,
        "looks_levels": list(LOOKS_LEVELS),
        "noise_replicates_per_group_look": noise_replicates,
        "degradation_conditions": ["downsample_only_bicubic", "blur_downsample_clean_bicubic", "speckle_only_hr", "combined_bicubic", "combined_baseline", "clean_lr_baseline"],
        "baseline_checkpoint": str(checkpoint_path),
        "baseline_checkpoint_sha256": sha256_file(checkpoint_path),
        "baseline_training": {key: value for key, value in train_result.items() if key != "model"},
        "groups_are_primary_statistical_unit": True,
        "noise_realizations_are_nested_within_group": True,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "elapsed_s": elapsed,
        "outputs": {
            "group_metrics_csv": str(output_dir / "group_metrics.csv"),
            "single_draw_metrics_csv": str(output_dir / "single_draw_metrics.csv"),
            "summary_csv": str(output_dir / "summary_by_scene_type_looks.csv"),
            "figures": [str(output_dir / "i0_psnr_degradation_by_looks.png"), str(output_dir / "i0_edge_noise_tradeoff.png"), str(grid_path)],
        },
    }
    _write_json(output_dir / "diagnostics.json", summary)
    input_files = {
        "i0_scene_bank": data_root / "i0_diagnostic_scenes.npy",
        "i0_scene_manifest": data_root / "i0_diagnostic_scenes.npy.manifest.json",
        "train_scene_bank": data_root / "train_scenes.npy",
        "selection_scene_bank": data_root / "selection_scenes.npy",
        "selection_fixed_noise": data_root / "selection_fixed_speckle.npy",
    }
    create_run_manifest(
        output_dir / "manifest.json",
        protocol_path=protocol_path,
        code_paths=CODE_PATHS,
        input_files=input_files,
        role="i0_new_group_error_source_diagnosis",
        configuration={
            "noise_replicates": noise_replicates,
            "model_checkpoint_sha256": summary["baseline_checkpoint_sha256"],
            "model_run_config": json.loads((train_run / "config.json").read_text(encoding="utf-8")),
            "diagnostic_groups": group_ids,
        },
    )
    return summary


if __name__ == "__main__":
    result = run_i0()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
