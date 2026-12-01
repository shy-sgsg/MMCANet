"""Create fixed diagnostic-only Task A reconstruction and residual figures."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_CJK_FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
_CJK_FONT = None
if _CJK_FONT_PATH.is_file():
    font_manager.fontManager.addfont(str(_CJK_FONT_PATH))
    _CJK_FONT = FontProperties(fname=str(_CJK_FONT_PATH))
    plt.rcParams["font.sans-serif"] = [_CJK_FONT.get_name(), "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from experiments.phase_g_sar_jdsr_20261201.run_baselines import _predictors
from experiments.phase_g_sar_jdsr_20261201.run_candidates import _load_stage
from experiments.phase_g_sar_jdsr_20261201 import run_baselines, run_candidates, runner, task_a_models
from experiments.phase_g_sar_jdsr_20261201.runner import (
    materialize_group_tensors,
    predict_tensor,
    write_json_new,
)
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    DenoiseThenSR,
    SRThenDenoise,
    build_edsr,
    build_m2_single_path,
    build_m3_multiscale,
    build_swinir,
)


METHOD_ORDER = (
    "reference",
    "noisy_lr_nearest_x2",
    "bicubic",
    "lee_bicubic",
    "EDSR_joint",
    "SwinIR_joint",
    "DN_then_SR",
    "SR_then_DN",
    "M2_single_path",
    "M3_multiscale",
)
METHOD_LABELS = {
    "reference": "参考目标",
    "noisy_lr_nearest_x2": "含噪 LR ×最近邻",
    "bicubic": "Bicubic",
    "lee_bicubic": "Lee + Bicubic",
    "EDSR_joint": "EDSR-Joint",
    "SwinIR_joint": "SwinIR-Joint",
    "DN_then_SR": "DN → SR",
    "SR_then_DN": "SR → DN",
    "M2_single_path": "M2 单路径",
    "M3_multiscale": "M3 多尺度",
}
RESIDUAL_METHODS = (
    "EDSR_joint",
    "SwinIR_joint",
    "DN_then_SR",
    "SR_then_DN",
    "M2_single_path",
    "M3_multiscale",
)


def select_diagnostic_examples(
    manifest_rows: Sequence[dict[str, Any]], scene_types: Sequence[str]
) -> dict[str, int]:
    """Pick the lowest diagnostic group id for each scene type, in fixed order."""
    if not scene_types or len(set(scene_types)) != len(scene_types):
        raise ValueError("scene_types must be a non-empty sequence without duplicates")
    selected: dict[str, int] = {}
    for scene_type in scene_types:
        ids: list[int] = []
        for row in manifest_rows:
            if row.get("role") != "diagnostic" or row.get("scene_type") != scene_type:
                continue
            try:
                group_id = int(row["group_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("diagnostic manifest rows need integer group_id values") from exc
            if not 576 <= group_id < 640:
                raise ValueError(f"group {group_id} is outside the frozen diagnostic role")
            ids.append(group_id)
        if not ids:
            raise ValueError(f"no diagnostic group found for scene type {scene_type}")
        selected[scene_type] = min(ids)
    return selected


def measure_predictor_latency(
    predictor,
    inputs: torch.Tensor,
    warmup_runs: int = 10,
    measurement_runs: int = 50,
) -> dict[str, float | int]:
    """Measure fixed batch-one CPU inference latency without calculating metrics."""
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError("latency input must be a batch of exactly one image")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (warmup_runs, measurement_runs)):
        raise ValueError("warmup_runs and measurement_runs must be positive integers")

    def invoke() -> None:
        with torch.inference_mode():
            prediction = np.asarray(predictor(inputs))
        if prediction.ndim != 3 or prediction.shape[0] != 1 or not np.isfinite(prediction).all():
            raise ValueError("latency predictor must return a finite [1, H, W] batch")

    for _ in range(warmup_runs):
        invoke()
    elapsed_ms: list[float] = []
    for _ in range(measurement_runs):
        start = time.perf_counter()
        invoke()
        elapsed_ms.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(elapsed_ms, dtype=np.float64)
    return {
        "warmup_runs": warmup_runs,
        "measurement_runs": measurement_runs,
        "batch_size": 1,
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
        "minimum_ms": float(values.min()),
        "maximum_ms": float(values.max()),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_models(baseline_dir: Path, candidate_dir: Path) -> dict[str, torch.nn.Module]:
    base_protocol = json.loads((baseline_dir / "protocol.json").read_text(encoding="utf-8"))
    candidate_protocol = json.loads((candidate_dir / "candidate_protocol.json").read_text(encoding="utf-8"))
    arch = base_protocol["training"]["architecture"]
    edsr_spec = arch["EDSR"]
    swin_spec = arch["SwinIR"]

    edsr = _load_stage(
        baseline_dir,
        "EDSR_joint",
        build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]),
    )
    swin = _load_stage(
        baseline_dir,
        "SwinIR_joint",
        build_swinir(
            scale=2,
            img_size=swin_spec["img_size"],
            embed_dim=swin_spec["embed_dim"],
            depths=tuple(swin_spec["depths"]),
            num_heads=tuple(swin_spec["num_heads"]),
            window_size=swin_spec["window_size"],
        ),
    )
    dn = _load_stage(
        baseline_dir,
        "DN_then_SR_denoiser",
        build_edsr(scale=1, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]),
    )
    dn_sr = _load_stage(
        baseline_dir,
        "DN_then_SR_super_resolver",
        build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]),
    )
    sr_dn_sr = _load_stage(
        baseline_dir,
        "SR_then_DN_reconstructor",
        build_edsr(scale=2, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]),
    )
    sr_dn_dn = _load_stage(
        baseline_dir,
        "SR_then_DN_denoiser",
        build_edsr(scale=1, num_feat=edsr_spec["num_feat"], num_blocks=edsr_spec["num_blocks"]),
    )
    m2_spec = candidate_protocol["candidates"]["M2_single_path"]
    m3_spec = candidate_protocol["candidates"]["M3_multiscale"]
    m2 = _load_stage(
        candidate_dir,
        "M2_single_path",
        build_m2_single_path(num_feat=m2_spec["num_feat"], num_blocks=m2_spec["residual_units"]),
    )
    m3 = _load_stage(
        candidate_dir,
        "M3_multiscale",
        build_m3_multiscale(num_feat=m3_spec["num_feat"], num_blocks=m3_spec["shared_residual_units"]),
    )
    return {
        "EDSR_joint": edsr,
        "SwinIR_joint": swin,
        "DN_then_SR": DenoiseThenSR(dn, dn_sr).eval(),
        "SR_then_DN": SRThenDenoise(sr_dn_sr, sr_dn_dn).eval(),
        "M2_single_path": m2,
        "M3_multiscale": m3,
    }


def _predict_examples(
    group_ids: Sequence[int],
    looks: int,
    models: dict[str, torch.nn.Module],
) -> list[dict[str, Any]]:
    data = materialize_group_tensors(tuple(group_ids), looks=looks)
    if data["role"] != "diagnostic":
        raise ValueError("qualitative figures may only use diagnostic groups")
    predictors = _predictors(models, looks=looks)
    examples: list[dict[str, Any]] = []
    for index, group_id in enumerate(group_ids):
        noisy_lr = data["y"][index : index + 1]
        reference = data["x"][index, 0].numpy()
        predictions = {
            "reference": reference,
            "noisy_lr_nearest_x2": F.interpolate(noisy_lr, scale_factor=2, mode="nearest")[0, 0].numpy(),
        }
        for method in METHOD_ORDER[2:]:
            predictions[method] = predictors[method](noisy_lr)[0]
        examples.append(
            {
                "group_id": int(group_id),
                "scene_type": data["scene_types"][index],
                "reference": reference,
                "predictions": predictions,
            }
        )
    return examples


def _plot_reconstructions(examples: Sequence[dict[str, Any]], looks: int, destination: Path) -> None:
    fig, axes = plt.subplots(len(examples), len(METHOD_ORDER), figsize=(20, 10), squeeze=False)
    for row, example in enumerate(examples):
        for col, method in enumerate(METHOD_ORDER):
            axis = axes[row, col]
            axis.imshow(
                np.clip(example["predictions"][method], 0.0, 1.0),
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            if row == 0:
                axis.set_title(METHOD_LABELS[method], fontsize=8, fontproperties=_CJK_FONT)
            if col == 0:
                axis.set_ylabel(
                    f"{example['scene_type']}\nID {example['group_id']}",
                    fontsize=8,
                    rotation=0,
                    labelpad=58,
                    va="center",
                )
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle(f"Task A diagnostic reconstruction, L={looks} (display clipped to [0, 1])", fontsize=12)
    fig.tight_layout(rect=(0.04, 0, 1, 0.96))
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_residuals(examples: Sequence[dict[str, Any]], looks: int, destination: Path) -> None:
    fig, axes = plt.subplots(len(examples), len(RESIDUAL_METHODS), figsize=(14, 10), squeeze=False)
    image = None
    for row, example in enumerate(examples):
        reference = example["reference"]
        for col, method in enumerate(RESIDUAL_METHODS):
            residual = np.clip(example["predictions"][method], 0.0, 1.0) - reference
            image = axes[row, col].imshow(
                residual,
                cmap="coolwarm",
                vmin=-0.3,
                vmax=0.3,
                interpolation="nearest",
            )
            if row == 0:
                axes[row, col].set_title(METHOD_LABELS[method], fontsize=8)
            if col == 0:
                axes[row, col].set_ylabel(
                    f"{example['scene_type']}\nID {example['group_id']}",
                    fontsize=8,
                    rotation=0,
                    labelpad=58,
                    va="center",
                )
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    if image is not None:
        colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.82)
        colorbar.set_label("预测值 − 参考值（固定范围 ±0.3）", fontproperties=_CJK_FONT)
    fig.suptitle(f"Task A diagnostic signed residuals, L={looks}", fontsize=12)
    fig.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate(baseline_run: str | Path, candidate_run: str | Path, output_dir: str | Path) -> Path:
    baseline_dir = Path(baseline_run)
    candidate_dir = Path(candidate_run)
    destination = Path(output_dir)
    baseline_manifest_path = baseline_dir / "baseline_run_manifest.json"
    candidate_manifest_path = candidate_dir / "candidate_run_manifest.json"
    screen_lock_path = candidate_dir / "screen_open_lock.json"
    for required in (baseline_manifest_path, candidate_manifest_path, screen_lock_path):
        if not required.is_file():
            raise FileNotFoundError(f"required completed run evidence not found: {required}")
    baseline_manifest = json.loads(baseline_manifest_path.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    screen_lock = json.loads(screen_lock_path.read_text(encoding="utf-8"))
    if screen_lock.get("screen_open_count") != 1:
        raise ValueError("qualitative generation requires the already-opened single screen run")
    if baseline_manifest.get("screen_predictions_generated") is not False or baseline_manifest.get("screen_metrics_accessed") is not False:
        raise ValueError("baseline manifest must show screen unopened before candidate evaluation")
    if candidate_manifest.get("screen_predictions_generated") is not True or candidate_manifest.get("screen_metrics_accessed") is not True:
        raise ValueError("qualitative generation requires a completed screen run")
    if candidate_manifest.get("baseline_manifest_sha256") != _sha256(baseline_manifest_path):
        raise ValueError("candidate run does not bind to this baseline manifest")
    if candidate_manifest.get("input_manifest_sha256") != baseline_manifest.get("input_manifest_sha256"):
        raise ValueError("candidate and baseline input manifests do not match")
    for flag in ("test_set_accessed", "test_set_used", "confirmation_payload_accessed", "confirmation_payload_used"):
        if baseline_manifest.get(flag) is not False or candidate_manifest.get(flag) is not False:
            raise ValueError(f"protected payload flag must remain false: {flag}")
    destination.mkdir(parents=True, exist_ok=False)

    protocol_path = Path("protocols/mmcanet_phase_g/task_a_v1.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    input_manifest_path = baseline_dir / "input_manifest.csv"
    with input_manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = select_diagnostic_examples(rows, protocol["data"]["scene_types"])
    group_ids = list(selected.values())

    torch.set_num_threads(6)
    models = _load_models(baseline_dir, candidate_dir)
    timing_group_id = selected["continuous_geometry"]
    timing_data = materialize_group_tensors((timing_group_id,), looks=4)
    if timing_data["role"] != "diagnostic":
        raise ValueError("latency timing sample must be in the diagnostic role")
    timing_predictors = _predictors(models, looks=4)
    latency_results = {
        method: measure_predictor_latency(timing_predictors[method], timing_data["y"])
        for method in METHOD_ORDER[2:]
    }
    parameter_metadata: dict[str, dict[str, int] | None] = {}
    for method, model in models.items():
        parameters = sum(parameter.numel() for parameter in model.parameters())
        weight_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
        parameter_metadata[method] = {"parameters": int(parameters), "parameter_tensor_bytes": int(weight_bytes)}
    parameter_metadata["bicubic"] = None
    parameter_metadata["lee_bicubic"] = None
    artifacts: list[dict[str, Any]] = []
    for looks in (4, 1):
        examples = _predict_examples(group_ids, looks, models)
        reconstruction_name = f"task_a_diagnostic_reconstruction_L{looks}.png"
        residual_name = f"task_a_diagnostic_signed_residual_L{looks}.png"
        _plot_reconstructions(examples, looks, destination / reconstruction_name)
        _plot_residuals(examples, looks, destination / residual_name)
        artifacts.extend(
            [
                {"file": reconstruction_name, "sha256": _sha256(destination / reconstruction_name)},
                {"file": residual_name, "sha256": _sha256(destination / residual_name)},
            ]
        )

    candidate_protocol_path = Path("protocols/mmcanet_phase_g/task_a_candidates_v1.json")
    write_json_new(
        destination / "qualitative_diagnostic_manifest.json",
        {
            "schema_version": 1,
            "role": "diagnostic_qualitative_only",
            "group_selection_rule": "lowest diagnostic group_id per scene type in frozen protocol order",
            "selected_groups": [
                {"scene_type": scene_type, "group_id": group_id}
                for scene_type, group_id in selected.items()
            ],
            "looks": [4, 1],
            "latency_measurement": {
                "role": "diagnostic_only",
                "group_id": timing_group_id,
                "looks": 4,
                "device": "cpu",
                "torch_threads": 6,
                "warmup_runs": 10,
                "measurement_runs": 50,
                "metrics_computed": False,
                "methods": latency_results,
                "parameter_metadata": parameter_metadata,
                "gpu_latency_or_peak_memory_measured": False,
            },
            "display_reconstruction_range": [0.0, 1.0],
            "reconstruction_display_clip_only": True,
            "signed_residual_range": [-0.3, 0.3],
            "signed_residual_definition": "clip(prediction, 0, 1) minus reference; clip is display/evaluator-domain only",
            "metrics_computed": False,
            "candidate_gate_used": False,
            "screen_reopened": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "confirmation_payload_accessed": False,
            "confirmation_payload_used": False,
            "baseline_run_id": baseline_manifest["run_id"],
            "baseline_run_manifest_sha256": _sha256(baseline_manifest_path),
            "candidate_run_id": candidate_dir.name,
            "candidate_run_manifest_sha256": _sha256(candidate_manifest_path),
            "screen_open_lock_sha256": _sha256(screen_lock_path),
            "input_manifest_sha256": _sha256(input_manifest_path),
            "baseline_protocol_sha256": _sha256(protocol_path),
            "candidate_protocol_sha256": _sha256(candidate_protocol_path),
            "code_sha256": {
                "qualitative_figures.py": _sha256(Path(__file__).resolve()),
                "run_baselines.py": _sha256(Path(run_baselines.__file__).resolve()),
                "run_candidates.py": _sha256(Path(run_candidates.__file__).resolve()),
                "runner.py": _sha256(Path(runner.__file__).resolve()),
                "task_a_models.py": _sha256(Path(task_a_models.__file__).resolve()),
            },
            "figure_font": {
                "path": str(_CJK_FONT_PATH) if _CJK_FONT is not None else None,
                "family": _CJK_FONT.get_name() if _CJK_FONT is not None else "DejaVu Sans fallback",
                "sha256": _sha256(_CJK_FONT_PATH) if _CJK_FONT is not None else None,
            },
            "artifacts": artifacts,
        },
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="生成仅来自 Task A diagnostic 组的重建与残差图")
    parser.add_argument("--baseline-run", required=True, help="Task A baseline run 路径")
    parser.add_argument("--candidate-run", required=True, help="已完成 screen 的 candidate run 路径")
    parser.add_argument("--output-dir", required=True, help="全新定性图输出目录，已存在时失败")
    args = parser.parse_args()
    output = generate(args.baseline_run, args.candidate_run, args.output_dir)
    print(f"已生成 Task A diagnostic 图像：{output}")


if __name__ == "__main__":
    main()
