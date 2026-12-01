"""Phase H H4 有界噪声适应实验与一次性评价。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from experiments.phase_g_sar_jdsr_20261201 import runner as phase_g_runner
from experiments.phase_g_sar_jdsr_20261201 import task_a_data as phase_g_data
from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction, reference_masks
from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_edsr, parameter_counts
from experiments.phase_h_sar_jdsr_20261202.phase_h_data import (
    SCENE_TYPES,
    _bright_point_field_with_parameters,
    _generator_point_mask,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import (
    METRIC_CONTRACT_VERSION,
    bright_point_metrics,
    generator_point_diagnostics,
    high_intensity_pixel_roi,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol
from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import freeze_checkpoints, sha256_file


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
PROTOCOL = REPO / "protocols/mmcanet_phase_h/phase_h_noise_robustness_v1_cuda.json"
DEFAULT_OUTPUT = PACKAGE / "evidence/h4_noise_adaptation_20261202_cuda_v1"
PROTOCOL_ID = "phase_h_noise_adaptation_v1_cuda"
GENERATOR_VERSION = "phase_h_noise_adaptation_v1"
SEED_NAMESPACE = "phase-h-noise-adaptation-v1"
RANGES = {
    "h4_train": (300000, 300512),
    "h4_selection": (300512, 300576),
    "h4_diagnostic": (300576, 300640),
    "h4_evaluation": (300640, 300768),
}
REGIMES = ("L4_only", "L1_only", "mixed_equal")
METRICS = (
    "psnr_db", "rmse", "mae", "ssim", "edge_correlation",
    "edge_strength_absolute_ratio_deviation", "flat_region_mae", "background_mae",
    "bright_point_signed_mean_bias", "bright_point_absolute_mean_bias", "bright_point_pixel_mae",
    "prediction_clipped_fraction",
)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _json_new(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _csv_new(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝写入空 CSV：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _role(group_id: int) -> str:
    if isinstance(group_id, bool) or not isinstance(group_id, (int, np.integer)):
        raise ValueError("group_id 必须为整数")
    for name, (start, stop) in RANGES.items():
        if start <= int(group_id) < stop:
            return name
    raise ValueError(f"H4 group_id 不在冻结 namespace：{group_id}")


def make_h4_sample(group_id: int, looks: int) -> dict[str, Any]:
    """生成与 H1 同观测退化但采用 H4 独立场景/noise seed namespace 的样本。"""
    role = _role(group_id)
    if looks not in (1, 4):
        raise ValueError("H4 looks 仅允许 1 或 4")
    group_id = int(group_id)
    scene_seed = phase_g_data.derive_seed(f"{SEED_NAMESPACE}:group:{group_id:06d}")
    rng = np.random.default_rng(scene_seed)
    scene_type = SCENE_TYPES[group_id % len(SCENE_TYPES)]
    point_parameters: list[dict[str, float]] = []
    if scene_type == "piecewise_regions":
        field = phase_g_data._piecewise_field(rng, phase_g_data.HR_SIZE)
    elif scene_type == "continuous_geometry":
        field = phase_g_data._geometry_field(rng, phase_g_data.HR_SIZE)
    elif scene_type == "multiscale_texture":
        field = phase_g_data._multiscale_field(rng, phase_g_data.HR_SIZE)
    elif scene_type == "sparse_bright_points":
        field, point_parameters = _bright_point_field_with_parameters(rng, phase_g_data.HR_SIZE)
    else:
        field = 0.55 * phase_g_data._geometry_field(rng, phase_g_data.HR_SIZE) + 0.45 * phase_g_data._multiscale_field(rng, phase_g_data.HR_SIZE)
    reference = phase_g_data._normalize_scene(field)
    clean_lr = phase_g_data.area_downsample2(
        phase_g_data.blur_reflect(reference, phase_g_data.gaussian_psf())
    )
    noise_seed = phase_g_data.derive_seed(f"{SEED_NAMESPACE}:noise:{group_id:06d}:L={looks}")
    speckle = phase_g_data.sample_gamma_speckle(clean_lr.shape, looks=looks, seed=noise_seed)
    observation = (clean_lr * speckle).astype(np.float32)
    return {
        "group_id": group_id, "role": role, "scene_type": scene_type,
        "generator_version": GENERATOR_VERSION, "scene_seed": scene_seed,
        "noise_seed": noise_seed, "looks": int(looks), "reference": reference,
        "clean_lr": clean_lr, "speckle": speckle, "observation": observation,
        "point_parameters": point_parameters,
        "generator_point_mask": _generator_point_mask(reference.shape, point_parameters),
    }


def _array_hash(array: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
    return hashlib.sha256(data.tobytes(order="C")).hexdigest()


def _mask_hash(mask: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(mask, dtype=np.uint8))
    return hashlib.sha256(f"{data.shape[0]}x{data.shape[1]}:".encode("ascii") + data.tobytes(order="C")).hexdigest()


def _write_manifests(root: Path, role: str, ids: Sequence[int], looks: Sequence[int], samples: Mapping[tuple[int, int], Mapping[str, Any]]) -> dict[str, Any]:
    input_path = root / "manifests" / f"{role}_input_manifest.csv"
    mask_path = root / "manifests" / f"{role}_mask_manifest.csv"
    if input_path.exists() or mask_path.exists():
        raise FileExistsError(f"H4 manifest 已存在：{role}")
    input_rows, mask_rows = [], []
    for group_id in ids:
        for look in looks:
            sample = samples[(int(group_id), int(look))]
            if sample["role"] != role:
                raise ValueError("H4 manifest role 不匹配")
            input_rows.append({
                "group_id": int(group_id), "role": role, "scene_type": sample["scene_type"],
                "looks": int(look), "generator_version": sample["generator_version"],
                "scene_seed": sample["scene_seed"], "noise_seed": sample["noise_seed"],
                "reference_sha256": _array_hash(sample["reference"]),
                "clean_lr_sha256": _array_hash(sample["clean_lr"]),
                "speckle_sha256": _array_hash(sample["speckle"]),
                "observation_sha256": _array_hash(sample["observation"]),
            })
            mask_rows.append({
                "group_id": int(group_id), "role": role, "looks": int(look),
                "high_intensity_roi_sha256": _mask_hash(high_intensity_pixel_roi(sample["reference"])),
                "generator_point_mask_sha256": _mask_hash(sample["generator_point_mask"]),
                "point_parameters_json": json.dumps(sample["point_parameters"], sort_keys=True, separators=(",", ":"), allow_nan=False),
            })
    _csv_new(input_path, input_rows)
    _csv_new(mask_path, mask_rows)
    return {
        "input_path": input_path.relative_to(root).as_posix(), "input_rows": len(input_rows), "input_sha256": _sha(input_path),
        "mask_path": mask_path.relative_to(root).as_posix(), "mask_rows": len(mask_rows), "mask_sha256": _sha(mask_path),
    }


def _materialize(ids: Sequence[int], looks: Sequence[int]) -> dict[tuple[int, int], dict[str, Any]]:
    return {(int(group), int(look)): make_h4_sample(int(group), int(look)) for group in ids for look in looks}


def _tensors(samples: Mapping[tuple[int, int], Mapping[str, Any]], ids: Sequence[int], looks: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    selected = [samples[(int(group), int(look))] for look in looks for group in ids]
    return (
        torch.from_numpy(np.stack([item["reference"] for item in selected])[:, None]),
        torch.from_numpy(np.stack([item["observation"] for item in selected])[:, None]),
    )


def _environment() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    return {
        "python_executable": sys.executable, "python_version": platform.python_version(),
        "platform": platform.platform(), "logical_cpu_count": os.cpu_count(),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "cuda_available": bool(torch.cuda.is_available()), "cuda_version": torch.version.cuda,
        "device": "cuda:0", "gpu_name": props.name, "gpu_total_memory_bytes": int(props.total_memory),
        "torch_threads": int(torch.get_num_threads()),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def _rng_fingerprint(seed: int) -> dict[str, str | int]:
    phase_g_runner.seed_everything(seed)
    return {
        "seed": seed,
        "python_state_sha256": hashlib.sha256(repr(random.getstate()).encode("utf-8")).hexdigest(),
        "numpy_state_sha256": hashlib.sha256(repr(np.random.get_state()).encode("utf-8")).hexdigest(),
        "torch_cpu_state_sha256": hashlib.sha256(torch.get_rng_state().cpu().numpy().tobytes()).hexdigest(),
        "batch_generator_state_sha256": hashlib.sha256(torch.Generator(device="cpu").manual_seed(seed).get_state().numpy().tobytes()).hexdigest(),
    }


def _open_h4_evaluation_once(root: Path, protocol_path: Path, protocol: Mapping[str, Any], protocol_sha: str) -> dict[str, Any]:
    lock_path = root / "evaluation_open_lock.json"
    if lock_path.exists():
        raise FileExistsError("H4 evaluation 已开门；禁止重复生成或用于调参")
    frozen = json.loads((root / "all_checkpoints_frozen.json").read_text(encoding="utf-8"))
    if frozen.get("protocol_id") != protocol["protocol_id"] or frozen.get("protocol_sha256") != protocol_sha or not frozen.get("all_checkpoints_frozen"):
        raise ValueError("H4 checkpoint 冻结记录与协议不匹配")
    expected = {(regime, int(seed)) for regime in REGIMES for seed in protocol["training"]["seeds"]}
    observed = set()
    for item in frozen["checkpoints"]:
        key = (item["method"], int(item["seed"]))
        path = root / item["path"]
        if key not in expected or key in observed or sha256_file(path) != item["sha256"]:
            raise ValueError(f"H4 checkpoint 冻结集合或 SHA 不匹配：{key}")
        observed.add(key)
    if observed != expected:
        raise ValueError("H4 checkpoint 不完整")
    spec = protocol["groups"]["evaluation"]
    result = {
        "schema_version": 1, "open_count": 1, "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha, "evaluation_group_ids": list(range(*spec["group_ids_half_open"])),
        "looks": list(spec["looks"]), "all_checkpoints_frozen": True,
        "checkpoint_freeze_sha256": _sha(root / "all_checkpoints_frozen.json"),
        "must_not_be_repeated_or_used_for_tuning": True,
        "test_set_accessed": False, "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    _json_new(lock_path, result)
    return result


def _metric_row(prediction: np.ndarray, sample: Mapping[str, Any], regime: str, seed: int, look: int) -> dict[str, Any]:
    ref = np.asarray(sample["reference"], dtype=np.float32)
    masks = reference_masks(ref)
    roi = high_intensity_pixel_roi(ref)
    if not np.array_equal(masks["bright_point"], roi):
        raise ValueError("H4 高强度 ROI 与冻结合同不一致")
    return {
        "regime": regime, "method": "EDSR_joint", "seed": seed,
        "group_id": sample["group_id"], "scene_type": sample["scene_type"],
        "looks": look, "generator_version": sample["generator_version"],
        **evaluate_prediction(prediction, ref, masks=masks),
        **bright_point_metrics(prediction, ref, roi),
        **generator_point_diagnostics(prediction, ref, sample["point_parameters"]),
    }


def _estimate(rows: list[dict[str, str]], *, regime_a: str, regime_b: str, metric: str, look: int, seeds: list[int], groups: list[int], bootstrap_seed: int, resamples: int) -> dict[str, float]:
    values = {}
    for row in rows:
        if row["regime"] not in (regime_a, regime_b) or int(row["looks"]) != look:
            continue
        value = abs(float(row["edge_strength_ratio"]) - 1.0) if metric == "edge_strength_absolute_ratio_deviation" else float(row[metric])
        values[(row["regime"], int(row["seed"]), int(row["group_id"]))] = value
    expected = {(regime, seed, group) for regime in (regime_a, regime_b) for seed in seeds for group in groups}
    if values.keys() != expected:
        raise ValueError(f"H4 统计配对不完整：{metric}/{look}")
    matrix = np.asarray([
        [values[(regime_a, seed, group)] - values[(regime_b, seed, group)] for group in groups]
        for seed in seeds
    ], dtype=np.float64)
    rng = np.random.default_rng(bootstrap_seed)
    seed_idx = rng.integers(0, len(seeds), size=(resamples, len(seeds)))
    group_idx = rng.integers(0, len(groups), size=(resamples, len(groups)))
    draws = matrix[seed_idx[:, :, None], group_idx[:, None, :]].mean(axis=(1, 2))
    lo, hi = np.percentile(draws, (2.5, 97.5))
    return {"mean_difference": float(matrix.mean()), "ci95_lower": float(lo), "ci95_upper": float(hi), "per_seed_mean": {str(seed): float(matrix[i].mean()) for i, seed in enumerate(seeds)}}


def _statistics(rows: list[dict[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    seeds = [int(x) for x in protocol["training"]["seeds"]]
    start, stop = protocol["groups"]["evaluation"]["group_ids_half_open"]
    groups = list(range(start, stop))
    rules = protocol["decision_rules"]
    metrics = ["psnr_db", *rules["guardrails"].keys()]
    expected = {
        (regime, seed, group, look)
        for regime, looks in (("L4_only", (1, 4)), ("L1_only", (1,)), ("mixed_equal", (1, 4)))
        for seed in seeds for group in groups for look in looks
    }
    observed = set()
    for row in rows:
        key = (str(row["regime"]), int(row["seed"]), int(row["group_id"]), int(row["looks"]))
        if key in observed or key not in expected:
            raise ValueError(f"H4 evaluation 行集合含重复或协议外条目：{key}")
        observed.add(key)
        for metric in METRICS:
            column = "edge_strength_ratio" if metric == "edge_strength_absolute_ratio_deviation" else metric
            value = abs(float(row[column]) - 1.0) if metric == "edge_strength_absolute_ratio_deviation" else float(row[column])
            if not np.isfinite(value):
                raise ValueError(f"H4 必需指标出现非有限值：{metric}")
    if observed != expected:
        raise ValueError(f"H4 evaluation 行集合不完整：missing={len(expected - observed)}")
    comparisons: dict[str, Any] = {}
    for label, regime_a, regime_b, look in (
        ("D_minus_A_L1", "mixed_equal", "L4_only", 1),
        ("C_minus_A_L1", "L1_only", "L4_only", 1),
        ("D_minus_A_L4", "mixed_equal", "L4_only", 4),
    ):
        comparisons[label] = {
            metric: _estimate(rows, regime_a=regime_a, regime_b=regime_b, metric=metric, look=look, seeds=seeds, groups=groups, bootstrap_seed=int(protocol["decision_rules"]["seed"]), resamples=int(protocol["decision_rules"]["resamples"]))
            for metric in metrics
        }
    def guardrails_pass(comp: Mapping[str, Any]) -> tuple[bool, dict[str, bool]]:
        checks = {}
        for metric, rule in rules["guardrails"].items():
            value = comp[metric][rule["endpoint"]]
            bound = float(rule.get("min", rule.get("max")))
            checks[metric] = value >= bound if "min" in rule else value <= bound
        return all(checks.values()), checks
    primary = comparisons["D_minus_A_L1"]
    primary_guards_pass, primary_guard_checks = guardrails_pass(primary)
    primary_gain = primary["psnr_db"]
    primary_supported = (
        primary_gain["mean_difference"] >= float(rules["l1_gain_mean_min_db"])
        and primary_gain["ci95_lower"] > float(rules["l1_gain_ci95_lower_gt_db"])
        and primary_guards_pass
    )
    shift_record = comparisons["C_minus_A_L1"]
    shift = shift_record["psnr_db"]
    shift_guards_pass, shift_guard_checks = guardrails_pass(shift_record)
    shift_supported = (
        shift["mean_difference"] >= float(rules["l1_gain_mean_min_db"])
        and shift["ci95_lower"] > float(rules["l1_gain_ci95_lower_gt_db"])
        and shift_guards_pass
    )
    retention = comparisons["D_minus_A_L4"]
    retention_guards_pass, retention_guard_checks = guardrails_pass(retention)
    retention_supported = retention["psnr_db"]["ci95_lower"] >= float(rules["l4_retention_ci95_lower_gt_db"]) and retention_guards_pass
    absolute = {}
    by_scene = {}
    for regime, look in (("L4_only", 4), ("L4_only", 1), ("L1_only", 1), ("mixed_equal", 1), ("mixed_equal", 4)):
        selected = [row for row in rows if row["regime"] == regime and int(row["looks"]) == look]
        values = {}
        for metric in METRICS:
            column = "edge_strength_ratio" if metric == "edge_strength_absolute_ratio_deviation" else metric
            metric_values = np.asarray([float(row[column]) for row in selected], dtype=np.float64)
            if metric == "edge_strength_absolute_ratio_deviation":
                metric_values = np.abs(metric_values - 1.0)
            values[metric] = {
                "mean": float(metric_values.mean()),
                "median": float(np.median(metric_values)),
                "sample_std": float(metric_values.std(ddof=1)) if metric_values.size > 1 else 0.0,
                "groups": int(metric_values.size),
            }
        absolute[f"{regime}:L{look}"] = values
        for scene_name in sorted({row["scene_type"] for row in selected}):
            scene_rows = [row for row in selected if row["scene_type"] == scene_name]
            by_scene[f"{regime}:L{look}:{scene_name}"] = {
                metric: float(np.mean([
                    abs(float(row["edge_strength_ratio"]) - 1.0)
                    if metric == "edge_strength_absolute_ratio_deviation"
                    else float(row[metric])
                    for row in scene_rows
                ]))
                for metric in METRICS
            }
            by_scene[f"{regime}:L{look}:{scene_name}"]["groups"] = len(scene_rows)
    return {
        "absolute_by_regime_look": absolute,
        "scene_category_mean_by_regime_look": by_scene,
        "comparisons": comparisons,
        "decisions": {
            "training_noise_mismatch_supported": shift_supported,
            "training_noise_mismatch_guardrails": shift_guard_checks,
            "mixed_training_l1_gain_supported": primary_supported,
            "mixed_training_l4_retention_supported": retention_supported,
            "primary_l1_guardrails": primary_guard_checks,
            "l4_retention_guardrails": retention_guard_checks,
            "interpretation_boundary": "仅限 Phase H 新组的归一化合成表示域；L 不解释为真实 SAR 产品 ENL。",
        },
    }


def _write_stage_config(output: Path, protocol: Mapping[str, Any], protocol_sha: str, regime: str, seed: int, train_manifest: str, selection_manifest: str) -> dict[str, Any]:
    record = {
        "protocol_id": protocol["protocol_id"], "protocol_sha256": protocol_sha,
        "regime": regime, "method": "EDSR_joint", "seed": seed,
        "architecture": protocol["training"]["model"],
        "updates": int(protocol["training"]["updates_per_regime_seed"]),
        "batch_size": int(protocol["training"]["batch_size"]),
        "learning_rate": float(protocol["training"]["learning_rate"]),
        "optimizer": protocol["training"]["optimizer"], "loss": protocol["training"]["loss"],
        "selection_every_updates": int(protocol["training"]["selection_every_updates"]),
        "training_looks": protocol["training"]["regimes"][regime]["training_looks"],
        "selection_looks": protocol["training"]["regimes"][regime]["selection_looks"],
        "train_manifest_sha256": train_manifest, "selection_manifest_sha256": selection_manifest,
    }
    record["config_sha256"] = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _json_new(output / "configs" / f"{regime}_seed{seed}.json", record)
    return record


def run(output: Path = DEFAULT_OUTPUT, protocol_path: Path = PROTOCOL) -> Path:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_sha = verify_frozen_protocol(protocol.get("protocol_id", ""), protocol_bytes)
    if protocol.get("protocol_id") != PROTOCOL_ID or protocol["domain"]["generator_version"] != GENERATOR_VERSION:
        raise ValueError("H4 协议 ID 或生成器版本不匹配")
    if protocol["resources"]["device"] != "cuda:0" or not protocol["resources"]["cuda_required"] or not torch.cuda.is_available():
        raise RuntimeError("H4 冻结协议要求提权环境中可用的 cuda:0")
    for role, name in (("train", "train"), ("selection", "selection"), ("diagnostic", "diagnostic"), ("evaluation", "evaluation")):
        if protocol["groups"][role]["group_ids_half_open"] != list(RANGES[f"h4_{name}"]):
            raise ValueError(f"H4 {role} group ID 与冻结 namespace 不匹配")
    if protocol["training"]["seeds"] != [20261221, 20261222, 20261223] or set(protocol["training"]["seeds"]) & {20261211, 20261212, 20261213}:
        raise ValueError("H4 必须使用预登记的新 training seeds")
    if output.exists():
        raise FileExistsError(f"拒绝覆盖既有 H4 run：{output}")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(int(protocol["resources"]["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(0)
    code_paths = (
        "experiments/phase_g_sar_jdsr_20261201/runner.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_data.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_metrics.py",
        "experiments/phase_g_sar_jdsr_20261201/task_a_models.py",
        "experiments/phase_h_sar_jdsr_20261202/phase_h_data.py",
        "experiments/phase_h_sar_jdsr_20261202/phase_h_metrics.py",
        "experiments/phase_h_sar_jdsr_20261202/phase_h_noise.py",
    )
    metric_contract_path = REPO / "protocols/mmcanet_phase_h/phase_h_metric_contract_v1.json"
    git_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()
    git_branch = subprocess.run(["git", "branch", "--show-current"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()
    git_dirty = bool(subprocess.run(["git", "status", "--short", "--untracked-files=all"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip())
    _json_new(output / "source_hashes.json", {
        "code_source_sha256": {path: _sha(REPO / path) for path in code_paths},
        "metric_contract_sha256": _sha(metric_contract_path),
        "protocol_sha256": protocol_sha,
    })
    _json_new(output / "protocol.json", protocol)
    _json_new(output / "metric_contract.json", json.loads(metric_contract_path.read_text(encoding="utf-8")))
    _json_new(output / "environment.json", _environment())
    _json_new(output / "run_manifest.json", {
        "protocol_id": PROTOCOL_ID, "protocol_sha256": protocol_sha,
        "git_commit": git_commit, "git_branch": git_branch, "git_dirty": git_dirty,
        "metric_contract_version": METRIC_CONTRACT_VERSION,
        "metric_contract_sha256": _sha(metric_contract_path),
        "historical_test_or_confirmation_payload_accessed": False,
        "test_set_accessed": False, "test_set_used": False,
        "group_roles_disjoint": True, "h1_evaluation_groups_reused": False,
        "all_regimes_share_source_groups": True,
    })
    (output / "command.txt").write_text(f"{sys.executable} -m experiments.phase_h_sar_jdsr_20261202.phase_h_noise --protocol {protocol_path} --output {output}\n", encoding="utf-8")

    train_spec, selection_spec, diagnostic_spec = (protocol["groups"][key] for key in ("train", "selection", "diagnostic"))
    train_ids = list(range(*train_spec["group_ids_half_open"]))
    selection_ids = list(range(*selection_spec["group_ids_half_open"]))
    diagnostic_ids = list(range(*diagnostic_spec["group_ids_half_open"]))
    train_looks = [1, 4]
    train_samples = _materialize(train_ids, train_looks)
    selection_samples = _materialize(selection_ids, train_looks)
    diagnostic_samples = _materialize(diagnostic_ids, train_looks)
    manifest_rows = {}
    for role, ids, samples in (("h4_train", train_ids, train_samples), ("h4_selection", selection_ids, selection_samples), ("h4_diagnostic", diagnostic_ids, diagnostic_samples)):
        manifest_rows[role] = _write_manifests(output, role, ids, train_looks, samples)
    _json_new(output / "non_evaluation_manifests.json", manifest_rows)
    _json_new(output / "group_manifest.json", {
        "train_group_ids": train_ids, "selection_group_ids": selection_ids,
        "diagnostic_group_ids": diagnostic_ids,
        "evaluation_group_ids": list(range(*protocol["groups"]["evaluation"]["group_ids_half_open"])),
        "roles_disjoint": True, "h1_group_ids_reused": False,
        "evaluation_groups_generated_before_checkpoint_freeze": False,
        "test_set_accessed": False, "historical_confirmation_payload_accessed": False,
    })
    _json_new(output / "pre_evaluation_gate_freeze.json", {
        "protocol_sha256": protocol_sha,
        "decision_rules": protocol["decision_rules"],
        "condition_matrix": protocol["condition_matrix"],
        "evaluation_group_ids": list(range(*protocol["groups"]["evaluation"]["group_ids_half_open"])),
        "evaluation_looks": protocol["groups"]["evaluation"]["looks"],
        "evaluation_groups_generated": False,
        "all_checkpoints_required_before_evaluation": True,
        "historical_confirmation_payload_accessed": False,
        "test_set_accessed": False,
    })

    rng_rows, training_rows, selection_rows = [], [], []
    stage_records, checkpoint_records = [], []
    model_cache = {}
    methods = {regime: {} for regime in REGIMES}
    frozen_protocol = {"protocol_id": PROTOCOL_ID, "protocol_sha256": protocol_sha, "training": {"seeds": protocol["training"]["seeds"], "methods": methods}}
    for seed in protocol["training"]["seeds"]:
        seed = int(seed)
        for regime in REGIMES:
            rng_rows.append({"regime": regime, **_rng_fingerprint(seed)})
            train_look_set = protocol["training"]["regimes"][regime]["training_looks"]
            selection_look_set = protocol["training"]["regimes"][regime]["selection_looks"]
            train_x, train_y = _tensors(train_samples, train_ids, train_look_set)
            sel_x, sel_y = _tensors(selection_samples, selection_ids, selection_look_set)
            phase_g_runner.seed_everything(seed)
            model = build_edsr(scale=2, num_feat=16, num_blocks=4).to("cuda:0")
            parameter_count, trainable_count = parameter_counts(model)
            if parameter_count != 30465 or trainable_count != 30465:
                raise ValueError("H4 EDSR parameter count 不符合冻结协议")
            train_manifest = manifest_rows["h4_train"]["input_sha256"]
            selection_manifest = manifest_rows["h4_selection"]["input_sha256"]
            config = _write_stage_config(output, protocol, protocol_sha, regime, seed, train_manifest, selection_manifest)
            stage_dir = output / "checkpoints" / f"{regime}_seed{seed}"
            stage_dir.mkdir(parents=True, exist_ok=False)
            print(f"H4 开始训练 regime={regime} seed={seed}，updates=5000，设备=cuda:0。", flush=True)
            result = phase_g_runner.fit_supervised(
                model, train_y, train_x, selection_inputs=sel_y, selection_targets=sel_x,
                config={"updates": int(config["updates"]), "batch_size": int(config["batch_size"]),
                        "learning_rate": float(config["learning_rate"]), "eval_every": int(config["selection_every_updates"]),
                        "seed": seed, "config_hash": config["config_sha256"]},
                checkpoint_dir=stage_dir, run_key=f"{regime}_seed{seed}",
            )
            selected = stage_dir / "selected_best.pt"
            phase_g_runner.save_checkpoint_new(selected, {
                "schema_version": 1, "method": regime, "seed": seed,
                "config_sha256": config["config_sha256"], "protocol_sha256": protocol_sha,
                "selected_update": int(result["best_step"]),
                "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
                "model_state": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
            })
            latest = Path(result["latest_checkpoint"]).resolve()
            stage_records.append({
                "regime": regime, "seed": seed, "updates": int(result["updates"]),
                "best_step": int(result["best_step"]), "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
                "mean_training_l1": float(result["mean_training_l1"]), "elapsed_seconds": float(result["elapsed_seconds"]),
                "updates_per_second": float(result["updates_per_second"]), "parameters": parameter_count,
                "trainable_parameters": trainable_count, "config_sha256": config["config_sha256"],
                "selected_checkpoint_path": str(selected.relative_to(output)), "selected_checkpoint_sha256": sha256_file(selected),
                "latest_training_checkpoint_path": str(latest.relative_to(output)), "latest_training_checkpoint_sha256": sha256_file(latest),
            })
            checkpoint_records.append({"method": regime, "seed": seed, "path": str(selected), "sha256": sha256_file(selected), "selected_update": int(result["best_step"]), "parameters": parameter_count, "config_sha256": config["config_sha256"]})
            training_rows.extend({"regime": regime, "seed": seed, **row} for row in result["training_log"])
            selection_rows.extend({"regime": regime, "seed": seed, **row} for row in result["selection_log"])
            _csv_new(output / "training_logs" / f"{regime}_seed{seed}_train.csv", result["training_log"])
            _csv_new(output / "training_logs" / f"{regime}_seed{seed}_selection.csv", result["selection_log"])
            model_cache[(regime, seed)] = model.eval()
            del result, train_x, train_y, sel_x, sel_y
            print(f"H4 完成训练 regime={regime} seed={seed}，best_step={stage_records[-1]['best_step']}，elapsed={stage_records[-1]['elapsed_seconds']:.1f}s。", flush=True)
    _csv_new(output / "training_stage_summary.csv", stage_records)
    _json_new(output / "rng_manifest.json", {"stages": rng_rows, "training_rng_state_embedded_in_checkpoints": True})
    _csv_new(output / "training_log.csv", training_rows)
    _csv_new(output / "selection_metrics.csv", selection_rows)
    frozen = freeze_checkpoints(output, checkpoint_records, frozen_protocol, protocol_sha256=protocol_sha)
    frozen_rows = {(item["method"], int(item["seed"])): {**item, "path": output / item["path"]} for item in frozen["checkpoints"]}

    diagnostic_rows = []
    for regime in REGIMES:
        for seed in protocol["training"]["seeds"]:
            model = model_cache[(regime, int(seed))]
            for look in (1, 4):
                _, diagnostic_inputs = _tensors(diagnostic_samples, diagnostic_ids, [look])
                preds = phase_g_runner.predict_tensor(model, diagnostic_inputs, batch_size=16)
                for index, group in enumerate(diagnostic_ids):
                    diagnostic_rows.append(_metric_row(preds[index], diagnostic_samples[(group, look)], regime, int(seed), look))
    _csv_new(output / "diagnostic_per_group_metrics.csv", diagnostic_rows)
    _json_new(output / "diagnostic_summary.json", {"rows": len(diagnostic_rows), "groups": len(diagnostic_ids), "regimes": list(REGIMES), "seeds": protocol["training"]["seeds"], "looks": [1, 4], "used_for_model_selection": False})
    del model_cache, train_samples, selection_samples, diagnostic_samples

    lock = _open_h4_evaluation_once(output, protocol_path, protocol, protocol_sha)
    eval_spec = protocol["groups"]["evaluation"]
    eval_ids = list(range(*eval_spec["group_ids_half_open"]))
    eval_looks = [1, 4]
    eval_samples = _materialize(eval_ids, eval_looks)
    eval_manifest = _write_manifests(output, "h4_evaluation", eval_ids, eval_looks, eval_samples)
    _json_new(output / "evaluation_manifest_summary.json", eval_manifest)
    eval_rows = []
    eval_matrix = (
        ("L4_only", 1), ("L4_only", 4),
        ("L1_only", 1),
        ("mixed_equal", 1), ("mixed_equal", 4),
    )
    for seed in protocol["training"]["seeds"]:
        for regime, look in eval_matrix:
            frozen_row = frozen_rows[(regime, int(seed))]
            checkpoint_path = frozen_row["path"]
            if sha256_file(checkpoint_path) != frozen_row["sha256"]:
                raise ValueError("H4 evaluation checkpoint SHA 已变化")
            model = build_edsr(scale=2, num_feat=16, num_blocks=4).to("cuda:0")
            checkpoint = torch.load(checkpoint_path, map_location="cuda:0", weights_only=False)
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.eval()
            _, eval_inputs = _tensors(eval_samples, eval_ids, [look])
            predictions = phase_g_runner.predict_tensor(model, eval_inputs, batch_size=16)
            if predictions.shape != (len(eval_ids), 64, 64):
                raise ValueError("H4 evaluation 输出尺寸不符合 64×64 契约")
            for index, group in enumerate(eval_ids):
                eval_rows.append(_metric_row(predictions[index], eval_samples[(group, look)], regime, int(seed), look))
            del model, checkpoint, predictions, eval_inputs
    _csv_new(output / "evaluation_per_group_metrics.csv", eval_rows)
    _json_new(output / "evaluation_summary.json", {
        "rows": len(eval_rows), "groups": len(eval_ids), "regimes": list(REGIMES),
        "seeds": protocol["training"]["seeds"], "looks": eval_looks,
        "conditions": protocol["condition_matrix"], "evaluation_open_count": lock["open_count"],
        "test_set_accessed": False, "historical_confirmation_payload_accessed": False,
    })
    # Convert all numeric records to text exactly as read back from the persisted CSV before statistics.
    with (output / "evaluation_per_group_metrics.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        persisted_rows = list(csv.DictReader(stream))
    stats = _statistics(persisted_rows, protocol)
    _json_new(output / "h4_statistical_summary.json", stats)
    _json_new(output / "h4_machine_decision.json", {
        "schema_version": 1, "protocol_id": PROTOCOL_ID, "protocol_sha256": protocol_sha,
        "training_noise_mismatch_supported": stats["decisions"]["training_noise_mismatch_supported"],
        "mixed_training_l1_gain_supported": stats["decisions"]["mixed_training_l1_gain_supported"],
        "mixed_training_l4_retention_supported": stats["decisions"]["mixed_training_l4_retention_supported"],
        "h1_m3_promotion": "NOT_PROMOTED", "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
        "l_interpretation": "受控合成分布参数；不等同于实测 ENL 或真实产品视数。",
    })
    elapsed = time.perf_counter() - started
    _json_new(output / "runtime.json", {"wall_clock_seconds": elapsed, "wall_clock_cap_seconds": protocol["resources"]["wall_clock_cap_seconds"], "within_budget": elapsed <= protocol["resources"]["wall_clock_cap_seconds"]})
    if elapsed > float(protocol["resources"]["wall_clock_cap_seconds"]):
        raise RuntimeError("H4 超出冻结墙钟预算")
    print(f"H4 A/B/C/D 噪声适应完成：{output}；墙钟 {elapsed/60:.1f} 分钟。", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.output.resolve(), args.protocol.resolve())


if __name__ == "__main__":
    main()
