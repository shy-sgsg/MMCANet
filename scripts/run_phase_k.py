"""Phase K 固定协议的训练、统计机制、checkpoint 冻结与 Screen 入口。"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.phase_k_data import materialize_cohort
from scripts.phase_k_screen_integrity import expected_group_metadata, verify_capture_chain
from scripts.phase_k_screen_validation import validate_screen_rows
from scripts.phase_k_metrics import evaluate_csd_decomposition, evaluate_phase_k
from scripts.phase_k_models import (
    build_phase_k_model,
    estimate_convolution_macs,
    parameter_counts,
)
from scripts.phase_k_robustness import perturb_supervision_target, simulate_reference_supervision_bias
from scripts.phase_k_statistics import (
    evaluate_guardrail_suite,
    paired_group_bootstrap,
    route_a_primary_tests,
    route_b_noninferiority,
)
from scripts.phase_k_theory import monte_carlo_supervision
from scripts.phase_k_training import (
    load_model_checkpoint,
    profile_inference,
    run_gpu_preflight,
    train_model,
)

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/phase_k/phase_k_protocol_v5.json"
EXPERIMENT_ROOT = ROOT / "experiments/phase_k_synthetic_20261211_v5"
RUNS_ROOT = EXPERIMENT_ROOT / "runs"
MANIFESTS_ROOT = EXPERIMENT_ROOT / "manifests"


@contextmanager
def _single_training_writer_lock(lock_path: Path | None = None):
    if lock_path is None:
        identity = hashlib.sha256(str(ROOT.resolve()).encode("utf-8")).hexdigest()[:16]
        lock_path = Path(tempfile.gettempdir()) / f"phase_k_training_{identity}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError as error:
            raise RuntimeError("检测到另一个 Phase K 训练写入进程，拒绝并发启动") from error
        yield lock_path
    finally:
        if locked:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
INITIAL_SEED = 2026121001
FORMAL_SEEDS = (2026121101, 2026121102, 2026121103)
FEATURES = 32
BLOCKS = 8
TRAINING_BATCH_SIZE = 64
INITIAL_A_METHODS = ("K-A0", "K-A1", "K-A2", "K-A3-C1", "K-A3-C2", "K-A4", "K-A5")
CSD_METHODS = ("K-A2", "K-A3-C1", "K-A3-C2")


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            raise FileExistsError(f"已有文件与本次内容不一致，拒绝覆盖：{path}")
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def _load_protocol() -> tuple[dict[str, Any], str]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if tuple(protocol["route_a"]["formal_seeds"]) != FORMAL_SEEDS:
        raise ValueError("runner formal seeds 与冻结协议不一致")
    if int(protocol["route_a"]["initial_screen"]["seeds"][0]) != INITIAL_SEED:
        raise ValueError("runner 初筛 seed 与冻结协议不一致")
    return protocol, _file_hash(PROTOCOL_PATH)


def _source_hashes(names: tuple[str, ...]) -> dict[str, str]:
    return {name: _file_hash(ROOT / "scripts" / name) for name in names}


def _cohort_key(role: str, target_mode: str, rho: float, noise_corr: float | None, replicates: int) -> tuple[Any, ...]:
    return (role, target_mode, float(rho), None if noise_corr is None else float(noise_corr), int(replicates))


def _materialize(
    role: str,
    target_mode: str,
    *,
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]],
    rho: float = 0.0,
    noise_corr: float | None = None,
    replicates: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, Any], str]:
    key = _cohort_key(role, target_mode, rho, noise_corr, replicates)
    if key not in cache:
        arrays, manifest = materialize_cohort(
            role,
            target_mode=target_mode,
            reference_replicates=replicates,
            reference_input_correlation=rho,
            noise_correlation_scale=noise_corr,
        )
        cache[key] = (arrays, manifest)
    arrays, manifest = cache[key]
    file_name = f"{role}_{target_mode}_rho{rho:g}_spatial{noise_corr if noise_corr is not None else 'auto'}_r{replicates}.json"
    manifest_path = MANIFESTS_ROOT / file_name
    _write_json_once(manifest_path, manifest)
    return arrays, manifest, _file_hash(manifest_path)


def _model_spec(model_id: str) -> tuple[str, float, float]:
    if model_id == "K-A0":
        return "edsr_joint", 0.0, 0.0
    if model_id in {"K-A1", "K-B0", "K-B1", "K-B2", "K-B3", "K-B4", "K-B5"}:
        return "direct_hr", 0.0, 0.0
    if model_id == "K-A2":
        return "csd_jdsr", 0.0, 0.0
    if model_id == "K-A3-C1":
        return "csd_jdsr", 0.25, 0.02
    if model_id == "K-A3-C2":
        return "csd_jdsr", 0.50, 0.05
    if model_id == "K-A4":
        return "swinir_joint", 0.0, 0.0
    if model_id == "K-A5":
        return "dn_sr_cascade", 0.0, 0.0
    raise ValueError(f"未知模型标识：{model_id}")


def _factory(model_id: str):
    name, _, _ = _model_spec(model_id)
    return lambda: build_phase_k_model(name, features=FEATURES, blocks=BLOCKS)


def _data_mode_for_method(method_id: str) -> tuple[str, str, int, float]:
    if method_id in {"K-A0", "K-A1", "K-A2", "K-A3-C1", "K-A3-C2", "K-A4", "K-A5", "K-B1"}:
        return "clean", "clean", 1, 0.0
    if method_id in {"K-B2", "K-B3", "K-B4"}:
        return "noisy", "noisy", 1, 0.0
    if method_id == "K-B5":
        return "multi_noisy_mean", "multi_noisy_mean", 4, 0.0
    raise ValueError(f"该方法由其他运行复用或不支持直接训练：{method_id}")


def _run_directory(method_id: str, seed: int, robustness: dict[str, Any] | None = None) -> Path:
    run_label = method_id.lower().replace("-", "_")
    if robustness:
        condition = str(robustness.get("name", "stress")).lower().replace("-", "_")
        run_label = f"{run_label}_{condition}"
    return RUNS_ROOT / f"{run_label}_s{seed}"


def _run_training_case(
    *,
    method_id: str,
    seed: int,
    updates: int,
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]],
    stop_after_updates: int | None = None,
    resume: bool = False,
    robustness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    protocol, protocol_sha = _load_protocol()
    scaler_policy = protocol["resources"]["amp_scaler"]
    train_mode, selection_mode, replicates, _ = _data_mode_for_method(method_id)
    rho = float((robustness or {}).get("rho", 0.0))
    spatial_corr = (robustness or {}).get("noise_correlation_scale")
    train, train_manifest, train_manifest_sha = _materialize(
        "train", train_mode, cache=cache, rho=rho, noise_corr=spatial_corr, replicates=replicates
    )
    if selection_mode == "clean":
        selection_role = "selection"
        selection_rho = 0.0
        selection_spatial = None
    else:
        selection_role = "noisy_validation"
        selection_rho = rho
        selection_spatial = spatial_corr
    selection, selection_manifest, selection_manifest_sha = _materialize(
        selection_role, selection_mode, cache=cache, rho=selection_rho,
        noise_corr=selection_spatial, replicates=replicates,
    )
    train_targets = train["targets"] if robustness is None else train["targets"].copy()
    selection_targets = selection["targets"] if robustness is None else selection["targets"].copy()
    if robustness:
        for index, group_id in enumerate(train["group_ids"]):
            train_targets[index, 0] = _perturb_supervision_target(
                train_targets[index, 0], int(group_id), robustness
            )
        for index, group_id in enumerate(selection["group_ids"]):
            selection_targets[index, 0] = _perturb_supervision_target(
                selection_targets[index, 0], int(group_id), robustness
            )
    model_name, lambda_coarse, lambda_structure = _model_spec(method_id)
    if method_id in {"K-A0", "K-A1", "K-A2", "K-A3-C1", "K-A3-C2", "K-A4", "K-A5"}:
        loss_name = "csd_aux" if method_id.startswith("K-A3") or method_id == "K-A2" else "clean_l1"
        selection_rule = "psnr"
    elif method_id == "K-B1":
        loss_name, selection_rule = "clean_mse", "psnr"
    elif method_id == "K-B2":
        loss_name, selection_rule = "noisy_l1", "loss"
    elif method_id == "K-B3":
        loss_name, selection_rule = "noisy_mse", "loss"
    elif method_id == "K-B4":
        loss_name, selection_rule = "gamma_nll", "loss"
    elif method_id == "K-B5":
        loss_name, selection_rule = "multi_noisy_mse", "loss"
    else:
        raise ValueError(f"未定义训练损失：{method_id}")
    if method_id == "K-A2":
        loss_name = "csd_aux"
    selection_target_role = "noisy_validation_target" if selection_rule == "loss" and selection_mode != "clean" else "clean_selection_reference"
    fingerprint = {
        "protocol_sha256": protocol_sha,
        "method_id": method_id,
        "model_name": model_name,
        "features": FEATURES,
        "blocks": BLOCKS,
        "train_manifest_sha256": train_manifest_sha,
        "selection_manifest_sha256": selection_manifest_sha,
        "target_mode": train_mode,
        "selection_target_mode": selection_mode,
        "robustness_condition": dict(robustness or {}),
        "phase_k_source_sha256": _source_hashes((
            "run_phase_k.py", "phase_k_data.py", "phase_k_models.py",
            "phase_k_losses.py", "phase_k_training.py", "phase_k_robustness.py",
        )),
    }
    run_dir = _run_directory(method_id, seed, robustness)
    complete_manifest = run_dir / "manifest.json"
    if run_dir.exists() and complete_manifest.is_file():
        prior = json.loads(complete_manifest.read_text(encoding="utf-8"))
        if prior.get("status") == "complete":
            if not resume:
                raise FileExistsError(f"run 已完成，需显式 --resume 才能跳过：{run_dir}")
            return prior.get("runtime", {"status": "complete", "run_dir": str(run_dir)})
    if run_dir.exists() and not resume:
        raise FileExistsError(f"run 已存在，需 --resume：{run_dir}")
    command_text = " ".join(sys.argv)
    return train_model(
        run_dir=run_dir,
        model_factory=_factory(method_id),
        train_inputs=train["inputs"],
        train_targets=train_targets,
        selection_inputs=selection["inputs"],
        selection_targets=selection_targets,
        seed=seed,
        updates=updates,
        batch_size=TRAINING_BATCH_SIZE,
        learning_rate=3e-4,
        loss_name=loss_name,
        selection_rule=selection_rule,
        selection_target_role=selection_target_role,
        lambda_coarse=lambda_coarse,
        lambda_structure=lambda_structure,
        selection_every=1000,
        checkpoint_every=500,
        gradient_diagnostics_every=1000,
        device="cuda",
        use_amp=True,
        amp_scaler_init_scale=float(scaler_policy["init_scale"]),
        amp_scaler_growth_interval=int(scaler_policy["growth_interval"]),
        input_fingerprint=fingerprint,
        command_text=command_text,
        resume=resume,
        stop_after_updates=stop_after_updates,
    )


def _perturb_supervision_target(target: np.ndarray, group_id: int, condition: dict[str, Any]) -> np.ndarray:
    local_change = None
    if "local_change_scale" in condition:
        tile = int(condition.get("local_tile", 24))
        y = int(group_id % (128 - tile))
        x = int((group_id // 7) % (128 - tile))
        local_change = (slice(y, y + tile), slice(x, x + tile), float(condition["local_change_scale"]))
    return perturb_supervision_target(
        target,
        global_scale=1.0 + float(condition.get("global_delta", 0.0)),
        local_change=local_change,
        shift_x=float(condition.get("shift_x", 0.0)),
        shift_y=float(condition.get("shift_y", 0.0)),
    )


def train_initial_a(args: argparse.Namespace) -> None:
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    methods = INITIAL_A_METHODS
    summaries = {}
    for method in methods:
        result = _run_training_case(
            method_id=method, seed=INITIAL_SEED, updates=20000,
            cache=cache, stop_after_updates=10000,
            resume=args.resume and _run_directory(method, INITIAL_SEED).exists(),
        )
        summaries[method] = result
        print(f"已完成 {method} 初筛到第 {result.get('step', result.get('updates'))} 次更新。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "initial_a_runs.json", summaries)


def decide_csd(args: argparse.Namespace) -> None:
    methods = CSD_METHODS
    scores: dict[str, float] = {}
    slopes: dict[str, list[float]] = {}
    for method in INITIAL_A_METHODS:
        run_dir = RUNS_ROOT / f"{method.lower().replace('-', '_')}_s{INITIAL_SEED}"
        selection_log = run_dir / "selection_log.csv"
        if not selection_log.is_file():
            raise FileNotFoundError(f"缺少 Selection 曲线：{selection_log}")
        with selection_log.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        by_step = {int(row["step"]): float(row["selection_metric"]) for row in rows}
        if not {8000, 9000, 10000}.issubset(by_step):
            raise ValueError(f"{method} 缺少 8k/9k/10k Selection 观测，不能按冻结收敛规则判断")
        if method in methods:
            scores[method] = float(json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["runtime"]["best_selection_metric"])
        slopes[method] = [by_step[9000] - by_step[8000], by_step[10000] - by_step[9000]]
    best_score = max(scores.values())
    near_best = [method for method, score in scores.items() if best_score - score <= 0.01]
    if "K-A2" in near_best:
        selected = "K-A2"
    elif "K-A3-C1" in near_best:
        selected = "K-A3-C1"
    else:
        selected = max(near_best, key=lambda method: scores[method])
    extend = any(values[0] >= 0.05 and values[1] >= 0.05 for values in slopes.values())
    decision = {
        "status": "selection_decided_before_screen",
        "selected_csd_model": selected,
        "selection_psnr_by_csd_candidate": scores,
        "selection_psnr_last_two_1k_gains": slopes,
        "extend_all_initial_models_to_20k": extend,
        "extension_rule": "any initial A candidate gains >=0.05 dB in both 8k-9k and 9k-10k intervals",
        "tie_rule": "within 0.01 dB choose fewer auxiliary terms, then C1",
        "screen_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json_once(EXPERIMENT_ROOT / "initial_a_selection_decision.json", decision)
    print(f"Selection 选择 {selected}；是否全体延长到 20k：{extend}。Screen 尚未访问。", flush=True)


def extend_initial_a(args: argparse.Namespace) -> None:
    decision_path = EXPERIMENT_ROOT / "initial_a_selection_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    if not decision["extend_all_initial_models_to_20k"]:
        raise RuntimeError("冻结的 Selection 规则不要求延长初筛，拒绝追加无必要训练")
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    for method in INITIAL_A_METHODS:
        result = _run_training_case(
            method_id=method, seed=INITIAL_SEED, updates=20000,
            cache=cache, resume=True,
        )
        print(f"已完成 {method} 成对延长至 {result.get('updates', 20000)} 次更新。", flush=True)


def train_formal_a(args: argparse.Namespace) -> None:
    decision = json.loads((EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8"))
    selected = decision["selected_csd_model"]
    methods = ("K-A0", "K-A1", selected, "K-A4", "K-A5")
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    summaries = {}
    for method in methods:
        for seed in FORMAL_SEEDS:
            run_path = _run_directory(method, seed)
            resume_existing = run_path.exists() and (seed == INITIAL_SEED or args.resume)
            result = _run_training_case(
                method_id=method, seed=seed, updates=20000, cache=cache,
                resume=resume_existing,
            )
            summaries[f"{method}_s{seed}"] = result
            print(f"已完成 {method} seed={seed}，状态 {result.get('status', 'complete')}。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "formal_a_runs.json", summaries)


def train_route_b_primary(args: argparse.Namespace) -> None:
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    summaries = {"K-B0": "reused K-A1 exact clean-L1 contract when matched"}
    for method in ("K-B1", "K-B3"):
        for seed in FORMAL_SEEDS:
            result = _run_training_case(
                method_id=method, seed=seed, updates=20000, cache=cache,
                resume=args.resume and _run_directory(method, seed).exists(),
            )
            summaries[f"{method}_s{seed}"] = result
            print(f"已完成 {method} seed={seed}，状态 {result.get('status', 'complete')}。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "route_b_primary_runs.json", summaries)


def train_route_b_exploratory(args: argparse.Namespace) -> None:
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    summaries = {}
    skip_methods = set(getattr(args, "skip_method", []))
    allowed = {"K-B2", "K-B4", "K-B5"}
    if not skip_methods.issubset(allowed):
        raise ValueError(f"不能跳过未知 Route B 方法：{sorted(skip_methods - allowed)}")
    for method in ("K-B2", "K-B4", "K-B5"):
        run_dir = _run_directory(method, INITIAL_SEED)
        if method in skip_methods:
            failure_path = run_dir / "failure.json"
            if not args.resume or not failure_path.is_file():
                raise ValueError(f"仅能依据已有失败记录跳过方法：{method}")
            failure = json.loads(failure_path.read_text(encoding="utf-8"))
            if failure.get("status") != "failed" or failure.get("test_set_used") or failure.get("screen_accessed"):
                raise ValueError(f"跳过记录无效或越过隔离边界：{method}")
            summaries[method] = {**failure, "skipped_from_retry": True}
            print(f"依据失败记录跳过 {method}，继续后续 Route B 方法。", flush=True)
            continue
        result = _run_training_case(
            method_id=method, seed=INITIAL_SEED, updates=10000,
            cache=cache,
            resume=args.resume and run_dir.exists(),
        )
        summaries[method] = result
        print(f"已完成 {method} 探索性运行，状态 {result.get('status', 'complete')}。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "route_b_exploratory_runs.json", summaries)


def train_robustness(args: argparse.Namespace) -> None:
    conditions = tuple(_load_protocol()[0]["route_b"]["robustness_training_conditions"])
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    summaries = {}
    for condition in conditions:
        result = _run_training_case(
            method_id="K-B3", seed=INITIAL_SEED, updates=10000,
            cache=cache,
            resume=args.resume and _run_directory("K-B3", INITIAL_SEED, condition).exists(),
            robustness=condition,
        )
        summaries[condition["name"]] = result
        print(f"已完成 noisy-MSE 鲁棒训练条件 {condition['name']}。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "robustness_training_runs.json", summaries)


def run_theory(args: argparse.Namespace) -> None:
    results = {
        "supervision_monte_carlo": [
            monte_carlo_supervision(
                true_intensity=0.4, prediction=0.5, looks=look,
                noisy_draws=250000, reference_replicates=4, seed=4100 + look,
            )
            for look in (1, 2, 4, 8)
        ],
        "reference_noise_correlation_and_scene_change": [
            simulate_reference_supervision_bias(
                true_intensity=0.4, looks=4, rho=rho, delta=delta,
                samples=250000, seed=5200 + int(rho * 100) * 10 + int(delta * 100),
            )
            for rho in (0.0, 0.1, 0.3, 0.6)
            for delta in (0.0, 0.05, 0.1, 0.2)
        ],
        "local_scene_change": simulate_reference_supervision_bias(
            true_intensity=0.4, looks=4, rho=0.0, delta=0.0,
            samples=250000, seed=6300, local_change_fraction=0.1, local_change_scale=1.2,
        ),
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "historical_screen_accessed": False,
    }
    destination = EXPERIMENT_ROOT / "diagnostics/noisy_target_theory_mc.json"
    _write_json_once(destination, results)
    print(f"已完成独立含噪监督机制 Monte Carlo，结果写入 {destination.relative_to(ROOT)}。", flush=True)


def _source_environment() -> dict[str, Any]:
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "branch": subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip(),
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }


def profile_models(args: argparse.Namespace) -> None:
    records: dict[str, Any] = {"environment": _source_environment(), "models": {}}
    for model_id in ("K-A0", "K-A1", "K-A2", "K-A3-C1", "K-A4", "K-A5"):
        factory = _factory(model_id)
        model = factory().cpu()
        record: dict[str, Any] = {"parameters_total_trainable": list(parameter_counts(model))}
        try:
            record["conv_macs_per_forward"] = estimate_convolution_macs(model)["convolution_macs"]
        except ValueError as error:
            record["conv_macs_per_forward"] = None
            record["conv_macs_not_available_reason"] = str(error)
        del model
        record["inference"] = profile_inference(
            model_factory=factory, input_shape=(1, 1, 64, 64), device="cuda",
            use_amp=True, warmup=10, repeats=40,
        )
        records["models"][model_id] = record
        print(f"已测量 {model_id} 参数量、MACs（适用时）与推理延迟。", flush=True)
    _write_json_once(EXPERIMENT_ROOT / "model_cost_profile.json", records)


def _run_manifest_path(run: str) -> Path:
    path = Path(run)
    if not path.is_absolute():
        path = ROOT / path
    return path / "manifest.json"


def _robustness_name(entry: dict[str, Any]) -> str:
    if entry.get("robustness_name") is not None:
        return str(entry["robustness_name"])
    fingerprint = entry.get("input_fingerprint", {})
    condition = fingerprint.get("robustness_condition", {}) if isinstance(fingerprint, dict) else {}
    return str(condition.get("name", ""))


def _coverage_key(entry: dict[str, Any]) -> tuple[str, int, str]:
    method = entry.get("method_id")
    if method is None:
        method = entry.get("input_fingerprint", {}).get("method_id")
    if not method or "seed" not in entry:
        raise ValueError("freeze entry 缺少 method_id 或 seed")
    return str(method), int(entry["seed"]), _robustness_name(entry)


def _validate_checkpoint_coverage(
    entries: list[dict[str, Any]],
    required_keys: set[tuple[str, int, str]],
) -> None:
    keys = [_coverage_key(entry) for entry in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("checkpoint freeze 含重复方法、seed 或鲁棒条件")
    observed = set(keys)
    missing = sorted(required_keys - observed)
    unexpected = sorted(observed - required_keys)
    if missing or unexpected:
        raise ValueError(f"checkpoint freeze 覆盖不完整：缺少 {missing}；额外 {unexpected}")


def _required_checkpoint_keys(protocol: dict[str, Any], selected_csd: str) -> set[tuple[str, int, str]]:
    candidate_set = set(CSD_METHODS)
    if selected_csd not in candidate_set:
        raise ValueError(f"Selection 选出的 CSD 候选不在冻结协议中：{selected_csd}")
    required: set[tuple[str, int, str]] = set()
    for method in ("K-A0", "K-A1", selected_csd, "K-A4", "K-A5"):
        required.update((method, seed, "") for seed in FORMAL_SEEDS)
    for method in protocol["route_b"]["primary_methods"]:
        required.update((method, seed, "") for seed in FORMAL_SEEDS)
    for method in protocol["route_b"]["exploratory_methods"]:
        failed_run = _run_directory(method, INITIAL_SEED) / "failure.json"
        if failed_run.is_file():
            failure = json.loads(failed_run.read_text(encoding="utf-8"))
            if (
                failure.get("status") != "failed"
                or failure.get("test_set_used")
                or failure.get("screen_accessed")
            ):
                raise ValueError(f"Route B 失败记录无效，不能决定 Screen checkpoint 覆盖：{failed_run}")
            continue
        required.add((method, INITIAL_SEED, ""))
    for condition in protocol["route_b"]["robustness_training_conditions"]:
        required.add(("K-B3", INITIAL_SEED, str(condition["name"])))
    return required


def _variant_id(method_id: str, robustness_name: str) -> str:
    return f"{method_id}@{robustness_name}" if robustness_name else method_id


def _validate_screen_rows(
    rows: list[dict[str, Any]],
    expected_runs: set[tuple[str, int]],
    *,
    expected_groups_per_cohort: int,
    expected_group_metadata: dict[str, dict[int, dict[str, Any]]] | None = None,
) -> None:
    validate_screen_rows(
        rows,
        expected_runs,
        expected_groups_per_cohort=expected_groups_per_cohort,
        expected_group_metadata=expected_group_metadata,
    )


def _paired_metric_delta_matrix(
    rows: list[dict[str, Any]],
    *,
    cohort: str,
    baseline_method: str,
    candidate_method: str,
    metric: str,
    transform: str,
) -> np.ndarray:
    baseline_rows = [row for row in rows if row["cohort"] == cohort and row["method_id"] == baseline_method]
    candidate_rows = [row for row in rows if row["cohort"] == cohort and row["method_id"] == candidate_method]
    def make_map(source: list[dict[str, Any]], label: str) -> dict[tuple[int, int], dict[str, Any]]:
        mapped: dict[tuple[int, int], dict[str, Any]] = {}
        for row in source:
            key = (int(row["seed"]), int(row["group_id"]))
            if key in mapped:
                raise ValueError(f"{label} Screen 配对键重复：{key}")
            mapped[key] = row
        return mapped
    base_map = make_map(baseline_rows, baseline_method)
    candidate_map = make_map(candidate_rows, candidate_method)
    if not base_map or set(base_map) != set(candidate_map):
        raise ValueError(f"{cohort} {baseline_method}/{candidate_method} 配对样本缺失")
    seeds = sorted({seed for seed, _ in base_map})
    groups = sorted({group for _, group in base_map})
    if set(base_map) != {(seed, group) for seed in seeds for group in groups}:
        raise ValueError(f"{cohort} 配对矩阵不是完整 seed×group 网格")
    result = np.full((len(seeds), len(groups)), np.nan, dtype=np.float64)
    for i, seed in enumerate(seeds):
        for j, group in enumerate(groups):
            base_value = base_map[(seed, group)].get(metric, "")
            candidate_value = candidate_map[(seed, group)].get(metric, "")
            try:
                base_number, candidate_number = float(base_value), float(candidate_value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(base_number) or not math.isfinite(candidate_number):
                continue
            if transform == "difference":
                delta = candidate_number - base_number
            elif transform == "absolute_magnitude_difference":
                delta = abs(candidate_number) - abs(base_number)
            elif transform == "relative_change":
                delta = (candidate_number - base_number) / max(abs(base_number), 1e-8)
            elif transform == "relative_reduction":
                delta = (base_number - candidate_number) / max(abs(base_number), 1e-8)
            else:
                raise ValueError(f"未知 guardrail transform：{transform}")
            result[i, j] = delta
    return result


def _run_guardrail_suite(
    rows: list[dict[str, Any]],
    *,
    cohort: str,
    baseline_method: str,
    candidate_method: str,
    policy: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    comparisons = {}
    for item in policy["comparisons"]:
        comparisons[item["name"]] = {
            "differences": _paired_metric_delta_matrix(
                rows,
                cohort=cohort,
                baseline_method=baseline_method,
                candidate_method=candidate_method,
                metric=item["metric"],
                transform=item["transform"],
            ),
            "margin": float(item["margin"]),
            "direction": item["direction"],
        }
    return evaluate_guardrail_suite(
        comparisons,
        n_boot=int(policy["bootstrap_replicates"]),
        seed=seed,
        familywise_alpha=float(policy["familywise_alpha"]),
        minimum_valid_groups=int(policy["minimum_valid_groups"]),
        minimum_valid_fraction=float(policy["minimum_valid_fraction"]),
    )


def freeze_checkpoints(args: argparse.Namespace) -> None:
    if not args.run:
        raise ValueError("freeze 需要至少一个 --run")
    protocol, protocol_sha = _load_protocol()
    selection_path = EXPERIMENT_ROOT / "initial_a_selection_decision.json"
    if not selection_path.is_file():
        raise FileNotFoundError("缺少 Screen 前 Selection 决策")
    selected_csd = json.loads(selection_path.read_text(encoding="utf-8"))["selected_csd_model"]
    entries = []
    for run in args.run:
        manifest_path = _run_manifest_path(run)
        run_dir = manifest_path.parent
        if not manifest_path.is_file() or not (run_dir / "best.pt").is_file():
            raise FileNotFoundError(f"checkpoint 尚未完整：{run_dir}")
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if run_manifest.get("status") != "complete":
            raise ValueError(f"run 未完成，不能冻结：{run_dir}")
        fingerprint = run_manifest.get("input_fingerprint", {})
        if fingerprint.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"run protocol hash 与当前冻结协议不匹配：{run_dir}")
        method_id = str(fingerprint["method_id"])
        robustness_name = _robustness_name(run_manifest)
        entries.append({
            "run_dir": str(run_dir.relative_to(ROOT)),
            "method_id": method_id,
            "variant_id": _variant_id(method_id, robustness_name),
            "robustness_name": robustness_name,
            "seed": int(run_manifest["seed"]),
            "best_checkpoint_sha256": _file_hash(run_dir / "best.pt"),
            "config_sha256": run_manifest["config_sha256"],
            "input_fingerprint_sha256": run_manifest["input_fingerprint_sha256"],
            "run_manifest_sha256": _file_hash(manifest_path),
            "environment_sha256": _file_hash(run_dir / "environment.json"),
            "train_log_sha256": _file_hash(run_dir / "train_log.csv"),
            "selection_log_sha256": _file_hash(run_dir / "selection_log.csv"),
            "training_source_sha256": run_manifest.get("training_source_sha256"),
            "phase_k_source_sha256": dict(fingerprint.get("phase_k_source_sha256", {})),
        })
    _validate_checkpoint_coverage(
        entries,
        _required_checkpoint_keys(protocol, selected_csd),
    )
    freeze = {
        "freeze_id": "phase-k-screen-checkpoints-v2",
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_sha,
        "checkpoints": entries,
        "screen_access_count": 0,
        "screen_access_started": False,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json_once(EXPERIMENT_ROOT / "checkpoint_freeze_v2.json", freeze)
    print("正式模型 checkpoint 已冻结，Screen 尚未读取。", flush=True)


def _load_frozen_runs() -> tuple[dict[str, Any], list[tuple[dict[str, Any], Path]]]:
    path = EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"
    if not path.is_file():
        raise FileNotFoundError("缺少 checkpoint_freeze_v1.json")
    freeze = json.loads(path.read_text(encoding="utf-8"))
    protocol, protocol_sha = _load_protocol()
    if freeze.get("protocol_sha256") != protocol_sha:
        raise ValueError("checkpoint freeze protocol hash 不匹配")
    selected_path = EXPERIMENT_ROOT / "initial_a_selection_decision.json"
    if not selected_path.is_file():
        raise FileNotFoundError("缺少 Screen 前 Selection 决策")
    selected_csd = json.loads(selected_path.read_text(encoding="utf-8"))["selected_csd_model"]
    _validate_checkpoint_coverage(freeze["checkpoints"], _required_checkpoint_keys(protocol, selected_csd))
    loaded: list[tuple[dict[str, Any], Path]] = []
    for entry in freeze["checkpoints"]:
        run_dir = ROOT / entry["run_dir"]
        checkpoint = run_dir / "best.pt"
        if _file_hash(checkpoint) != entry["best_checkpoint_sha256"]:
            raise ValueError(f"冻结后 checkpoint 被修改：{checkpoint}")
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fingerprint = manifest.get("input_fingerprint", {})
        key = _coverage_key(entry)
        if _coverage_key(manifest) != key or fingerprint.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"冻结清单和训练 manifest 身份不匹配：{run_dir}")
        if _file_hash(manifest_path) != entry.get("run_manifest_sha256"):
            raise ValueError(f"冻结后的训练 manifest 已改变：{run_dir}")
        if _file_hash(run_dir / "config.json") != entry.get("config_sha256"):
            raise ValueError(f"冻结后的训练配置已改变：{run_dir}")
        if (
            manifest.get("config_sha256") != entry["config_sha256"]
            or manifest.get("input_fingerprint_sha256") != entry["input_fingerprint_sha256"]
            or manifest.get("training_source_sha256") != entry.get("training_source_sha256")
            or fingerprint.get("phase_k_source_sha256", {}) != entry.get("phase_k_source_sha256", {})
        ):
            raise ValueError(f"冻结后的配置、输入或源码指纹发生变化：{run_dir}")
        for name, expected in (("environment.json", entry.get("environment_sha256")),
                               ("train_log.csv", entry.get("train_log_sha256")),
                               ("selection_log.csv", entry.get("selection_log_sha256"))):
            if not expected or _file_hash(run_dir / name) != expected:
                raise ValueError(f"冻结后的 {name} 已改变：{run_dir}")
        loaded.append((manifest, run_dir))
    return freeze, loaded


def _screen_csv_fieldnames() -> list[str]:
    metadata_fields = [
        "method_id", "base_method_id", "robustness_condition", "seed", "cohort", "group_id", "scene_type",
        "looks", "psf_sigma", "noise_correlation_scale",
    ]
    reference = np.linspace(0.01, 0.99, 128 * 128, dtype=np.float32).reshape(128, 128)
    prediction = reference * np.float32(0.97) + np.float32(0.01)
    metric_fields = list(evaluate_phase_k(prediction, reference))
    schema_model = build_phase_k_model("csd_jdsr", features=4, blocks=1).eval()
    with torch.inference_mode():
        schema_output = schema_model(torch.full((1, 1, 64, 64), 0.5, dtype=torch.float32))
    decomposition_fields = list(evaluate_csd_decomposition(schema_output, reference))
    fields = metadata_fields + metric_fields + decomposition_fields
    if len(fields) != len(set(fields)):
        raise ValueError("Screen CSV schema 包含重复字段")
    return fields


def evaluate_screen(args: argparse.Namespace) -> None:
    freeze, runs = _load_frozen_runs()
    fields = _screen_csv_fieldnames()
    access_started = EXPERIMENT_ROOT / "screen_access_started.json"
    if access_started.exists():
        raise FileExistsError("Screen payload 已进入单次访问流程，拒绝再次打开")
    marker = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "screen_access_count": 1,
        "cohorts": ["screen_a", "screen_b", "screen_c"],
        "frozen_checkpoint_sha256": [item["best_checkpoint_sha256"] for item in freeze["checkpoints"]],
        "evaluator_source_sha256": _source_hashes((
            "run_phase_k.py", "phase_k_data.py", "phase_k_models.py",
            "phase_k_losses.py", "phase_k_training.py", "phase_k_metrics.py",
            "phase_k_statistics.py", "phase_k_screen_capture.py",
            "phase_k_screen_integrity.py", "phase_k_screen_validation.py",
        )),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    _write_json_once(access_started, marker)
    protocol, _ = _load_protocol()
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    cohorts = {}
    cohort_manifests = {}
    for role in ("screen_a", "screen_b", "screen_c"):
        arrays, manifest, manifest_sha = _materialize(role, "clean", cache=cache)
        cohorts[role] = arrays
        manifest_path = MANIFESTS_ROOT / f"{role}_clean_rho0_spatialauto_r1.json"
        cohort_manifests[role] = {
            "manifest": manifest,
            "path": str(manifest_path.relative_to(ROOT)),
            "sha256": manifest_sha,
        }
    csv_path = EXPERIMENT_ROOT / "screen_per_group_metrics.csv"
    if csv_path.exists():
        raise FileExistsError(f"拒绝覆盖 Screen 结果：{csv_path}")
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run_manifest, run_dir in runs:
            base_method_id = str(run_manifest["input_fingerprint"]["method_id"])
            robustness = run_manifest["input_fingerprint"].get("robustness_condition", {})
            robustness_name = str(robustness.get("name", ""))
            method_id = _variant_id(base_method_id, robustness_name)
            model = _factory(base_method_id)().to(args.device).eval()
            load_model_checkpoint(run_dir / "best.pt", model)
            with torch.inference_mode():
                for role, arrays in cohorts.items():
                    inputs = torch.from_numpy(arrays["inputs"])
                    references = arrays["references"][:, 0]
                    rows: list[dict[str, Any]] = []
                    for start in range(0, len(inputs), args.eval_batch_size):
                        batch = inputs[start : start + args.eval_batch_size].to(args.device)
                        output = model(batch)
                        prediction = output.prediction.detach().float().cpu().numpy()[:, 0]
                        for offset, pred in enumerate(prediction):
                            index = start + offset
                            metrics = evaluate_phase_k(pred, references[index])
                            row: dict[str, Any] = {
                                "method_id": method_id,
                                "base_method_id": base_method_id,
                                "robustness_condition": json.dumps(robustness, ensure_ascii=False, sort_keys=True),
                                "seed": run_manifest["seed"],
                                "cohort": role,
                                "group_id": int(arrays["group_ids"][index]),
                                "scene_type": cohort_manifests[role]["manifest"]["scene_types"][index],
                                "looks": int(arrays["looks"][index]),
                                "psf_sigma": float(arrays["psf_sigmas"][index]),
                                "noise_correlation_scale": float(arrays["noise_correlation_scales"][index]),
                                **metrics,
                            }
                            if base_method_id in {"K-A2", "K-A3-C1", "K-A3-C2"}:
                                pred_c = output.coarse[offset : offset + 1].detach()
                                pred_p = output.proportions[offset : offset + 1].detach()
                                csd_metrics = evaluate_csd_decomposition(
                                    type(output)(output.prediction[offset : offset + 1], pred_c, pred_p),
                                    references[index],
                                )
                                row.update(csd_metrics)
                            rows.append(row)
                        writer.writerows(rows)
                        stream.flush()
            del model
            print(f"已完成 {method_id} seed={run_manifest['seed']} 的 A/B/C Screen 推理与逐组指标。", flush=True)
    with csv_path.open(newline="", encoding="utf-8") as stream:
        screen_rows = list(csv.DictReader(stream))
    expected_runs = {
        (_variant_id(str(manifest["input_fingerprint"]["method_id"]), _robustness_name(manifest)), int(manifest["seed"]))
        for manifest, _ in runs
    }
    expected_groups = int(protocol["data"]["roles"]["screen_a"]["count"])
    _validate_screen_rows(
        screen_rows, expected_runs, expected_groups_per_cohort=expected_groups,
        expected_group_metadata=expected_group_metadata(cohort_manifests),
    )
    completion = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "screen_access_count": 1,
        "screen_access_started_sha256": _file_hash(access_started),
        "cohort_manifests": cohort_manifests,
        "result_csv": str(csv_path.relative_to(ROOT)),
        "result_csv_sha256": _file_hash(csv_path),
        "checkpoint_freeze_sha256": _file_hash(EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    _write_json_once(EXPERIMENT_ROOT / "screen_access_completed.json", completion)
    print("一次性 Screen 评价已完成。", flush=True)


def analyze_screen(args: argparse.Namespace) -> None:
    path = EXPERIMENT_ROOT / "screen_per_group_metrics.csv"
    completion_path = EXPERIMENT_ROOT / "screen_access_completed.json"
    started_path = EXPERIMENT_ROOT / "screen_access_started.json"
    freeze_path = EXPERIMENT_ROOT / "checkpoint_freeze_v2.json"
    analysis_path = EXPERIMENT_ROOT / "screen_analysis.json"
    analysis_completion_path = EXPERIMENT_ROOT / "screen_analysis_completed.json"
    if not all(item.is_file() for item in (path, completion_path, started_path, freeze_path)):
        raise FileNotFoundError("缺少完整的一次性 Screen 输入或完成标记")
    if analysis_path.exists() or analysis_completion_path.exists():
        raise FileExistsError("Screen 分析结果或完成标记已存在，拒绝覆盖")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    started = json.loads(started_path.read_text(encoding="utf-8"))
    if completion.get("status") != "complete" or int(completion.get("screen_access_count", 0)) != 1:
        raise ValueError("Screen 完成标记不完整或访问次数不为1")
    if completion.get("test_set_accessed") or completion.get("test_set_used"):
        raise ValueError("Screen 完成标记违反 test 隔离合同")
    if _file_hash(started_path) != completion.get("screen_access_started_sha256"):
        raise ValueError("Screen 开始标记与完成记录哈希不符")
    if _file_hash(freeze_path) != completion.get("checkpoint_freeze_sha256"):
        raise ValueError("Screen 完成记录绑定的 checkpoint freeze 已改变")
    if started.get("test_set_accessed") or started.get("test_set_used") or int(started.get("screen_access_count", 0)) != 1:
        raise ValueError("Screen 开始标记违反一次性/test 隔离合同")
    for name, expected_sha in started.get("evaluator_source_sha256", {}).items():
        if _file_hash(ROOT / "scripts" / name) != expected_sha:
            raise ValueError(f"Screen 评价源码在单次读取后发生变化：{name}")
    verified_csv, capture, verified_inputs = verify_capture_chain(
        ROOT, completion, completion_path=completion_path
    )
    if verified_csv.resolve() != path.resolve() or not capture:
        raise ValueError("Screen 完成标记未绑定预期逐组 CSV 或定性捕获链")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Screen 逐组指标为空")
    _, frozen_runs = _load_frozen_runs()
    expected_runs = {
        (_variant_id(str(manifest["input_fingerprint"]["method_id"]), _robustness_name(manifest)), int(manifest["seed"]))
        for manifest, _ in frozen_runs
    }
    protocol, protocol_sha = _load_protocol()
    frozen_metadata = expected_group_metadata(completion.get("cohort_manifests", {}))
    _validate_screen_rows(
        rows,
        expected_runs,
        expected_groups_per_cohort=int(protocol["data"]["roles"]["screen_a"]["count"]),
        expected_group_metadata=frozen_metadata,
    )
    methods = sorted({row["method_id"] for row in rows})
    cohorts = sorted({row["cohort"] for row in rows})
    summary: dict[str, Any] = {
        "methods": methods, "cohorts": {}, "route_a": None, "route_b": None,
        "provenance": {
            "screen_access_started_sha256": _file_hash(started_path),
            "screen_access_completed_sha256": _file_hash(completion_path),
            "screen_csv_sha256": _file_hash(path),
            "checkpoint_freeze_sha256": _file_hash(freeze_path),
            "protocol_sha256": protocol_sha,
            "verified_capture_chain_sha256": verified_inputs,
        },
    }
    for cohort in cohorts:
        cohort_rows = [row for row in rows if row["cohort"] == cohort]
        summary["cohorts"][cohort] = {}
        for method in methods:
            subset = [row for row in cohort_rows if row["method_id"] == method]
            summary["cohorts"][cohort][method] = {
                "run_count": len({row["seed"] for row in subset}),
                "group_count": len({row["group_id"] for row in subset}),
                "mean_psnr_db": float(np.mean([float(row["psnr_db"]) for row in subset])),
                "mean_ssim": float(np.mean([float(row["ssim"]) for row in subset])),
                "mean_edge_amplitude_mae": float(np.mean([float(row["edge_amplitude_mae"]) for row in subset if row["edge_amplitude_mae"] not in {"", "None"}])),
                "by_scene_type": {
                    scene: float(np.mean([float(row["psnr_db"]) for row in subset if row["scene_type"] == scene]))
                    for scene in sorted({row["scene_type"] for row in subset})
                },
            }
    if {"K-A1", "K-A0"}.issubset(methods):
        selected_csd = json.loads((EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8"))["selected_csd_model"]
        paired_psnr: dict[str, np.ndarray] = {}
        paired_edge: dict[str, np.ndarray] = {}
        for role in ("screen_a", "screen_b"):
            paired_psnr[role] = _paired_metric_delta_matrix(
                rows, cohort=role, baseline_method="K-A1", candidate_method=selected_csd,
                metric="psnr_db", transform="difference",
            )
            edge_reduction = _paired_metric_delta_matrix(
                rows, cohort=role, baseline_method="K-A1", candidate_method=selected_csd,
                metric="edge_amplitude_mae", transform="relative_reduction",
            )
            paired_edge[role] = edge_reduction
        policy = protocol["statistics"]["route_a_guardrails"]
        guardrails = {
            role: _run_guardrail_suite(
                rows, cohort=role, baseline_method="K-A1", candidate_method=selected_csd,
                policy=policy, seed=2026121999 + offset * 100,
            )
            for offset, role in enumerate(("screen_a", "screen_b"))
        }
        screen_c_delta = summary["cohorts"]["screen_c"][selected_csd]["mean_psnr_db"] - summary["cohorts"]["screen_c"]["K-A1"]["mean_psnr_db"]
        route_a_primary = route_a_primary_tests(
            psnr_differences=paired_psnr, edge_error_reductions=paired_edge,
            n_boot=10000, seed=2026121999,
        )
        guardrails_pass = all(item["passes_all"] for item in guardrails.values())
        screen_c_pass = screen_c_delta >= float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"])
        summary["route_a"] = {
            "selected_csd_model": selected_csd,
            "primary_tests": route_a_primary,
            "guardrails_screen_a_b": guardrails,
            "guardrails_pass_screen_a_b": guardrails_pass,
            "screen_b_mean_psnr_delta_db": summary["cohorts"]["screen_b"][selected_csd]["mean_psnr_db"] - summary["cohorts"]["screen_b"]["K-A1"]["mean_psnr_db"],
            "screen_c_mean_psnr_delta_db": screen_c_delta,
            "screen_c_minimum_point_delta_db": float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"]),
            "screen_c_stress_guardrail_passes": bool(screen_c_pass),
            "overall_route_a_gate_passes": bool(route_a_primary["primary_improvement_gate_passes"] and guardrails_pass and screen_c_pass),
        }
    if {"K-B1", "K-B3"}.issubset(methods):
        comparisons = {}
        for cohort in ("screen_a", "screen_b", "screen_c"):
            differences = _paired_metric_delta_matrix(
                rows, cohort=cohort, baseline_method="K-B1", candidate_method="K-B3",
                metric="psnr_db", transform="difference",
            )
            margin_db = float(protocol["route_b"]["noninferiority"]["margin_db"])
            comparisons[cohort] = route_b_noninferiority(
                differences, margin_db=margin_db, n_boot=10000, seed=2026122999,
            )
        route_b_policy = protocol["statistics"]["route_b_guardrails"]
        guardrails = {
            role: _run_guardrail_suite(
                rows, cohort=role, baseline_method="K-B1", candidate_method="K-B3",
                policy=route_b_policy, seed=2026122199 + offset * 100,
            )
            for offset, role in enumerate(("screen_a", "screen_b"))
        }
        screen_c_delta = summary["cohorts"]["screen_c"]["K-B3"]["mean_psnr_db"] - summary["cohorts"]["screen_c"]["K-B1"]["mean_psnr_db"]
        screen_c_floor = float(protocol["statistics"]["screen_c_catastrophic_point_delta_floor_db"])
        summary["route_b"] = {
            "primary_comparison": "K-B3 noisy-MSE vs K-B1 clean-MSE",
            "per_cohort_noninferiority": comparisons,
            "guardrails_screen_a_b": guardrails,
            "screen_c_mean_psnr_delta_db": screen_c_delta,
            "screen_c_minimum_point_delta_db": screen_c_floor,
            "screen_c_stress_guardrail_passes": bool(screen_c_delta >= screen_c_floor),
            "passes_screen_a_and_b": (
                comparisons["screen_a"]["passes_noninferiority"]
                and comparisons["screen_b"]["passes_noninferiority"]
                and all(item["passes_all"] for item in guardrails.values())
            ),
            "overall_route_b_gate_passes": (
                comparisons["screen_a"]["passes_noninferiority"]
                and comparisons["screen_b"]["passes_noninferiority"]
                and all(item["passes_all"] for item in guardrails.values())
                and screen_c_delta >= screen_c_floor
            ),
        }
    analysis_payload = json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    analysis_temporary = analysis_path.with_suffix(".json.part")
    analysis_temporary.write_text(analysis_payload, encoding="utf-8")
    os.replace(analysis_temporary, analysis_path)
    analysis_completion = {
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "screen_access_count": 1,
        "screen_access_started_sha256": _file_hash(started_path),
        "screen_access_completed_sha256": _file_hash(completion_path),
        "screen_csv_sha256": _file_hash(path),
        "capture_manifest_sha256": completion["qualitative_capture_manifest_sha256"],
        "checkpoint_freeze_sha256": _file_hash(freeze_path),
        "analysis_sha256": _file_hash(analysis_path),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json_once(analysis_completion_path, analysis_completion)
    print("已完成 Screen 分层汇总、预登记配对 gate 统计和分析完成标记。", flush=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行冻结协议中的 Phase K 合成研究")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("theory", help="运行 noisy-target Monte Carlo 与相关/变化偏差分析")
    for name, help_text in (
        ("train-initial-a", "训练 A0–A5 单 seed 初筛"),
        ("decide-csd", "只用 Selection 决定 CSD 候选与延长规则"),
        ("extend-initial-a", "按 Selection 规则成对延长所有初筛方法"),
        ("train-formal-a", "训练/恢复 A0/A1、选中 CSD、SwinIR 和级联的三 seed 正式矩阵"),
        ("train-route-b-primary", "训练 clean-MSE 与 noisy-MSE 三 seed 主比较"),
        ("train-route-b-exploratory", "运行 noisy-L1、Gamma NLL、四参考平均单 seed"),
        ("train-robustness", "运行相关噪声、局部变化、错位的 noisy-MSE 子集"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--resume", action="store_true")
        if name == "train-route-b-exploratory":
            command.add_argument(
                "--skip-method", action="append", default=[], choices=("K-B2", "K-B4", "K-B5"),
                help="仅依据该方法已有 failure.json 记录跳过，继续队列后续方法",
            )
    profile = sub.add_parser("profile-models", help="核对参数量、MACs、推理成本及额外模型吞吐")
    freeze = sub.add_parser("freeze", help="冻结待 Screen 的正式 checkpoint")
    freeze.add_argument("--run", action="append", required=True, help="相对仓库根的 run 目录")
    evaluate = sub.add_parser("evaluate-screen", help="一次性读取 Screen-A/B/C 并生成逐组结果")
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--eval-batch-size", type=int, default=16)
    sub.add_parser("analyze-screen", help="按冻结 gate 分层分析 Screen 结果")
    return parser


def _dispatch(args: argparse.Namespace) -> None:
    if args.command == "theory":
        run_theory(args)
    elif args.command == "train-initial-a":
        train_initial_a(args)
    elif args.command == "decide-csd":
        decide_csd(args)
    elif args.command == "extend-initial-a":
        extend_initial_a(args)
    elif args.command == "train-formal-a":
        train_formal_a(args)
    elif args.command == "train-route-b-primary":
        train_route_b_primary(args)
    elif args.command == "train-route-b-exploratory":
        train_route_b_exploratory(args)
    elif args.command == "train-robustness":
        train_robustness(args)
    elif args.command == "profile-models":
        profile_models(args)
    elif args.command == "freeze":
        freeze_checkpoints(args)
    elif args.command == "evaluate-screen":
        evaluate_screen(args)
    elif args.command == "analyze-screen":
        analyze_screen(args)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFESTS_ROOT.mkdir(parents=True, exist_ok=True)
    if args.command.startswith("train-"):
        with _single_training_writer_lock():
            _dispatch(args)
    else:
        _dispatch(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
