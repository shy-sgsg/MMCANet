"""运行 Phase H 同生成器全新三种子复核；一次性 evaluation 仅在 checkpoint 冻结后开启。"""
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
import scipy
import torch

from experiments.phase_g_sar_jdsr_20261201 import runner as phase_g_runner
from experiments.phase_g_sar_jdsr_20261201.task_a_metrics import evaluate_prediction, reference_masks
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    build_edsr,
    build_m2_single_path,
    build_m3_multiscale,
    parameter_counts,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_data import (
    GENERATOR_VERSION,
    PHASE_H_GROUP_RANGES,
    make_phase_h_sample,
    phase_h_source_hashes,
    write_phase_h_manifest,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate
from experiments.phase_h_sar_jdsr_20261202.phase_h_metrics import (
    METRIC_CONTRACT_VERSION,
    bright_point_metrics,
    generator_point_diagnostics,
    high_intensity_pixel_roi,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol
from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import (
    freeze_checkpoints,
    open_evaluation_once,
    sha256_file,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_statistics import summarize_h1


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = REPO_ROOT / "protocols/mmcanet_phase_h/phase_h_fresh_seed_replication_v2_cuda.json"
DEFAULT_METRIC_CONTRACT = REPO_ROOT / "protocols/mmcanet_phase_h/phase_h_metric_contract_v1.json"
DEFAULT_OUTPUT = PACKAGE_DIR / "evidence/h1_fresh_seed_replication_20261202_cuda_v1"
H1_PROTOCOL_ID = "phase_h_task_a_fresh_seed_replication_v2_cuda"
METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale")
METHOD_PARAMETERS = {
    "EDSR_joint": 30465,
    "M2_single_path": 83785,
    "M3_multiscale": 83761,
}
MODEL_BUILDERS = {
    "EDSR_joint": lambda: build_edsr(scale=2, num_feat=16, num_blocks=4),
    "M2_single_path": lambda: build_m2_single_path(num_feat=24, num_blocks=8),
    "M3_multiscale": lambda: build_m3_multiscale(num_feat=24, num_blocks=7),
}
CODE_PATHS = (
    "experiments/phase_g_sar_jdsr_20261201/runner.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_data.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_metrics.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_models.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py",
    "experiments/phase_g_sar_jdsr_20261201/statistics.py",
    "BasicSR/basicsr/archs/edsr_arch.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_data.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_metrics.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_statistics.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_governance.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_replication.py",
    "experiments/phase_h_sar_jdsr_20261202/run_h1_replication.py",
)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_text_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def _write_csv_new(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝创建无数据 CSV：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _git_value(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _source_fingerprints() -> dict[str, str]:
    fingerprints = {relative: sha256_file(REPO_ROOT / relative) for relative in CODE_PATHS}
    fingerprints.update(phase_h_source_hashes())
    return fingerprints


def _validate_protocol(protocol: Mapping[str, Any], contract_bytes: bytes) -> None:
    if protocol.get("protocol_id") != H1_PROTOCOL_ID:
        raise ValueError("不是预登记的 Phase H H1 协议")
    if protocol.get("generator", {}).get("version") != GENERATOR_VERSION:
        raise ValueError("Phase H generator 版本与协议不一致")
    expected_contract = hashlib.sha256(contract_bytes).hexdigest()
    if protocol.get("metric_contract", {}).get("sha256") != expected_contract:
        raise ValueError("H1 协议与冻结 metric contract 的 SHA-256 不匹配")
    if protocol.get("metric_contract", {}).get("sha256") != "a4392679c531fb937d9c2b2ae6306a6a20c5014f19f45d3006a466f33536c14c":
        raise ValueError("H1 metric contract SHA 与实现冻结值不一致")
    expected_ranges = {
        "train": [200000, 200512],
        "selection": [200512, 200576],
        "diagnostic": [200576, 200640],
        "evaluation": [200640, 200768],
    }
    groups = protocol.get("groups", {})
    for role, expected_range in expected_ranges.items():
        group_spec = groups.get(role, {})
        if group_spec.get("group_ids_half_open") != expected_range:
            raise ValueError(f"H1 {role} 组 ID 与预登记值不一致")
        if group_spec.get("count") != expected_range[1] - expected_range[0]:
            raise ValueError(f"H1 {role} 组数与预登记值不一致")
    seeds = protocol.get("training", {}).get("seeds")
    if seeds != [20261211, 20261212, 20261213]:
        raise ValueError("H1 必须使用预登记的三个全新训练 seed")
    if set(seeds) & {20261201, 20261202, 20261203}:
        raise ValueError("H1 禁止复用 Phase G 历史训练 seed")
    if set(protocol.get("training", {}).get("methods", {})) != set(METHODS):
        raise ValueError("H1 方法矩阵必须完整且与预登记结构一致")
    if protocol.get("gate", {}).get("M3_minus_EDSR_psnr_db") != {"mean_min": 0.05, "ci95_lower_gt": 0.0}:
        raise ValueError("H1 主要 PSNR gate 与冻结门槛不一致")
    resources = protocol.get("resources", {})
    if resources.get("wall_clock_cap_seconds") != 28800 or resources.get("device") != "cuda:0":
        raise ValueError("H1 GPU 墙钟上限必须为 28,800 秒且固定 cuda:0")
    if not resources.get("cuda_required") or not torch.cuda.is_available():
        raise RuntimeError("预登记 GPU 协议要求 CUDA；请在 GPU 可见的提权环境运行")


def _environment() -> dict[str, Any]:
    try:
        cpu_model = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            if line.lower().startswith("model name")
        )
    except (OSError, StopIteration):
        cpu_model = platform.processor() or "unknown"
    cuda_devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            cuda_devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "total_memory_bytes": int(properties.total_memory),
                    "compute_capability": [int(properties.major), int(properties.minor)],
                }
            )
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "cuda_devices": cuda_devices,
        "torch_threads": int(torch.get_num_threads()),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def _rng_fingerprint(seed: int) -> dict[str, Any]:
    phase_g_runner.seed_everything(seed)
    python_state = repr(random.getstate()).encode("utf-8")
    numpy_state = repr(np.random.get_state()).encode("utf-8")
    torch_state = torch.get_rng_state().cpu().numpy().tobytes()
    batch_generator = torch.Generator(device="cpu").manual_seed(seed)
    return {
        "seed": seed,
        "python_state_sha256": hashlib.sha256(python_state).hexdigest(),
        "numpy_state_sha256": hashlib.sha256(numpy_state).hexdigest(),
        "torch_cpu_state_sha256": hashlib.sha256(torch_state).hexdigest(),
        "batch_generator_state_sha256": hashlib.sha256(batch_generator.get_state().numpy().tobytes()).hexdigest(),
        "resume_rng_state_embedded_in_training_checkpoints": True,
    }


def _materialize(group_ids: Sequence[int], looks: int) -> dict[str, Any]:
    samples = [make_phase_h_sample(int(group_id), looks=looks) for group_id in group_ids]
    if len({sample["role"] for sample in samples}) != 1:
        raise ValueError("张量批次包含多个 H1 role")
    return {
        "group_ids": tuple(int(sample["group_id"]) for sample in samples),
        "scene_types": tuple(sample["scene_type"] for sample in samples),
        "samples": samples,
        "x": torch.from_numpy(np.stack([sample["reference"] for sample in samples])[:, None]),
        "y": torch.from_numpy(np.stack([sample["observation"] for sample in samples])[:, None]),
    }


def _write_role_manifests(
    output_dir: Path,
    role: str,
    group_ids: Sequence[int],
    looks: Sequence[int],
    *,
    samples: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    manifest_root = output_dir / "manifests"
    input_path = manifest_root / f"{role}_input_manifest.csv"
    mask_path = manifest_root / f"{role}_mask_manifest.csv"
    return write_phase_h_manifest(
        input_path,
        list(group_ids),
        list(looks),
        role=role,
        mask_manifest_path=mask_path,
        samples=samples,
    )


def _metric_row(
    *,
    prediction: np.ndarray,
    sample: Mapping[str, Any],
    method: str,
    seed: int,
    looks: int,
) -> dict[str, Any]:
    reference = np.asarray(sample["reference"], dtype=np.float32)
    shared_masks = reference_masks(reference)
    high_roi = high_intensity_pixel_roi(reference)
    if not np.array_equal(shared_masks["bright_point"], high_roi):
        raise ValueError("新高强度像素 ROI 与历史 reference top 1% 语义不一致")
    base = evaluate_prediction(prediction, reference, masks=shared_masks)
    bright = bright_point_metrics(prediction, reference, high_roi)
    points = generator_point_diagnostics(prediction, reference, list(sample["point_parameters"]))
    return {
        "method": method,
        "seed": int(seed),
        "group_id": int(sample["group_id"]),
        "scene_type": str(sample["scene_type"]),
        "looks": int(looks),
        "generator_version": str(sample["generator_version"]),
        "reference_min": float(reference.min()),
        "reference_max": float(reference.max()),
        "prediction_min": float(np.min(prediction)),
        "prediction_max": float(np.max(prediction)),
        "high_intensity_roi_pixels": int(high_roi.sum()),
        **base,
        **bright,
        **points,
    }


def _evaluate_model_set(
    data: Mapping[str, Any],
    *,
    looks: int,
    methods: Sequence[str],
    seeds: Sequence[int],
    frozen_rows: Mapping[tuple[str, int], Mapping[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_seed in seeds:
        for method in methods:
            frozen = frozen_rows[(method, int(model_seed))]
            checkpoint_path = Path(frozen["path"])
            if sha256_file(checkpoint_path) != frozen["sha256"]:
                raise ValueError(f"evaluation 前冻结权重 hash 发生变化：{checkpoint_path.name}")
            model = MODEL_BUILDERS[method]().to(device)
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state"], strict=True)
            model.eval()
            predictions = phase_g_runner.predict_tensor(model, data["y"], batch_size=16)
            if predictions.shape != (len(data["samples"]), 64, 64):
                raise ValueError("H1 prediction 尺寸违反固定 64×64 输出契约")
            for index, sample in enumerate(data["samples"]):
                rows.append(
                    _metric_row(
                        prediction=predictions[index],
                        sample=sample,
                        method=method,
                        seed=int(model_seed),
                        looks=looks,
                    )
                )
            del model, predictions, checkpoint
    return rows


def _pressure_decision(metrics: Mapping[str, Mapping[str, float]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    guardrails = protocol["gate"]["guardrails"]
    checks: dict[str, Any] = {}
    for name, rule in guardrails.items():
        record = metrics.get(name)
        if record is None or rule["endpoint"] not in record:
            return {
                "status": "NOT_ADJUDICATED",
                "robustness_claim_eligible": False,
                "reasons": [f"L=1 缺少独立 guardrail 指标：{name}"],
                "checks": checks,
            }
        observed = float(record[rule["endpoint"]])
        passed = observed >= rule["min"] if "min" in rule else observed <= rule["max"]
        checks[name] = {"observed": observed, **rule, "passed": passed}
    failures = [name for name, check in checks.items() if not check["passed"]]
    return {
        "status": "FAIL" if failures else "PASS",
        "robustness_claim_eligible": not failures,
        "reasons": [] if not failures else [f"L=1 压力护栏失败：{', '.join(failures)}"],
        "checks": checks,
        "ranking_claim": "L=1 是独立压力条件；其失败不能由 L=4 结果抵消。",
    }


def _code_status() -> dict[str, Any]:
    return {
        "commit": _git_value("rev-parse", "HEAD"),
        "branch": _git_value("branch", "--show-current"),
        "dirty": bool(_git_value("status", "--short", "--untracked-files=all")),
        "status_short": _git_value("status", "--short", "--untracked-files=all"),
    }


def run(
    output: str | Path = DEFAULT_OUTPUT,
    *,
    protocol_path: str | Path = DEFAULT_PROTOCOL,
    metric_contract_path: str | Path = DEFAULT_METRIC_CONTRACT,
) -> Path:
    protocol_file = Path(protocol_path).resolve()
    contract_file = Path(metric_contract_path).resolve()
    protocol_bytes = protocol_file.read_bytes()
    contract_bytes = contract_file.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_digest = verify_frozen_protocol(protocol.get("protocol_id", ""), protocol_bytes)
    contract = json.loads(contract_bytes)
    _validate_protocol(protocol, contract_bytes)
    if contract.get("contract_version") != METRIC_CONTRACT_VERSION:
        raise ValueError("H1 metric contract version 与实现不一致")
    source_hashes = _source_fingerprints()
    code_state = _code_status()

    output_dir = Path(output).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    started_wall = time.time()
    started_perf = time.perf_counter()
    torch.set_num_threads(int(protocol["resources"]["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(protocol["resources"]["device"])
    torch.cuda.set_device(device)
    _write_text_new(
        output_dir / "command.txt",
        f"{sys.executable} -m experiments.phase_h_sar_jdsr_20261202.run_h1_replication "
        f"--protocol {protocol_file} --metric-contract {contract_file} --output {output_dir}\n",
    )
    _write_text_new(output_dir / "protocol.json", protocol_bytes.decode("utf-8"))
    _write_text_new(output_dir / "metric_contract.json", contract_bytes.decode("utf-8"))
    _write_json_new(output_dir / "git_state.json", code_state)
    _write_json_new(output_dir / "environment.json", _environment())
    _write_json_new(
        output_dir / "source_hashes.json",
        {
            "code_source_sha256": source_hashes,
            "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
            "protocol_sha256": protocol_digest,
        },
    )
    _write_json_new(
        output_dir / "pre_evaluation_gate_freeze.json",
        {
            "protocol_sha256": protocol_digest,
            "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
            "gate": protocol["gate"],
            "group_manifest": protocol["groups"],
            "new_h1_evaluation_groups_generated": False,
            "historical_test_or_confirmation_payload_accessed": False,
            "freeze_record_created_unix_seconds": started_wall,
        },
    )

    train_spec = protocol["groups"]["train"]
    selection_spec = protocol["groups"]["selection"]
    diagnostic_spec = protocol["groups"]["diagnostic"]
    train_ids = list(range(*train_spec["group_ids_half_open"]))
    selection_ids = list(range(*selection_spec["group_ids_half_open"]))
    diagnostic_ids = list(range(*diagnostic_spec["group_ids_half_open"]))
    train_manifest = _write_role_manifests(output_dir, "train", train_ids, train_spec["looks"])
    selection_manifest = _write_role_manifests(output_dir, "selection", selection_ids, selection_spec["looks"])
    diagnostic_manifest = _write_role_manifests(output_dir, "diagnostic", diagnostic_ids, diagnostic_spec["looks"])
    input_manifests = {"train": train_manifest, "selection": selection_manifest, "diagnostic": diagnostic_manifest}
    _write_json_new(output_dir / "non_evaluation_manifest_summary.json", input_manifests)
    _write_json_new(
        output_dir / "group_manifest.json",
        {
            "protocol_id": protocol["protocol_id"],
            "train_group_ids": train_ids,
            "selection_group_ids": selection_ids,
            "diagnostic_group_ids": diagnostic_ids,
            "evaluation_group_ids": list(range(*protocol["groups"]["evaluation"]["group_ids_half_open"])),
            "roles_disjoint": True,
            "all_methods_and_seeds_share_training_selection_and_evaluation_inputs": True,
            "diagnostic_use": "sanity checks only; no model/checkpoint/threshold selection",
            "new_non_evaluation_group_access": {"train": len(train_ids), "selection": len(selection_ids), "diagnostic": len(diagnostic_ids)},
            "new_evaluation_group_generation_and_access_count_before_checkpoint_freeze": 0,
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_screen_payload_accessed": False,
        },
    )

    train_data = _materialize(train_ids, looks=4)
    selection_data = _materialize(selection_ids, looks=4)
    diagnostic_data = _materialize(diagnostic_ids, looks=4)
    seeds = [int(value) for value in protocol["training"]["seeds"]]
    stage_records: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    model_cache: dict[tuple[str, int], torch.nn.Module] = {}
    checkpoint_records: list[dict[str, Any]] = []
    rng_rows: list[dict[str, Any]] = []
    training = protocol["training"]
    for model_seed in seeds:
        for method in METHODS:
            rng_record = _rng_fingerprint(model_seed)
            rng_rows.append({"method": method, **rng_record})
            phase_g_runner.seed_everything(model_seed)
            model = MODEL_BUILDERS[method]().to(device)
            parameter_count, trainable_count = parameter_counts(model)
            if parameter_count != METHOD_PARAMETERS[method] or trainable_count != parameter_count:
                raise ValueError(
                    f"{method} 参数量与协议预登记不符：实际 {parameter_count}，预期 {METHOD_PARAMETERS[method]}"
                )
            stage_config = {
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": protocol_digest,
                "method": method,
                "seed": model_seed,
                "architecture": protocol["training"]["methods"][method],
                "updates": int(training["updates_per_method_seed"]),
                "batch_size": int(training["batch_size"]),
                "learning_rate": float(training["learning_rate"]),
                "optimizer": training["optimizer"],
                "loss": training["loss"],
                "selection_every_updates": int(training["selection_every_updates"]),
                "training_looks": 4,
                "device": str(device),
                "train_input_manifest_sha256": train_manifest["sha256"],
                "selection_input_manifest_sha256": selection_manifest["sha256"],
                "code_source_sha256": source_hashes,
                "rng_fingerprint": rng_record,
            }
            stage_config["config_sha256"] = hashlib.sha256(_json_bytes(stage_config)).hexdigest()
            stage_name = f"{method}_seed{model_seed}"
            _write_json_new(output_dir / "configs" / f"{stage_name}.json", stage_config)
            checkpoint_dir = output_dir / "checkpoints" / stage_name
            checkpoint_dir.mkdir(parents=True, exist_ok=False)
            fit_config = {
                "updates": stage_config["updates"],
                "batch_size": stage_config["batch_size"],
                "learning_rate": stage_config["learning_rate"],
                "eval_every": stage_config["selection_every_updates"],
                "seed": model_seed,
                "config_hash": stage_config["config_sha256"],
            }
            print(f"开始训练 {method}，seed={model_seed}，设备={device}，updates={fit_config['updates']}。", flush=True)
            result = phase_g_runner.fit_supervised(
                model,
                train_data["y"],
                train_data["x"],
                selection_inputs=selection_data["y"],
                selection_targets=selection_data["x"],
                config=fit_config,
                checkpoint_dir=checkpoint_dir,
                run_key=stage_name,
            )
            selected_path = checkpoint_dir / "selected_best.pt"
            phase_g_runner.save_checkpoint_new(
                selected_path,
                {
                    "schema_version": 1,
                    "method": method,
                    "seed": model_seed,
                    "config_sha256": stage_config["config_sha256"],
                    "protocol_sha256": protocol_digest,
                    "selected_update": int(result["best_step"]),
                    "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
                    "model_state": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
                },
            )
            selected_sha = sha256_file(selected_path)
            latest_checkpoint = Path(result["latest_checkpoint"]).resolve()
            stage_record = {
                "method": method,
                "seed": model_seed,
                "updates": int(result["updates"]),
                "best_step": int(result["best_step"]),
                "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
                "mean_training_l1": float(result["mean_training_l1"]),
                "elapsed_seconds": float(result["elapsed_seconds"]),
                "updates_per_second": float(result["updates_per_second"]),
                "parameters": parameter_count,
                "trainable_parameters": trainable_count,
                "config_sha256": stage_config["config_sha256"],
                "selected_checkpoint_path": str(selected_path.relative_to(output_dir)),
                "selected_checkpoint_sha256": selected_sha,
                "latest_training_checkpoint_path": str(latest_checkpoint.relative_to(output_dir)),
                "latest_training_checkpoint_sha256": sha256_file(latest_checkpoint),
            }
            stage_records.append(stage_record)
            print(
                f"完成训练 {method}，seed={model_seed}，best_step={result['best_step']}，"
                f"elapsed={result['elapsed_seconds']:.1f}s。",
                flush=True,
            )
            checkpoint_records.append(
                {
                    "method": method,
                    "seed": model_seed,
                    "path": str(selected_path),
                    "sha256": selected_sha,
                    "selected_update": int(result["best_step"]),
                    "parameters": parameter_count,
                    "config_sha256": stage_config["config_sha256"],
                }
            )
            training_rows.extend(
                {"method": method, "seed": model_seed, **row} for row in result["training_log"]
            )
            selection_rows.extend(
                {"method": method, "seed": model_seed, **row} for row in result["selection_log"]
            )
            _write_csv_new(
                output_dir / "training_logs" / f"{stage_name}_train_log.csv",
                [{"step": row["step"], "training_l1": row["training_l1"]} for row in result["training_log"]],
            )
            _write_csv_new(
                output_dir / "training_logs" / f"{stage_name}_selection_metrics.csv",
                result["selection_log"],
            )
            model_cache[(method, model_seed)] = model.eval()
            del result

    _write_csv_new(output_dir / "training_stage_summary.csv", stage_records)
    _write_csv_new(output_dir / "selection_metrics.csv", selection_rows)
    _write_json_new(output_dir / "rng_manifest.json", {"stages": rng_rows, "training_rng_state_embedded_in_checkpoints": True})
    frozen = freeze_checkpoints(
        output_dir,
        checkpoint_records,
        {
            "protocol_id": protocol["protocol_id"],
            "training": {"seeds": seeds},
            "methods": {method: {} for method in METHODS},
        },
        protocol_sha256=protocol_digest,
    )
    _write_csv_new(output_dir / "training_log.csv", training_rows)

    frozen_by_key = {
        (row["method"], int(row["seed"])): {
            **row,
            "path": output_dir / row["path"],
        }
        for row in frozen["checkpoints"]
    }
    diagnostic_rows = _evaluate_model_set(
        diagnostic_data,
        looks=4,
        methods=METHODS,
        seeds=seeds,
        frozen_rows=frozen_by_key,
        device=device,
    )
    _write_csv_new(output_dir / "diagnostic_per_group_metrics.csv", diagnostic_rows)
    _write_json_new(
        output_dir / "diagnostic_summary.json",
        {
            "groups": len(diagnostic_ids),
            "methods": list(METHODS),
            "seeds": seeds,
            "looks": 4,
            "purpose": protocol["groups"]["diagnostic"]["use"],
            "used_for_model_selection": False,
            "test_set_accessed": False,
            "historical_confirmation_payload_accessed": False,
        },
    )
    del model_cache, train_data, selection_data, diagnostic_data

    evaluation_lock = open_evaluation_once(output_dir, protocol_file)
    evaluation_spec = protocol["groups"]["evaluation"]
    evaluation_ids = list(range(*evaluation_spec["group_ids_half_open"]))
    evaluation_data_by_looks = {
        int(looks): _materialize(evaluation_ids, int(looks))
        for looks in evaluation_spec["looks"]
    }
    evaluation_samples = {
        (int(sample["group_id"]), int(looks)): sample
        for looks, data in evaluation_data_by_looks.items()
        for sample in data["samples"]
    }
    evaluation_manifest = _write_role_manifests(
        output_dir,
        "evaluation",
        evaluation_ids,
        evaluation_spec["looks"],
        samples=evaluation_samples,
    )
    evaluation_rows: list[dict[str, Any]] = []
    for looks in evaluation_spec["looks"]:
        evaluation_rows.extend(
            _evaluate_model_set(
                evaluation_data_by_looks[int(looks)],
                looks=int(looks),
                methods=METHODS,
                seeds=seeds,
                frozen_rows=frozen_by_key,
                device=device,
            )
        )
    _write_csv_new(output_dir / "evaluation_per_group_metrics.csv", evaluation_rows)
    scene_by_group = {
        int(sample["group_id"]): str(sample["scene_type"])
        for sample in evaluation_data_by_looks[4]["samples"]
    }
    stats = summarize_h1(
        evaluation_rows,
        seeds=seeds,
        group_ids=evaluation_ids,
        looks_levels=[int(value) for value in evaluation_spec["looks"]],
        scene_by_group=scene_by_group,
        bootstrap_seed=int(protocol["statistics"]["seed"]),
        bootstrap_resamples=int(protocol["statistics"]["resamples"]),
    )
    _write_csv_new(output_dir / "seed_level_summary.csv", stats["seed_level_summary"])
    _write_csv_new(output_dir / "pairwise_summary.csv", stats["pairwise_summary"])
    _write_csv_new(output_dir / "scene_category_summary.csv", stats["scene_category_summary"])
    _write_csv_new(output_dir / "leave_one_seed_out.csv", stats["leave_one_seed_out"])
    _write_json_new(output_dir / "statistical_summary.json", {
        "gate_metrics": stats["gate_metrics"],
        "pressure_guardrail_metrics": stats["pressure_guardrail_metrics"],
        "first_seed_absolute_values": stats["first_seed_absolute_values"],
    })

    analysis_protocol = {
        **protocol,
        "protocol_sha256": protocol_digest,
        "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "evaluation_group_ids": evaluation_ids,
    }
    elapsed = time.perf_counter() - started_perf
    cap = int(protocol["resources"]["wall_clock_cap_seconds"])
    resource_blocked_reason = (
        f"H1 GPU 墙钟耗时 {elapsed:.1f}s 超过预登记上限 {cap}s；统计 gate 未被放宽。"
        if elapsed > cap
        else None
    )
    input_hash = evaluation_manifest["sha256"]
    gate_evidence = {
        "protocol_sha256": protocol_digest,
        "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "evaluation_group_ids": evaluation_ids,
        "input_manifest_sha256": input_hash,
        "metrics_input_manifest_sha256": input_hash,
        "decision_input_manifest_sha256": input_hash,
        "all_checkpoints_frozen": frozen["all_checkpoints_frozen"],
        "evaluation_open_count": evaluation_lock["open_count"],
        "metrics": stats["gate_metrics"],
        "historical_phase_g_replication_decision": {"replication_pass": True},
    }
    if resource_blocked_reason:
        gate_evidence["resource_blocked_reason"] = resource_blocked_reason
    gate_decision = adjudicate_gate(gate_evidence, analysis_protocol)
    pressure_decision = _pressure_decision(stats["pressure_guardrail_metrics"], protocol)
    _write_json_new(
        output_dir / "h1_machine_decision.json",
        {
            "schema_version": 1,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_digest,
            "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
            "l4_primary_gate": gate_decision,
            "l1_pressure_guardrails": pressure_decision,
            "L1_is_not_averaged_against_L4": True,
            "historical_phase_g_replication_pass_used_for_promotion": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_screen_payload_accessed": False,
        },
    )

    if resource_blocked_reason:
        _write_json_new(
            output_dir / "resource_decision.json",
            {"status": "RESOURCE_BLOCKED", "reason": resource_blocked_reason, "device": str(device), "cap_seconds": cap, "elapsed_seconds": elapsed},
        )
    evaluation_file_hash = sha256_file(output_dir / "evaluation_per_group_metrics.csv")
    run_manifest = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "code_source_sha256": source_hashes,
        "git_commit": code_state["commit"],
        "git_branch": code_state["branch"],
        "git_dirty_at_start": code_state["dirty"],
        "training_manifest_sha256": train_manifest["sha256"],
        "selection_manifest_sha256": selection_manifest["sha256"],
        "diagnostic_manifest_sha256": diagnostic_manifest["sha256"],
        "evaluation_input_manifest_sha256": input_hash,
        "evaluation_mask_manifest_sha256": evaluation_manifest["mask_manifest_sha256"],
        "checkpoint_freeze_manifest_sha256": sha256_file(output_dir / "all_checkpoints_frozen.json"),
        "evaluation_metrics_sha256": evaluation_file_hash,
        "evaluation_open_count": evaluation_lock["open_count"],
        "evaluation_group_access_count": 1,
        "training_stages": stage_records,
        "evaluation_rows": len(evaluation_rows),
        "training_log_rows": len(training_rows),
        "elapsed_wall_seconds": elapsed,
        "wall_clock_cap_seconds": cap,
        "within_wall_clock_cap": elapsed <= cap,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(),
        "new_h1_group_access": {
            "train_groups": len(train_ids),
            "selection_groups": len(selection_ids),
            "diagnostic_groups": len(diagnostic_ids),
            "evaluation_groups": len(evaluation_ids),
            "evaluation_open_count": 1,
        },
        "historical_protected_payload_access": {
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_screen_payload_accessed": False,
        },
        "final_h1_status": "RESOURCE_BLOCKED" if resource_blocked_reason else gate_decision["status"],
    }
    _write_json_new(output_dir / "run_manifest.json", run_manifest)
    print(f"H1 全新种子复核完成：{output_dir}")
    print(f"L=4 主 gate：{gate_decision['status']}；L=1 独立压力护栏：{pressure_decision['status']}。")
    print(f"共训练 {len(stage_records)} 个模型轨迹；训练、诊断和评价组均来自新 ID 命名空间。")
    print(f"GPU 墙钟 {elapsed / 60:.1f} 分钟 / 上限 {cap / 60:.1f} 分钟。")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 H1 新场景三种子复核")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--metric-contract", default=str(DEFAULT_METRIC_CONTRACT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    run(args.output, protocol_path=args.protocol, metric_contract_path=args.metric_contract)


if __name__ == "__main__":
    main()
