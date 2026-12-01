"""运行 H1 可选 SwinIR 描述性补充；使用全新评价组，不重开父 H1 评价集。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
    raise RuntimeError("必须在启动 Python 前设置 CUBLAS_WORKSPACE_CONFIG=:4096:8")

import numpy as np
import scipy
import torch

from experiments.phase_g_sar_jdsr_20261201 import runner as phase_g_runner
from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
    build_edsr,
    build_m2_single_path,
    build_m3_multiscale,
    build_swinir,
    parameter_counts,
)
from experiments.phase_g_sar_jdsr_20261201.statistics import paired_seed_group_bootstrap
from experiments.phase_h_sar_jdsr_20261202 import run_h1_replication as h1
from experiments.phase_h_sar_jdsr_20261202.phase_h_data import (
    GENERATOR_VERSION,
    make_phase_h_sample,
    phase_h_group_role,
    write_phase_h_manifest,
)
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol
from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import sha256_file
from experiments.phase_h_sar_jdsr_20261202.phase_h_statistics import SUMMARY_METRICS


REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PROTOCOL = REPO_ROOT / "protocols/mmcanet_phase_h/phase_h_swinir_descriptive_addendum_v1_cuda.json"
DEFAULT_OUTPUT = PACKAGE_DIR / "evidence/h1_swinir_descriptive_addendum_20261202_cuda_v1"
PARENT_H1_RUN = PACKAGE_DIR / "evidence/h1_fresh_seed_replication_20261202_cuda_v1"
SEEDS = (20261211, 20261212, 20261213)
CORE_METHODS = ("EDSR_joint", "M2_single_path", "M3_multiscale")
METHODS = (*CORE_METHODS, "SwinIR_joint")
BUILDERS = {
    "EDSR_joint": lambda: build_edsr(scale=2, num_feat=16, num_blocks=4),
    "M2_single_path": lambda: build_m2_single_path(num_feat=24, num_blocks=8),
    "M3_multiscale": lambda: build_m3_multiscale(num_feat=24, num_blocks=7),
    "SwinIR_joint": lambda: build_swinir(
        scale=2, img_size=32, embed_dim=32, depths=(2, 2), num_heads=(2, 2), window_size=4
    ),
}
SOURCE_PATHS = (
    "experiments/phase_g_sar_jdsr_20261201/runner.py",
    "experiments/phase_g_sar_jdsr_20261201/statistics.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_data.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_metrics.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_models.py",
    "experiments/phase_g_sar_jdsr_20261201/task_a_models_baseline.py",
    "BasicSR/basicsr/archs/arch_util.py",
    "BasicSR/basicsr/archs/swinir_arch.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_data.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_metrics.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_protocols.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_replication.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_statistics.py",
    "experiments/phase_h_sar_jdsr_20261202/run_h1_replication.py",
    "experiments/phase_h_sar_jdsr_20261202/phase_h_swinir_addendum.py",
    "experiments/phase_h_sar_jdsr_20261202/audit_h1_swinir_addendum.py",
)


def _write_json_new(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _write_text_new(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)


def _write_csv_new(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"拒绝创建无数据 CSV：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n", extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _git_value(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def _source_fingerprints() -> dict[str, str]:
    return {rel: sha256_file(REPO_ROOT / rel) for rel in SOURCE_PATHS}


def _environment() -> dict[str, Any]:
    return {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cuda:0",
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "gpu_free_memory_bytes_at_start": int(torch.cuda.mem_get_info(0)[0]),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }


def _materialize(group_ids: Sequence[int], looks: int) -> dict[str, Any]:
    samples = [make_phase_h_sample(int(group_id), looks=looks) for group_id in group_ids]
    if len({sample["role"] for sample in samples}) != 1:
        raise ValueError("SwinIR addendum 批次包含多个 group role")
    return {
        "group_ids": tuple(int(sample["group_id"]) for sample in samples),
        "scene_types": tuple(sample["scene_type"] for sample in samples),
        "samples": samples,
        "x": torch.from_numpy(np.stack([sample["reference"] for sample in samples])[:, None]),
        "y": torch.from_numpy(np.stack([sample["observation"] for sample in samples])[:, None]),
    }


def _load_parent_h1(protocol: Mapping[str, Any]) -> tuple[dict[tuple[str, int], dict[str, Any]], dict[str, Any]]:
    parent = protocol["parent_h1_checkpoints"]
    freeze_path = REPO_ROOT / parent["freeze_manifest_path"]
    if sha256_file(freeze_path) != parent["freeze_manifest_sha256"]:
        raise ValueError("父 H1 checkpoint freeze manifest SHA-256 不匹配")
    frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
    run_manifest = json.loads((PARENT_H1_RUN / "run_manifest.json").read_text(encoding="utf-8"))
    parent_audit = json.loads((PARENT_H1_RUN / "h1_independent_audit_v2.json").read_text(encoding="utf-8"))
    if frozen.get("protocol_sha256") != protocol["parent_h1_protocol"]["protocol_sha256"]:
        raise ValueError("父 H1 checkpoints 与原 H1 协议不匹配")
    if run_manifest.get("final_h1_status") != "FAIL" or parent_audit.get("audit_status") != "PASS":
        raise ValueError("父 H1 必须保留科学 gate FAIL 且证据 audit PASS")
    if run_manifest.get("evaluation_open_count") != 1:
        raise ValueError("父 H1 evaluation 开门记录异常")
    expected = {
        (method, int(seed))
        for method in CORE_METHODS
        for seed in SEEDS
    }
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for record in frozen.get("checkpoints", []):
        key = (str(record.get("method")), int(record.get("seed", -1)))
        if key not in expected or key in rows:
            raise ValueError(f"父 H1 checkpoint 集合非法或重复：{key}")
        path = (PARENT_H1_RUN / str(record.get("path", ""))).resolve()
        try:
            path.relative_to(PARENT_H1_RUN.resolve())
        except ValueError as exc:
            raise ValueError("父 H1 checkpoint 路径逃逸 run 目录") from exc
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ValueError(f"父 H1 checkpoint 缺失或 SHA-256 改变：{path}")
        rows[key] = {
            **record,
            "path": path,
            "repo_relative_path": path.relative_to(REPO_ROOT).as_posix(),
            "origin": "parent_h1_frozen",
        }
    if set(rows) != expected or len(rows) != int(parent["checkpoint_count"]):
        raise ValueError("父 H1 checkpoint 覆盖与协议不一致")
    return rows, frozen


def _write_checkpoint_freeze(
    output_dir: Path,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    parent_rows: Mapping[tuple[str, int], Mapping[str, Any]],
    addendum_rows: Sequence[Mapping[str, Any]],
    parent_freeze_sha256: str,
) -> dict[str, Any]:
    records = [dict(value) for value in parent_rows.values()] + [dict(value) for value in addendum_rows]
    expected = {(method, seed) for method in METHODS for seed in SEEDS}
    observed: set[tuple[str, int]] = set()
    checkpoints: list[dict[str, Any]] = []
    for record in records:
        key = (str(record["method"]), int(record["seed"]))
        if key not in expected or key in observed:
            raise ValueError(f"联合 checkpoint freeze 集合非法或重复：{key}")
        path = Path(record["path"]).resolve()
        try:
            relative = path.relative_to(REPO_ROOT).as_posix()
        except ValueError as exc:
            raise ValueError("SwinIR addendum checkpoint 必须保存在项目持久化 worktree") from exc
        if not path.is_file() or sha256_file(path) != record["sha256"]:
            raise ValueError(f"checkpoint 缺失或 SHA-256 改变：{path}")
        observed.add(key)
        checkpoints.append(
            {
                "method": key[0],
                "seed": key[1],
                "path": relative,
                "sha256": record["sha256"],
                "config_sha256": record.get("config_sha256"),
                "selected_update": int(record.get("selected_update", -1)),
                "parameters": int(record.get("parameters", -1)),
                "origin": str(record.get("origin")),
            }
        )
    if observed != expected:
        raise ValueError(f"联合 checkpoint freeze 不完整：missing={sorted(expected - observed)}")
    frozen = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "parent_h1_checkpoint_freeze_sha256": parent_freeze_sha256,
        "checkpoint_count": len(checkpoints),
        "checkpoints": sorted(checkpoints, key=lambda row: (row["method"], row["seed"])),
        "all_checkpoints_frozen": True,
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
        "parent_h1_evaluation_reopened": False,
    }
    _write_json_new(output_dir / "all_checkpoints_frozen.json", frozen)
    return frozen


def _open_evaluation_once(
    output_dir: Path,
    protocol: Mapping[str, Any],
    protocol_sha256: str,
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    lock_path = output_dir / "evaluation_open_lock.json"
    if lock_path.exists():
        raise FileExistsError("SwinIR addendum evaluation 已打开；禁止重开")
    if freeze.get("protocol_sha256") != protocol_sha256 or freeze.get("checkpoint_count") != 12:
        raise ValueError("evaluation 开门前必须冻结完整的 12 个 checkpoint")
    if freeze.get("all_checkpoints_frozen") is not True:
        raise ValueError("checkpoint freeze 未确认全部权重已冻结")
    freeze_path = output_dir / "all_checkpoints_frozen.json"
    freeze_digest = sha256_file(freeze_path)
    expected = {(method, int(seed)) for method in METHODS for seed in protocol["training"]["seeds"]}
    observed: set[tuple[str, int]] = set()
    for record in freeze.get("checkpoints", []):
        key = (str(record.get("method", "")), int(record.get("seed", -1)))
        if key not in expected or key in observed:
            raise ValueError(f"evaluation 开门时 checkpoint 键非法或重复：{key}")
        path = (REPO_ROOT / str(record.get("path", ""))).resolve()
        try:
            path.relative_to(REPO_ROOT)
        except ValueError as exc:
            raise ValueError("evaluation checkpoint 路径逃逸项目") from exc
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ValueError(f"evaluation 开门时 checkpoint 缺失或 SHA 改变：{path}")
        observed.add(key)
    if observed != expected:
        raise ValueError(f"evaluation 开门时 checkpoint 集合不完整：missing={len(expected-observed)}")
    parent_freeze_path = REPO_ROOT / protocol["parent_h1_checkpoints"]["freeze_manifest_path"]
    if sha256_file(parent_freeze_path) != protocol["parent_h1_checkpoints"]["freeze_manifest_sha256"]:
        raise ValueError("evaluation 开门时父 H1 checkpoint freeze SHA 已变化")
    lock = {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256,
        "open_count": 1,
        "checkpoint_freeze_manifest_sha256": freeze_digest,
        "checkpoint_count": 12,
        "evaluation_group_ids_half_open": protocol["groups"]["evaluation"]["group_ids_half_open"],
        "evaluation_generated_after_open": True,
        "model_selection_or_tuning_after_open_allowed": False,
        "parent_h1_evaluation_reopened": False,
        "test_set_accessed": False,
        "historical_confirmation_payload_accessed": False,
    }
    _write_json_new(lock_path, lock)
    return lock


def _verify_protocol(protocol_path: Path) -> tuple[dict[str, Any], bytes, str]:
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    digest = verify_frozen_protocol(protocol.get("protocol_id", ""), protocol_bytes)
    if protocol.get("generator", {}).get("version") != GENERATOR_VERSION:
        raise ValueError("SwinIR addendum generator version 不匹配")
    if protocol.get("groups", {}).get("evaluation", {}).get("group_ids_half_open") != [200768, 200896]:
        raise ValueError("SwinIR addendum evaluation group 范围与冻结范围不一致")
    return protocol, protocol_bytes, digest


def run(output: str | Path = DEFAULT_OUTPUT, *, protocol_path: str | Path = DEFAULT_PROTOCOL) -> Path:
    protocol_file = Path(protocol_path).resolve()
    protocol, protocol_bytes, protocol_digest = _verify_protocol(protocol_file)
    contract_file = REPO_ROOT / "protocols/mmcanet_phase_h/phase_h_metric_contract_v1.json"
    contract_bytes = contract_file.read_bytes()
    if hashlib.sha256(contract_bytes).hexdigest() != protocol["metric_contract"]["sha256"]:
        raise ValueError("SwinIR addendum metric contract SHA-256 不匹配")
    if not torch.cuda.is_available():
        raise RuntimeError("SwinIR addendum 冻结协议要求提权环境中可见 CUDA")
    torch.set_num_threads(int(protocol["resources"]["torch_threads"]))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(protocol["resources"]["device"])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_name(device) != protocol["resources"]["gpu"]:
        raise RuntimeError("当前 GPU 与资源校准设备不一致")
    if int(torch.cuda.mem_get_info(device)[0]) < 1_500_000_000:
        raise RuntimeError("GPU 空闲显存低于 1.5 GB；不启动正式训练")

    output_dir = Path(output).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    start_perf = time.perf_counter()
    started_unix = time.time()
    source_hashes = _source_fingerprints()
    code_state = {
        "commit": _git_value("rev-parse", "HEAD"),
        "branch": _git_value("branch", "--show-current"),
        "dirty": bool(_git_value("status", "--short", "--untracked-files=all")),
        "status_short": _git_value("status", "--short", "--untracked-files=all"),
    }
    _write_text_new(
        output_dir / "command.txt",
        f"conda run -n AISAR env CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1 "
        f"{sys.executable} -m experiments.phase_h_sar_jdsr_20261202.phase_h_swinir_addendum "
        f"--protocol {protocol_file} --output {output_dir}\n",
    )
    _write_text_new(output_dir / "protocol.json", protocol_bytes.decode("utf-8"))
    _write_text_new(output_dir / "metric_contract.json", contract_bytes.decode("utf-8"))
    _write_json_new(output_dir / "git_state.json", code_state)
    _write_json_new(output_dir / "environment.json", _environment())
    _write_json_new(
        output_dir / "source_hashes.json",
        {
            "code_source_sha256": source_hashes,
            "protocol_sha256": protocol_digest,
            "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        },
    )
    _write_json_new(
        output_dir / "pre_evaluation_freeze.json",
        {
            "protocol_sha256": protocol_digest,
            "parent_h1_status": "FAIL",
            "parent_h1_evidence_audit_status": "PASS",
            "evaluation_group_ids_half_open": protocol["groups"]["evaluation"]["group_ids_half_open"],
            "new_addendum_evaluation_generated": False,
            "test_set_accessed": False,
            "historical_confirmation_payload_accessed": False,
            "parent_h1_evaluation_reopened": False,
            "freeze_record_created_unix_seconds": started_unix,
        },
    )

    parent_rows, parent_freeze = _load_parent_h1(protocol)
    parent_freeze_sha = protocol["parent_h1_checkpoints"]["freeze_manifest_sha256"]
    train_spec = protocol["groups"]["train"]
    selection_spec = protocol["groups"]["selection"]
    train_ids = list(range(*train_spec["group_ids_half_open"]))
    selection_ids = list(range(*selection_spec["group_ids_half_open"]))
    train_manifest = h1._write_role_manifests(output_dir, "train", train_ids, train_spec["looks"])
    selection_manifest = h1._write_role_manifests(
        output_dir, "selection", selection_ids, selection_spec["looks"]
    )
    if train_manifest["sha256"] != train_spec["input_manifest_sha256"]:
        raise ValueError("重新生成的 train input manifest 不等于冻结 H1 清单")
    if selection_manifest["sha256"] != selection_spec["input_manifest_sha256"]:
        raise ValueError("重新生成的 selection input manifest 不等于冻结 H1 清单")
    _write_json_new(
        output_dir / "parent_input_manifest_reference.json",
        {
            "parent_h1_run_id": protocol["parent_h1_checkpoints"]["run_id"],
            "train_input_manifest_sha256": train_manifest["sha256"],
            "selection_input_manifest_sha256": selection_manifest["sha256"],
            "same_fixed_training_and_selection_groups": True,
        },
    )
    train_data = _materialize(train_ids, looks=4)
    selection_data = _materialize(selection_ids, looks=4)
    training = protocol["training"]
    stage_records: list[dict[str, Any]] = []
    checkpoint_records: list[dict[str, Any]] = []
    training_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        rng_record = h1._rng_fingerprint(seed)
        phase_g_runner.seed_everything(seed)
        model = BUILDERS["SwinIR_joint"]().to(device)
        parameter_count, trainable_count = parameter_counts(model)
        expected_parameters = int(training["methods"]["SwinIR_joint"]["expected_parameters"])
        if parameter_count != expected_parameters or trainable_count != expected_parameters:
            raise ValueError(f"SwinIR 参数量与冻结协议不符：{parameter_count}")
        stage_config = {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_digest,
            "method": "SwinIR_joint",
            "seed": seed,
            "architecture": training["methods"]["SwinIR_joint"],
            "updates": int(training["updates_per_method_seed"]),
            "batch_size": int(training["batch_size"]),
            "learning_rate": float(training["learning_rate"]),
            "optimizer": training["optimizer"],
            "loss": training["loss"],
            "selection_every_updates": int(training["selection_every_updates"]),
            "training_looks": 4,
            "device": str(device),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "train_input_manifest_sha256": train_manifest["sha256"],
            "selection_input_manifest_sha256": selection_manifest["sha256"],
            "code_source_sha256": source_hashes,
            "rng_fingerprint": rng_record,
        }
        stage_config["config_sha256"] = hashlib.sha256(h1._json_bytes(stage_config)).hexdigest()
        stage_name = f"SwinIR_joint_seed{seed}"
        _write_json_new(output_dir / "configs" / f"{stage_name}.json", stage_config)
        checkpoint_dir = output_dir / "checkpoints" / stage_name
        checkpoint_dir.mkdir(parents=True, exist_ok=False)
        fit_config = {
            "updates": stage_config["updates"],
            "batch_size": stage_config["batch_size"],
            "learning_rate": stage_config["learning_rate"],
            "eval_every": stage_config["selection_every_updates"],
            "seed": seed,
            "config_hash": stage_config["config_sha256"],
        }
        print(f"开始训练 SwinIR-Joint，seed={seed}，设备={device}，updates=5000。", flush=True)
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
                "method": "SwinIR_joint",
                "seed": seed,
                "config_sha256": stage_config["config_sha256"],
                "protocol_sha256": protocol_digest,
                "selected_update": int(result["best_step"]),
                "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
                "model_state": {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                },
            },
        )
        selected_hash = sha256_file(selected_path)
        latest_path = Path(result["latest_checkpoint"]).resolve()
        stage_record = {
            "method": "SwinIR_joint",
            "seed": seed,
            "updates": int(result["updates"]),
            "best_step": int(result["best_step"]),
            "best_selection_psnr_db": float(result["best_selection_psnr_db"]),
            "mean_training_l1": float(result["mean_training_l1"]),
            "elapsed_seconds": float(result["elapsed_seconds"]),
            "updates_per_second": float(result["updates_per_second"]),
            "parameters": parameter_count,
            "trainable_parameters": trainable_count,
            "config_sha256": stage_config["config_sha256"],
            "selected_checkpoint_path": selected_path.relative_to(output_dir).as_posix(),
            "selected_checkpoint_sha256": selected_hash,
            "latest_training_checkpoint_path": latest_path.relative_to(output_dir).as_posix(),
            "latest_training_checkpoint_sha256": sha256_file(latest_path),
        }
        stage_records.append(stage_record)
        checkpoint_records.append(
            {
                "method": "SwinIR_joint",
                "seed": seed,
                "path": selected_path,
                "sha256": selected_hash,
                "config_sha256": stage_config["config_sha256"],
                "selected_update": int(result["best_step"]),
                "parameters": parameter_count,
                "origin": "swinir_addendum",
            }
        )
        training_rows.extend(
            {"method": "SwinIR_joint", "seed": seed, **row} for row in result["training_log"]
        )
        selection_rows.extend(
            {"method": "SwinIR_joint", "seed": seed, **row} for row in result["selection_log"]
        )
        _write_csv_new(
            output_dir / "training_logs" / f"{stage_name}_train_log.csv",
            [{"step": row["step"], "training_l1": row["training_l1"]} for row in result["training_log"]],
        )
        _write_csv_new(
            output_dir / "training_logs" / f"{stage_name}_selection_metrics.csv",
            result["selection_log"],
        )
        print(
            f"完成 SwinIR-Joint，seed={seed}，best_step={result['best_step']}，"
            f"耗时 {result['elapsed_seconds']:.1f} 秒。",
            flush=True,
        )
        del model, result

    _write_csv_new(output_dir / "training_stage_summary.csv", stage_records)
    _write_csv_new(output_dir / "training_log.csv", training_rows)
    _write_csv_new(output_dir / "selection_metrics.csv", selection_rows)
    addendum_checkpoint_rows = [
        {
            **record,
            "path": str(record["path"]),
            "origin": "swinir_addendum",
        }
        for record in checkpoint_records
    ]
    freeze = _write_checkpoint_freeze(
        output_dir,
        protocol,
        protocol_digest,
        parent_rows,
        addendum_checkpoint_rows,
        parent_freeze_sha,
    )
    if time.perf_counter() - start_perf > int(protocol["resources"]["wall_clock_cap_seconds"]):
        _write_json_new(
            output_dir / "resource_decision.json",
            {
                "status": "RESOURCE_BLOCKED",
                "reason": "SwinIR 训练超过冻结墙钟预算；未打开 addendum evaluation。",
                "training_elapsed_seconds": time.perf_counter() - start_perf,
                "cap_seconds": int(protocol["resources"]["wall_clock_cap_seconds"]),
                "test_set_accessed": False,
                "evaluation_groups_generated": False,
            },
        )
        raise RuntimeError("SwinIR 训练超过冻结预算；保留 checkpoint，不访问 addendum evaluation")

    lock = _open_evaluation_once(output_dir, protocol, protocol_digest, freeze)
    evaluation_spec = protocol["groups"]["evaluation"]
    evaluation_ids = list(range(*evaluation_spec["group_ids_half_open"]))
    if any(phase_h_group_role(group_id) != "evaluation" for group_id in evaluation_ids):
        raise ValueError("addendum evaluation group role 错误")

    evaluation_data_by_looks: dict[int, dict[str, Any]] = {}
    evaluation_samples: dict[tuple[int, int], Mapping[str, Any]] = {}
    for looks_value in evaluation_spec["looks"]:
        looks = int(looks_value)
        data = _materialize(evaluation_ids, looks)
        evaluation_data_by_looks[looks] = data
        for sample in data["samples"]:
            key = (int(sample["group_id"]), looks)
            if key in evaluation_samples:
                raise ValueError(f"addendum evaluation sample 重复：{key}")
            evaluation_samples[key] = sample
    expected_sample_keys = {
        (group_id, int(looks))
        for group_id in evaluation_ids
        for looks in evaluation_spec["looks"]
    }
    if set(evaluation_samples) != expected_sample_keys:
        raise ValueError("addendum evaluation samples 不完整")

    evaluation_manifest = write_phase_h_manifest(
        output_dir / "manifests" / "evaluation_input_manifest.csv",
        evaluation_ids,
        list(map(int, evaluation_spec["looks"])),
        role="evaluation",
        mask_manifest_path=output_dir / "manifests" / "evaluation_mask_manifest.csv",
        samples=evaluation_samples,
    )
    evaluation_rows: list[dict[str, Any]] = []
    for looks in map(int, evaluation_spec["looks"]):
        data = evaluation_data_by_looks[looks]
        for seed in SEEDS:
            for method in METHODS:
                if method in CORE_METHODS:
                    frozen = parent_rows[(method, seed)]
                else:
                    frozen = next(
                        row for row in freeze["checkpoints"]
                        if row["method"] == method and int(row["seed"]) == seed
                    )
                    frozen = {**frozen, "path": REPO_ROOT / frozen["path"]}
                checkpoint_path = Path(frozen["path"])
                if sha256_file(checkpoint_path) != frozen["sha256"]:
                    raise ValueError(f"evaluation 前 checkpoint SHA-256 已变化：{checkpoint_path}")
                model = BUILDERS[method]().to(device)
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint["model_state"], strict=True)
                model.eval()
                predictions = phase_g_runner.predict_tensor(model, data["y"], batch_size=16)
                if predictions.shape != (len(data["samples"]), 64, 64):
                    raise ValueError("SwinIR addendum output shape 违反 64×64 契约")
                for index, sample in enumerate(data["samples"]):
                    evaluation_rows.append(
                        h1._metric_row(
                            prediction=predictions[index],
                            sample=sample,
                            method=method,
                            seed=seed,
                            looks=looks,
                        )
                    )
                del model, checkpoint, predictions
        print(f"完成 addendum evaluation：L={looks}，{len(evaluation_ids)} 个新组。", flush=True)
    _write_csv_new(output_dir / "evaluation_per_group_metrics.csv", evaluation_rows)

    comparison_rows: list[dict[str, Any]] = []
    comparison_records: list[dict[str, Any]] = []
    for looks in map(int, protocol["comparisons"]["looks"]):
        for baseline in CORE_METHODS:
            for metric in protocol["comparisons"]["metrics"]:
                record = paired_seed_group_bootstrap(
                    evaluation_rows,
                    method_a="SwinIR_joint",
                    method_b=baseline,
                    metric=str(metric),
                    looks=looks,
                    expected_seeds=SEEDS,
                    expected_group_ids=evaluation_ids,
                    seed=int(protocol["comparisons"]["statistics"]["seed"]),
                    resamples=int(protocol["comparisons"]["statistics"]["resamples"]),
                )
                record["interpretation"] = "描述性配对比较；不构成 gate 或方法晋级"
                comparison_records.append(record)
                comparison_rows.append(
                    {
                        **{key: value for key, value in record.items() if key != "per_seed"},
                        "per_seed_json": json.dumps(record["per_seed"], ensure_ascii=False, sort_keys=True),
                    }
                )
    _write_csv_new(output_dir / "pairwise_descriptive_summary.csv", comparison_rows)
    _write_json_new(
        output_dir / "pairwise_descriptive_summary.json",
        {
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": protocol_digest,
            "descriptive_only": True,
            "gate": None,
            "comparisons": comparison_records,
        },
    )
    method_summaries: list[dict[str, Any]] = []
    for method in METHODS:
        for seed in SEEDS:
            for looks in map(int, protocol["comparisons"]["looks"]):
                selected = [
                    row for row in evaluation_rows
                    if row["method"] == method and int(row["seed"]) == seed and int(row["looks"]) == looks
                ]
                for metric in SUMMARY_METRICS:
                    if metric == "edge_strength_absolute_ratio_deviation":
                        values = np.abs(
                            np.asarray([float(row["edge_strength_ratio"]) for row in selected]) - 1.0
                        )
                    else:
                        values = np.asarray([float(row[metric]) for row in selected], dtype=np.float64)
                    method_summaries.append(
                        {
                            "method": method,
                            "seed": seed,
                            "looks": looks,
                            "metric": metric,
                            "groups": int(values.size),
                            "mean": float(values.mean()),
                            "sample_std": float(values.std(ddof=1)),
                            "median": float(np.median(values)),
                        }
                    )
    _write_csv_new(output_dir / "method_seed_summary.csv", method_summaries)
    evaluation_input_path = output_dir / "manifests" / "evaluation_input_manifest.csv"
    evaluation_mask_path = output_dir / "manifests" / "evaluation_mask_manifest.csv"
    elapsed = time.perf_counter() - start_perf
    cap = int(protocol["resources"]["wall_clock_cap_seconds"])
    run_manifest = {
        "schema_version": 1,
        "run_id": output_dir.name,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_digest,
        "parent_h1_protocol_sha256": protocol["parent_h1_protocol"]["protocol_sha256"],
        "parent_h1_status": "FAIL",
        "parent_h1_audit_status": "PASS",
        "parent_h1_checkpoint_freeze_manifest_sha256": parent_freeze_sha,
        "parent_h1_evaluation_reopened": False,
        "parent_h1_evaluation_group_ids_reused": False,
        "metric_contract_sha256": hashlib.sha256(contract_bytes).hexdigest(),
        "code_source_sha256": source_hashes,
        "git_commit": code_state["commit"],
        "git_branch": code_state["branch"],
        "git_dirty_at_start": code_state["dirty"],
        "training_manifest_sha256": train_manifest["sha256"],
        "selection_manifest_sha256": selection_manifest["sha256"],
        "evaluation_input_manifest_sha256": sha256_file(evaluation_input_path),
        "evaluation_mask_manifest_sha256": sha256_file(evaluation_mask_path),
        "checkpoint_freeze_manifest_sha256": sha256_file(output_dir / "all_checkpoints_frozen.json"),
        "evaluation_metrics_sha256": sha256_file(output_dir / "evaluation_per_group_metrics.csv"),
        "pairwise_summary_sha256": sha256_file(output_dir / "pairwise_descriptive_summary.json"),
        "evaluation_open_count": lock["open_count"],
        "evaluation_rows": len(evaluation_rows),
        "expected_evaluation_rows": len(METHODS) * len(SEEDS) * len(evaluation_ids) * len(evaluation_spec["looks"]),
        "evaluation_group_ids": evaluation_ids,
        "evaluation_looks": list(map(int, evaluation_spec["looks"])),
        "training_stages": stage_records,
        "training_rows": len(training_rows),
        "elapsed_wall_seconds": elapsed,
        "wall_clock_cap_seconds": cap,
        "within_wall_clock_cap": elapsed <= cap,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "new_swinir_checkpoint_count": len(checkpoint_records),
        "total_frozen_checkpoint_count": freeze["checkpoint_count"],
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_screen_payload_accessed": False,
        "parent_h1_evaluation_reopened": False,
        "gate": None,
        "descriptive_only": True,
    }
    _write_json_new(output_dir / "run_manifest.json", run_manifest)
    print(f"SwinIR H1 描述性补充完成：{output_dir}")
    print(f"新增评价组 {len(evaluation_ids)}，逐组结果 {len(evaluation_rows)} 行；原 H1 gate 保持 FAIL。")
    print(f"GPU 墙钟 {elapsed/60:.1f} 分钟 / 上限 {cap/60:.1f} 分钟。")
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 H1 SwinIR 描述性补充")
    parser.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    arguments = parser.parse_args()
    run(arguments.output, protocol_path=arguments.protocol)


if __name__ == "__main__":
    main()
