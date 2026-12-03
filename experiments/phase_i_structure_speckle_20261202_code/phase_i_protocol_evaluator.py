"""使用同一份清单化固定输入评价冻结的 Phase I 模型。"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import LOOKS_LEVELS
from experiments.phase_i_structure_speckle_20261202_code.phase_i_evaluation import (
    aggregate_group_metrics,
    evaluate_fixed_noise,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    canonical_json_bytes,
    environment_record,
    git_record,
    sha256_file,
    verify_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import (
    count_parameters,
    estimate_conv_macs,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model


REPO = Path(__file__).resolve().parents[2]
SOURCE_PATHS = (
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_evaluation.py"),
    Path(__file__).with_name("phase_i_governance.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_models.py"),
    Path(__file__).with_name("phase_i_training.py"),
)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 中应为 JSON 对象")
    return value


def _write_json_create(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def _load_model(entry: dict[str, Any], device: torch.device) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    run_dir = _resolve_path(entry["run_dir"])
    config_path = run_dir / "config.json"
    runtime_path = run_dir / "runtime.json"
    training_manifest_path = run_dir / "manifest.json"
    checkpoint_path = run_dir / "best.pt"
    config = _read_json(config_path)
    runtime = _read_json(runtime_path)
    training_manifest = _read_json(training_manifest_path)
    checkpoint_sha = sha256_file(checkpoint_path)
    expected_hashes = {
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "effective_config_sha256": sha256_file(config_path),
        "runtime_sha256": sha256_file(runtime_path),
        "checkpoint_sha256": checkpoint_sha,
    }
    hash_labels = {
        "training_manifest_sha256": "training manifest",
        "effective_config_sha256": "effective config",
        "runtime_sha256": "runtime",
        "checkpoint_sha256": "checkpoint",
    }
    for key, observed in expected_hashes.items():
        if entry.get(key) != observed:
            raise ValueError(f"{entry['model_id']} 的 {hash_labels[key]} SHA-256 与冻结评价 protocol 不匹配")
    if checkpoint_sha != runtime.get("checkpoint_sha256"):
        raise ValueError(f"{entry['model_id']} 的 checkpoint SHA-256 不匹配")
    expected_training_protocol = entry.get("training_protocol_sha256")
    if (
        not isinstance(expected_training_protocol, str)
        or len(expected_training_protocol) != 64
        or training_manifest.get("protocol_sha256") != expected_training_protocol
    ):
        raise ValueError(f"{entry['model_id']} 的训练协议 SHA-256 不匹配")
    required_false_flags = ("test_set_accessed", "test_set_used")
    for name, record in (("runtime", runtime), ("effective config", config), ("training manifest", training_manifest)):
        if any(record.get(flag) is not False for flag in required_false_flags):
            raise ValueError(f"{entry['model_id']} 的 {name} 必须显式记录未访问和未使用 test")
    required_history_flags = (
        "historical_confirmation_payload_accessed",
        "historical_confirmation_payload_used",
        "historical_phase_g_or_h_evaluation_payload_accessed",
        "historical_phase_g_or_h_evaluation_payload_used",
    )
    if any(training_manifest.get(flag) is not False for flag in required_history_flags):
        raise ValueError(f"{entry['model_id']} 的 training manifest 历史 payload 标记必须显式记录未访问")
    manifest_configuration = training_manifest.get("configuration")
    if not isinstance(manifest_configuration, dict):
        raise ValueError(f"{entry['model_id']} 的 training manifest 缺少 configuration")
    if hashlib.sha256(canonical_json_bytes(manifest_configuration)).hexdigest() != training_manifest.get("configuration_sha256"):
        raise ValueError(f"{entry['model_id']} 的 training configuration hash 无效")
    input_files = training_manifest.get("input_files")
    if not isinstance(input_files, dict):
        raise ValueError(f"{entry['model_id']} 的 training manifest 缺少 input_files")
    for name, path in (("best_checkpoint", checkpoint_path), ("runtime", runtime_path)):
        record = input_files.get(name)
        if not isinstance(record, dict) or record.get("sha256") != sha256_file(path):
            raise ValueError(f"{entry['model_id']} 的 manifest {name} hash 无效")
    run_config_record = input_files.get("run_config")
    if not isinstance(run_config_record, dict) or not isinstance(run_config_record.get("path"), str):
        raise ValueError(f"{entry['model_id']} 的 training manifest 缺少原始 run_config")
    run_config_path = _resolve_path(run_config_record["path"])
    if sha256_file(run_config_path) != run_config_record.get("sha256"):
        raise ValueError(f"{entry['model_id']} 的原始 run_config hash 无效")
    run_config = _read_json(run_config_path)
    manifest_user_config = dict(manifest_configuration)
    command = manifest_user_config.pop("command", None)
    if manifest_user_config != run_config or not isinstance(command, str) or not command:
        raise ValueError(f"{entry['model_id']} 的 run_config 与 training manifest 不一致")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_config = checkpoint.get("config")
    if not isinstance(checkpoint_config, dict) or checkpoint_config != config:
        raise ValueError(f"{entry['model_id']} 的 effective config 与 checkpoint config 不一致")
    model_fields = ("model_name", "conditioned", "channels", "blocks", "multiscale", "dual_branch", "embed_dim", "seed")
    for key in model_fields:
        if key in run_config and run_config[key] != config.get(key):
            raise ValueError(f"{entry['model_id']} 的 effective config 与 run_config 中 {key} 不一致")
    if entry.get("model_name") != config.get("model_name"):
        raise ValueError(f"{entry['model_id']} 的 model_name 与冻结评价 protocol 不一致")
    if runtime.get("best_step") != checkpoint.get("step"):
        raise ValueError(f"{entry['model_id']} 的 checkpoint step 与 runtime 不一致")
    model = make_model(
        str(config["model_name"]),
        conditioned=bool(config.get("conditioned", False)),
        channels=int(config.get("channels", 32)),
        blocks=int(config.get("blocks", 8)),
        multiscale=bool(config.get("multiscale", True)),
        dual_branch=bool(config.get("dual_branch", True)),
        embed_dim=int(config.get("embed_dim", 32)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, config, {
        "run_dir": run_dir,
        "config_sha256": sha256_file(config_path),
        "runtime_sha256": sha256_file(runtime_path),
        "training_manifest_sha256": sha256_file(training_manifest_path),
        "effective_config_sha256": sha256_file(config_path),
        "checkpoint_sha256": checkpoint_sha,
        "training_protocol_sha256": training_manifest.get("protocol_sha256"),
        "runtime": runtime,
    }


def _validate_protocol_data(protocol: dict[str, Any]) -> tuple[dict[str, Any], Path, Path, Path, Path, list[int], list[int]]:
    dataset = protocol.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("protocol 的 dataset 必须是对象")
    role = str(dataset.get("role", "")).lower()
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES, group_role

    if role not in PHASE_I_GROUP_RANGES:
        raise ValueError("评价角色必须是已登记的 Phase I 非 test 数据角色")
    if protocol.get("test_set_accessed") is not False or protocol.get("test_set_used") is not False:
        raise ValueError("protocol 必须将 test_set_accessed 和 test_set_used 显式设为 false")
    history_flags = (
        "historical_confirmation_payload_accessed",
        "historical_confirmation_payload_used",
        "historical_phase_g_or_h_evaluation_payload_accessed",
        "historical_phase_g_or_h_evaluation_payload_used",
    )
    if any(protocol.get(flag) is not False for flag in history_flags):
        raise ValueError("protocol 必须显式记录未访问历史 confirmation 和 Phase G/H evaluation payload")
    selection_or_model_choice = protocol.get("selection_or_model_choice")
    if not isinstance(selection_or_model_choice, bool):
        raise ValueError("protocol 必须显式声明 selection_or_model_choice")
    group_ids = [int(value) for value in dataset["group_ids"]]
    looks = [int(value) for value in dataset.get("looks", LOOKS_LEVELS)]
    if not group_ids or len(group_ids) != len(set(group_ids)):
        raise ValueError("dataset group ID 必须非空且唯一")
    additional_looks = [int(value) for value in protocol.get("additional_evaluation_looks", [])]
    allowed_looks = set(LOOKS_LEVELS) | set(additional_looks)
    if not looks or len(looks) != len(set(looks)) or any(look < 1 or look not in allowed_looks for look in looks):
        raise ValueError("dataset looks 必须来自冻结水平或 protocol 声明的额外评价水平")
    if any(look in LOOKS_LEVELS for look in additional_looks) or len(set(additional_looks)) != len(additional_looks):
        raise ValueError("additional_evaluation_looks 只能列出唯一的额外噪声水平")
    if not set(additional_looks).issubset({3, 6}):
        raise ValueError("当前 Phase I 额外评价水平只允许预登记的 L=3 和 L=6")
    observed_roles = {group_role(group_id) for group_id in group_ids}
    if observed_roles != {role}:
        raise ValueError("dataset group role 与 protocol 声明的评价角色不一致")
    if role in {"final_independent", "i1_final_v2"} and selection_or_model_choice:
        raise ValueError("final cohort 不能用于模型选择")
    paths = tuple(_resolve_path(dataset[name]) for name in ("scene_bank", "scene_manifest", "noise_bank", "noise_manifest"))
    for path, key in zip(paths, ("scene_bank_sha256", "scene_manifest_sha256", "noise_bank_sha256", "noise_manifest_sha256")):
        if sha256_file(path) != dataset.get(key):
            raise ValueError(f"dataset 的 {key} SHA-256 不匹配")
    scene_manifest = _read_json(paths[1])
    noise_manifest = _read_json(paths[3])
    if scene_manifest.get("bank_sha256") != dataset["scene_bank_sha256"] or noise_manifest.get("bank_sha256") != dataset["noise_bank_sha256"]:
        raise ValueError("数据 manifest 的 bank hash 与冻结 protocol 不一致")
    for name, manifest in (("scene", scene_manifest), ("noise", noise_manifest)):
        if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
            raise ValueError(f"{name} manifest 必须显式记录未访问和未使用 test")
        if manifest.get("historical_confirmation_payload_accessed") is not False or manifest.get("historical_confirmation_payload_used") is not False:
            raise ValueError(f"{name} manifest 不能使用历史 confirmation payload")
    scene_records = scene_manifest.get("records", [])
    scene_ids = [int(record["group_id"]) for record in scene_records]
    if scene_ids != group_ids:
        raise ValueError("scene manifest 的 group 顺序与冻结 protocol 不一致")
    if noise_manifest.get("looks_levels") != looks:
        raise ValueError("noise manifest 的 look 轴顺序与冻结评价 protocol 不一致")
    noise_ids = [int(record["group_id"]) for record in noise_manifest.get("records", [])]
    noise_looks = [int(record["looks"]) for record in noise_manifest.get("records", [])]
    observed_pairs = list(zip(noise_ids, noise_looks))
    expected_pairs = [(group_id, look) for group_id in group_ids for look in looks]
    if observed_pairs != expected_pairs:
        raise ValueError("noise manifest 未按冻结顺序完整覆盖 group/look 矩阵")
    if noise_manifest.get("group_ids") != group_ids:
        raise ValueError("noise manifest 的 group 顺序与冻结 protocol 不一致")
    return dataset, *paths, group_ids, looks


def evaluate_protocol(protocol_path: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    protocol = verify_frozen_protocol(protocol_file)
    expected_sources = protocol.get("source_sha256", {})
    actual_sources = {path.name: sha256_file(path) for path in SOURCE_PATHS}
    if actual_sources != expected_sources:
        raise ValueError("评价代码与冻结 protocol 不一致")
    dataset, scene_path, scene_manifest_path, noise_path, noise_manifest_path, group_ids, looks = _validate_protocol_data(protocol)
    model_entries = protocol.get("models")
    if not isinstance(model_entries, list) or not model_entries:
        raise ValueError("protocol 必须包含至少一个模型")
    model_ids = [str(entry.get("model_id", "")) for entry in model_entries]
    if any(not value for value in model_ids) or len(set(model_ids)) != len(model_ids):
        raise ValueError("model ID 必须非空且唯一")
    output_root = _resolve_path(protocol["output_root"])
    if output_root.exists():
        raise FileExistsError(output_root)
    device = torch.device(protocol.get("device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("冻结评价 protocol 要求 CUDA，但当前设备不可用")
    batch_size = int(protocol.get("batch_size", 8))
    if batch_size < 1:
        raise ValueError("batch_size 必须为正数")
    scenes = np.load(scene_path, mmap_mode="r")
    noise_bank = np.load(noise_path, mmap_mode="r")
    if scenes.ndim != 4 or scenes.shape[0] != len(group_ids):
        raise ValueError("scene bank 必须符合 [groups,1,H,W] 且与 manifest 匹配")
    if noise_bank.shape != (len(group_ids), len(looks), 1, scenes.shape[-2] // 2, scenes.shape[-1] // 2):
        raise ValueError("noise bank 尺寸必须匹配 group、look 与固定 2×观测算子")
    if not np.isfinite(scenes).all() or not np.isfinite(noise_bank).all():
        raise ValueError("评价 bank 含 NaN 或 Inf")
    scene_manifest = _read_json(scene_manifest_path)
    metadata = {int(row["group_id"]): row for row in scene_manifest["records"]}
    references = np.array(scenes, dtype=np.float32, copy=True)
    speckle_by_look = {
        look: np.array(noise_bank[:, index], dtype=np.float32, copy=True)
        for index, look in enumerate(looks)
    }
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(exist_ok=False)
    rows: list[dict[str, Any]] = []
    model_summaries: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for entry in model_entries:
            model_started = time.perf_counter()
            model, config, files = _load_model(entry, device)
            condition_modes = tuple(entry.get("condition_modes") or (("correct",) if getattr(model, "conditioned", False) else ("not_applicable",)))
            macs = estimate_conv_macs(model, (1, 1, scenes.shape[-2] // 2, scenes.shape[-1] // 2), device)
            model_rows = evaluate_fixed_noise(
                model,
                references,
                speckle_by_look,
                group_ids,
                model_id=str(entry["model_id"]),
                seed=int(config.get("seed", -1)),
                metadata_by_group=metadata,
                condition_modes=condition_modes,
                device=device,
                batch_size=batch_size,
            )
            rows.extend(model_rows)
            model_summaries.append({
                "model_id": str(entry["model_id"]),
                "model_name": str(config["model_name"]),
                "parameter_count": count_parameters(model),
                "macs_per_lr_image": macs,
                "condition_modes": list(condition_modes),
                "elapsed_s": time.perf_counter() - model_started,
                "run_dir": str(files["run_dir"]),
                "config_sha256": files["config_sha256"],
                "runtime_sha256": files["runtime_sha256"],
                "training_manifest_sha256": files["training_manifest_sha256"],
                "checkpoint_sha256": files["checkpoint_sha256"],
                "training_protocol_sha256": files["training_protocol_sha256"],
                "training_best_step": files["runtime"].get("best_step"),
            })
            del model
        summary_rows = aggregate_group_metrics(rows)
        for filename, output_rows in (("per_group_metrics.csv", rows), ("summary_by_model_look.csv", summary_rows)):
            path = output_root / filename
            fieldnames = sorted({key for row in output_rows for key in row})
            with path.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(output_rows)
        manifest = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "protocol_path": str(protocol_file),
            "protocol_sha256": protocol["protocol_sha256"],
            "dataset_role": dataset["role"],
            "group_ids": group_ids,
            "looks": looks,
            "data_sha256": {
                "scene_bank": sha256_file(scene_path),
                "scene_manifest": sha256_file(scene_manifest_path),
                "noise_bank": sha256_file(noise_path),
                "noise_manifest": sha256_file(noise_manifest_path),
            },
            "source_sha256": actual_sources,
            "environment": environment_record(),
            "git": git_record(),
            "models": model_summaries,
            "rows": len(rows),
            "summary_rows": len(summary_rows),
            "elapsed_s": time.perf_counter() - started,
            "result_sha256": {
                "per_group_metrics.csv": sha256_file(output_root / "per_group_metrics.csv"),
                "summary_by_model_look.csv": sha256_file(output_root / "summary_by_model_look.csv"),
            },
            "selection_or_model_choice": bool(protocol.get("selection_or_model_choice", False)),
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False,
            "historical_phase_g_or_h_evaluation_payload_used": False,
        }
        _write_json_create(output_root / "manifest.json", manifest)
        print(json.dumps({"output_root": str(output_root), "rows": len(rows), "summary_rows": len(summary_rows), "elapsed_s": manifest["elapsed_s"]}, ensure_ascii=False, sort_keys=True))
        return manifest
    except Exception as error:
        _write_json_create(output_root / "failure.json", {
            "status": "FAILED",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False,
            "historical_phase_g_or_h_evaluation_payload_used": False,
        })
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="使用固定输入评价冻结的 Phase I 模型")
    parser.add_argument("--protocol", required=True)
    arguments = parser.parse_args()
    evaluate_protocol(arguments.protocol)


if __name__ == "__main__":
    main()
