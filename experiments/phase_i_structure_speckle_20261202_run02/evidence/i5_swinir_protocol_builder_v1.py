"""冻结 I5 的 SwinIR 补充 Screen，并生成可复现训练配置。"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    sha256_file,
    verify_frozen_protocol,
    write_frozen_protocol,
)

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02"
DATA_ROOT = RUN_ROOT / "data"
I5_COHORT_ROOT = RUN_ROOT / "data/phase_i_i5_cohorts_v1"
PROTOCOL_PATH = REPO / "protocols/mmcanet_phase_i/phase_i_i5_swinir_screen_v1.json"
CONFIG_ROOT = REPO / "configs/phase_i/i5_swinir_screen_v1"
SOURCE_FILES = (
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_i5_swinir.py",
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_runner.py",
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_training.py",
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py",
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_models.py",
    REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py",
)
SEEDS = (202612101, 202612102, 202612103)
LOOKS = (1, 2, 3, 4, 6, 8)


def _validate_sha(value: Any, label: str) -> str:
    text = str(value)
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise ValueError(f"{label} 必须是小写 SHA-256")
    return text


def _normalize_replicates(dataset: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    raw = dataset.get("noise_replicates")
    if not isinstance(raw, Mapping):
        raise ValueError("Screen 必须绑定三个固定噪声 realization")
    normalized: dict[str, dict[str, str]] = {}
    for replicate in (1, 2, 3):
        item = raw.get(replicate, raw.get(str(replicate)))
        if not isinstance(item, Mapping):
            raise ValueError("Screen 必须绑定三个固定噪声 realization")
        normalized[str(replicate)] = {
            "noise_bank_sha256": _validate_sha(item.get("noise_bank_sha256"), "noise bank hash"),
            "noise_manifest_sha256": _validate_sha(item.get("noise_manifest_sha256"), "noise manifest hash"),
        }
    bank_hashes = {item["noise_bank_sha256"] for item in normalized.values()}
    manifest_hashes = {item["noise_manifest_sha256"] for item in normalized.values()}
    if len(bank_hashes) != 3 or len(manifest_hashes) != 3:
        raise ValueError("三份固定噪声 bank 必须互不相同")
    return normalized


def build_swinir_screen_protocol(
    *,
    protocol_id: str,
    dataset: Mapping[str, Any],
    training_seeds: Sequence[int],
    training_updates: int,
    source_sha256: Mapping[str, str],
    training_data: Mapping[str, str] | None = None,
    cohort_protocol_sha256: str | None = None,
    session_access_disclosure: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """建立只读 Screen 的事后补充基线协议，不允许 Final/test 输入。"""
    if protocol_id != "phase_i_i5_swinir_screen_v1":
        raise ValueError("SwinIR Screen protocol_id 不匹配")
    if dataset.get("role") != "i1_screen_v2":
        raise ValueError("SwinIR 补充评价只允许使用已登记的 i1_screen_v2")
    group_ids = [int(value) for value in dataset.get("group_ids", [])]
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    if group_ids != list(range(start, stop)):
        raise ValueError("SwinIR Screen 必须按冻结顺序完整包含 512 个 group")
    looks = [int(value) for value in dataset.get("looks", [])]
    if looks != list(LOOKS):
        raise ValueError("SwinIR Screen looks 必须完整匹配冻结的六个水平")
    seeds = [int(seed) for seed in training_seeds]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(seed < 0 for seed in seeds):
        raise ValueError("SwinIR Screen 必须预先固定三个不同训练 seed")
    if isinstance(training_updates, bool) or int(training_updates) != 5000:
        raise ValueError("SwinIR 补充 Screen 的更新预算固定为 5,000")
    normalized_noise = _normalize_replicates(dataset)
    scene_hash = _validate_sha(dataset.get("scene_bank_sha256"), "scene bank hash")
    scene_manifest_hash = _validate_sha(dataset.get("scene_manifest_sha256"), "scene manifest hash")
    if not source_sha256:
        raise ValueError("必须绑定训练与模型源文件 hash")
    sources = {str(name): _validate_sha(value, f"source {name}") for name, value in source_sha256.items()}
    train_inputs = dict(training_data or {})
    for name, value in train_inputs.items():
        _validate_sha(value, f"training input {name}")
    cohort_hash = _validate_sha(cohort_protocol_sha256, "I5 cohort protocol hash") if cohort_protocol_sha256 else None

    protocol: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": protocol_id,
        "phase": "I5-SWINIR-SCREEN",
        "status": "FROZEN_BEFORE_SWINIR_TRAINING",
        "objective": "在已消费的 Phase I Screen 上，补充测量三 seed、5,000 updates 的轻量 SwinIR 强基线；仅作描述性筛选，不进入候选晋级。",
        "model": {
            "model_name": "swinir",
            "scale": 2,
            "embed_dim": 32,
            "depths": [2, 2],
            "num_heads": [2, 2],
            "window_size": 4,
            "parameterization": "phase_i_training.make_model 的固定 SwinIR 配置",
        },
        "training": {
            "train_role": "i1_train_v2",
            "train_count": 8192,
            "train_data_sha256": train_inputs,
            "seeds": seeds,
            "updates": int(training_updates),
            "batch_size": 8,
            "optimizer": "Adam",
            "learning_rate": 0.0003,
            "warmup_updates": 500,
            "schedule": "cosine",
            "schedule_horizon_updates": int(training_updates),
            "loss": "pixel L1",
            "online_noise": True,
            "look_levels": [1, 2, 4, 8],
            "selection_every": 500,
            "checkpoint_rule": "I1 Selection 上按六个冻结训练 look 的平均 PSNR 选择 best；不查看 Screen 指标选 epoch。",
            "amp": True,
        },
        "screen": {
            "dataset": {
                "role": "i1_screen_v2",
                "group_ids": group_ids,
                "looks": looks,
                "scene_bank_sha256": scene_hash,
                "scene_manifest_sha256": scene_manifest_hash,
                "noise_replicates": normalized_noise,
            },
            "evaluation_rule": "每个 SwinIR seed 均在全部三个固定噪声 bank 上评价；对 group/seed/noise 三个维度分别保留结果。",
        },
        "cohort_protocol_sha256": cohort_hash,
        "source_sha256": sources,
        "session_access_disclosure": dict(session_access_disclosure or {}),
        "claims_boundary": "该 Screen cohort 已用于 I1/I2/I3/N4/I4/I5 描述性分析；SwinIR 为事后补充，5,000 updates 不等同于训练充分。即便 Screen 指标较高也不能证明优于充分训练 EDSR 或满足候选晋级门槛。Final 保持封存。",
        "selection_or_model_choice": True,
        "final_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    return protocol


def build_swinir_training_config(
    *,
    seed: int,
    name: str,
    protocol_path: str,
    protocol_sha256: str,
    updates: int = 5000,
    purpose: str = "i5_swinir_descriptive_screen",
) -> dict[str, Any]:
    if int(seed) < 0 or isinstance(updates, bool) or int(updates) < 1:
        raise ValueError("seed 与 updates 必须为非负/正整数")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("run name 只能包含英文字母、数字、下划线和连字符")
    protocol_hash = _validate_sha(protocol_sha256, "protocol hash")
    if not str(protocol_path).startswith("protocols/mmcanet_phase_i/"):
        raise ValueError("protocol_path 必须指向仓库内冻结协议")
    return {
        "name": name,
        "purpose": purpose,
        "protocol_path": protocol_path,
        "protocol_sha256": protocol_hash,
        "run_root": "experiments/phase_i_structure_speckle_20261202_run02",
        "data_root": "experiments/phase_i_structure_speckle_20261202_run02/data",
        "data_files": {
            "train_scenes": "train_v2_scenes.npy",
            "train_fixed_noise": "train_v2_fixed_speckle.npy",
            "selection_scenes": "selection_v2_scenes.npy",
            "selection_fixed_noise": "selection_v2_fixed_speckle.npy",
        },
        "train_role": "i1_train_v2",
        "train_count": 8192,
        "model_name": "swinir",
        "embed_dim": 32,
        "conditioned": False,
        "channels": 32,
        "blocks": 8,
        "multiscale": True,
        "dual_branch": True,
        "loss_name": "pixel",
        "loss_weights": {},
        "look_levels": [1, 2, 4, 8],
        "online_noise": True,
        "seed": int(seed),
        "updates": int(updates),
        "batch_size": 8,
        "learning_rate": 0.0003,
        "warmup_updates": min(500, int(updates)),
        "schedule_horizon_updates": int(updates),
        "selection_every": max(1, min(500, int(updates))),
        "amp": True,
        "amp_initial_scale": 32768,
        "amp_growth_interval": max(2000, int(updates)),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }


def freeze_repository_protocol() -> dict[str, Any]:
    if PROTOCOL_PATH.exists():
        raise FileExistsError(PROTOCOL_PATH)
    cohort_protocol_path = REPO / "protocols/mmcanet_phase_i/phase_i_i5_cohort_generation_v1.json"
    cohort_protocol = verify_frozen_protocol(cohort_protocol_path)
    scene_path = I5_COHORT_ROOT / "i1_screen_v2/i1_screen_v2_scenes.npy"
    scene_manifest_path = Path(str(scene_path) + ".manifest.json")
    noise_replicates: dict[int, dict[str, str]] = {}
    for replicate in (1, 2, 3):
        noise_path = I5_COHORT_ROOT / f"i1_screen_v2/i1_screen_v2_noise_rep{replicate:02d}.npy"
        noise_manifest_path = Path(str(noise_path) + ".manifest.json")
        noise_manifest = json.loads(noise_manifest_path.read_text(encoding="utf-8"))
        noise_replicates[replicate] = {
            "noise_bank_sha256": sha256_file(noise_path),
            "noise_manifest_sha256": sha256_file(noise_manifest_path),
        }
        if noise_manifest.get("bank_sha256") != noise_replicates[replicate]["noise_bank_sha256"]:
            raise ValueError(f"Screen noise replicate {replicate} manifest hash mismatch")
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    if scene_manifest.get("bank_sha256") != sha256_file(scene_path):
        raise ValueError("Screen scene manifest bank hash mismatch")
    train_manifest = DATA_ROOT / "train_v2_scenes.npy.manifest.json"
    fixed_train_manifest = DATA_ROOT / "train_v2_fixed_speckle.npy.manifest.json"
    selection_manifest = DATA_ROOT / "selection_v2_scenes.npy.manifest.json"
    selection_noise_manifest = DATA_ROOT / "selection_v2_fixed_speckle.npy.manifest.json"
    for path in (train_manifest, fixed_train_manifest, selection_manifest, selection_noise_manifest):
        if not path.exists():
            raise FileNotFoundError(path)
    disclosure_path = RUN_ROOT / "phase_i_session_access_disclosure_20261203.json"
    training_data = {
        "train_scene_manifest": sha256_file(train_manifest),
        "train_fixed_noise_manifest": sha256_file(fixed_train_manifest),
        "selection_scene_manifest": sha256_file(selection_manifest),
        "selection_fixed_noise_manifest": sha256_file(selection_noise_manifest),
    }
    dataset = {
        "role": "i1_screen_v2",
        "group_ids": [int(record["group_id"]) for record in scene_manifest["records"]],
        "looks": list(LOOKS),
        "scene_bank_sha256": sha256_file(scene_path),
        "scene_manifest_sha256": sha256_file(scene_manifest_path),
        "noise_replicates": noise_replicates,
    }
    source_sha256 = {path.name: sha256_file(path) for path in SOURCE_FILES}
    protocol = build_swinir_screen_protocol(
        protocol_id="phase_i_i5_swinir_screen_v1",
        dataset=dataset,
        training_seeds=SEEDS,
        training_updates=5000,
        source_sha256=source_sha256,
        training_data=training_data,
        cohort_protocol_sha256=cohort_protocol["protocol_sha256"],
        session_access_disclosure={
            "path": disclosure_path.relative_to(REPO).as_posix(),
            "sha256": sha256_file(disclosure_path),
            "phase_h_values_used_for_phase_i_selection": False,
        },
    )
    frozen = write_frozen_protocol(PROTOCOL_PATH, protocol)
    CONFIG_ROOT.mkdir(parents=True, exist_ok=False)
    for seed in SEEDS:
        config = build_swinir_training_config(
            seed=seed,
            name=f"i5_swinir_screen_seed{seed}_5000",
            protocol_path=PROTOCOL_PATH.relative_to(REPO).as_posix(),
            protocol_sha256=frozen["protocol_sha256"],
        )
        config_path = CONFIG_ROOT / f"seed{seed}.json"
        with config_path.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
    return frozen


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze",))
    arguments = parser.parse_args()
    if arguments.command == "freeze":
        print(json.dumps(freeze_repository_protocol(), ensure_ascii=False, sort_keys=True, indent=2))
