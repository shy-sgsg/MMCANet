"""冻结 I5 的 SwinIR 补充 Screen，并生成可复现训练配置。"""
from __future__ import annotations

import copy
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


def build_swinir_evaluation_protocol(
    *,
    template: Mapping[str, Any],
    model_id: str,
    run_dir: str,
    seed: int,
    noise_replicate: int,
    output_root: str,
    source_sha256: Mapping[str, str],
    training_evidence: Mapping[str, str],
    protocol_version: int = 2,
) -> dict[str, Any]:
    """由已冻结 D3 Screen 输入模板生成单 seed、单 noise-bank 评价协议。"""
    if noise_replicate not in (1, 2, 3):
        raise ValueError("noise replicate 只能是 1、2、3")
    if int(seed) < 0 or not model_id.startswith(f"SwinIR_seed{int(seed)}"):
        raise ValueError("model_id 必须绑定指定 SwinIR seed")
    dataset = template.get("dataset")
    if not isinstance(dataset, Mapping) or dataset.get("role") != "i1_screen_v2":
        raise ValueError("SwinIR 评价只允许使用已消费的 i1_screen_v2 Screen")
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    if [int(value) for value in dataset.get("group_ids", [])] != list(range(start, stop)):
        raise ValueError("SwinIR 评价必须完整覆盖冻结的 512 个 Screen group")
    if [int(value) for value in dataset.get("looks", [])] != list(LOOKS):
        raise ValueError("SwinIR 评价必须覆盖冻结的全部 look")
    if int(template.get("screen_noise_replicate", -1)) != noise_replicate:
        raise ValueError("评价模板噪声重复号与所选固定 bank 不一致")
    if template.get("test_set_accessed") is not False or template.get("test_set_used") is not False:
        raise ValueError("评价模板必须明确声明未访问/未使用 test")
    for key in (
        "historical_confirmation_payload_accessed",
        "historical_confirmation_payload_used",
        "historical_phase_g_or_h_evaluation_payload_accessed",
        "historical_phase_g_or_h_evaluation_payload_used",
    ):
        if template.get(key) is not False:
            raise ValueError(f"评价模板必须显式声明 {key}=false")
    for key in ("scene_bank_sha256", "scene_manifest_sha256", "noise_bank_sha256", "noise_manifest_sha256"):
        _validate_sha(dataset.get(key), key)
    sources = {str(name): _validate_sha(value, f"source {name}") for name, value in source_sha256.items()}
    if not sources:
        raise ValueError("必须冻结评价源文件 hash")
    evidence_keys = (
        "training_manifest_sha256",
        "effective_config_sha256",
        "runtime_sha256",
        "checkpoint_sha256",
        "training_protocol_sha256",
    )
    evidence = {key: _validate_sha(training_evidence.get(key), key) for key in evidence_keys}
    for name, value in (("run_dir", run_dir), ("output_root", output_root)):
        path = Path(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"{name} 必须是仓库内相对路径")
    if not run_dir.startswith("experiments/phase_i_structure_speckle_20261202_run02/runs/"):
        raise ValueError("run_dir 必须指向 Phase I SwinIR run")
    if not output_root.startswith("experiments/phase_i_structure_speckle_20261202_run02/runs/"):
        raise ValueError("output_root 必须位于 Phase I 独立 runs namespace")

    protocol = copy.deepcopy(dict(template))
    protocol.pop("protocol_sha256", None)
    protocol.update({
        "protocol_id": f"phase_i_i5_swinir_screen_seed{int(seed)}_rep{noise_replicate:02d}_v{int(protocol_version)}",
        "phase": "I5-SWINIR-SCREEN",
        "status": "FROZEN_BEFORE_SCREEN_EVALUATION",
        "objective": "以冻结的 Screen scene/noise bank 评价一个 5,000-update SwinIR seed；结果仅作描述性基线筛选。",
        "models": [{
            "model_id": model_id,
            "model_name": "swinir",
            "run_dir": run_dir,
            "condition_modes": ["not_applicable"],
            **evidence,
        }],
        "output_root": output_root,
        "source_sha256": sources,
        "selection_or_model_choice": True,
        "claims_boundary": "该 Screen 数据已参与前序描述性研究；SwinIR 训练仅 5,000 updates，不能作为训练充分或独立候选晋级结论。",
        "final_payload_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "screen_noise_replicate": noise_replicate,
        "training_seed": int(seed),
    })
    return protocol


def freeze_swinir_evaluation_protocols() -> list[dict[str, Any]]:
    """为 3 个训练 seed × 3 个固定 noise bank 冻结 9 份 Screen protocol。"""
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import SOURCE_PATHS

    evaluator_sources = {path.name: sha256_file(path) for path in SOURCE_PATHS}
    frozen_protocols: list[dict[str, Any]] = []
    for seed in SEEDS:
        run_name = f"i5_swinir_screen_seed{seed}_5000"
        run_dir = RUN_ROOT / "runs" / run_name
        for required in ("best.pt", "runtime.json", "manifest.json", "config.json"):
            if not (run_dir / required).is_file():
                raise FileNotFoundError(run_dir / required)
        training_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        if training_manifest.get("protocol_sha256") != verify_frozen_protocol(PROTOCOL_PATH)["protocol_sha256"]:
            raise ValueError(f"{run_name} 训练 manifest protocol hash 不一致")
        if config.get("seed") != seed or config.get("model_name") != "swinir" or config.get("updates") != 5000:
            raise ValueError(f"{run_name} 训练配置与冻结 seed/update 不一致")
        for replicate in (1, 2, 3):
            template_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_edsr40k_screen_addendum_rep{replicate:02d}_v2.json"
            template = verify_frozen_protocol(template_path)
            output_root = f"experiments/phase_i_structure_speckle_20261202_run02/runs/i5_swinir_eval_seed{seed}_rep{replicate:02d}_v3"
            protocol = build_swinir_evaluation_protocol(
                template=template,
                model_id=f"SwinIR_seed{seed}",
                run_dir=f"experiments/phase_i_structure_speckle_20261202_run02/runs/{run_name}",
                seed=seed,
                noise_replicate=replicate,
                output_root=output_root,
                source_sha256=evaluator_sources,
                training_evidence={
                    "training_manifest_sha256": sha256_file(run_dir / "manifest.json"),
                    "effective_config_sha256": sha256_file(run_dir / "config.json"),
                    "runtime_sha256": sha256_file(run_dir / "runtime.json"),
                    "checkpoint_sha256": sha256_file(run_dir / "best.pt"),
                    "training_protocol_sha256": str(training_manifest["protocol_sha256"]),
                },
                protocol_version=3,
            )
            protocol_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_swinir_screen_seed{seed}_rep{replicate:02d}_v3.json"
            if protocol_path.exists():
                frozen = verify_frozen_protocol(protocol_path)
                if frozen.get("output_root") != output_root or frozen.get("training_seed") != seed or frozen.get("screen_noise_replicate") != replicate:
                    raise FileExistsError(f"existing SwinIR evaluation protocol differs: {protocol_path}")
            else:
                write_frozen_protocol(protocol_path, protocol)
                frozen = verify_frozen_protocol(protocol_path)
            frozen_protocols.append(frozen)
    return frozen_protocols


def freeze_repository_protocol() -> dict[str, Any]:
    if PROTOCOL_PATH.exists():
        frozen = verify_frozen_protocol(PROTOCOL_PATH)
        snapshot = RUN_ROOT / "evidence/i5_swinir_protocol_builder_v1.py"
        expected_source = frozen.get("source_sha256", {}).get("phase_i_i5_swinir.py")
        if not snapshot.exists() or sha256_file(snapshot) != expected_source:
            raise ValueError("已冻结的 SwinIR protocol 缺少匹配的 builder 源码快照")
    else:
        frozen = None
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
    if frozen is None:
        write_frozen_protocol(PROTOCOL_PATH, protocol)
        frozen = verify_frozen_protocol(PROTOCOL_PATH)
    else:
        frozen_core = {key: value for key, value in frozen.items() if key not in {"protocol_sha256", "source_sha256"}}
        current_core = {key: value for key, value in protocol.items() if key != "source_sha256"}
        if frozen_core != current_core:
            raise ValueError("已存在的 SwinIR protocol 与当前冻结输入不一致")
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        config = build_swinir_training_config(
            seed=seed,
            name=f"i5_swinir_screen_seed{seed}_5000",
            protocol_path=PROTOCOL_PATH.relative_to(REPO).as_posix(),
            protocol_sha256=frozen["protocol_sha256"],
        )
        config_path = CONFIG_ROOT / f"seed{seed}.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise FileExistsError(f"现存配置与冻结协议不一致：{config_path}")
        else:
            with config_path.open("x", encoding="utf-8") as stream:
                json.dump(config, stream, ensure_ascii=False, sort_keys=True, indent=2)
                stream.write("\n")
    return frozen


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "freeze-evals"))
    arguments = parser.parse_args()
    if arguments.command == "freeze":
        print(json.dumps(freeze_repository_protocol(), ensure_ascii=False, sort_keys=True, indent=2))
    elif arguments.command == "freeze-evals":
        frozen = freeze_swinir_evaluation_protocols()
        print(json.dumps({"count": len(frozen), "protocol_ids": [item["protocol_id"] for item in frozen]}, ensure_ascii=False, sort_keys=True, indent=2))
