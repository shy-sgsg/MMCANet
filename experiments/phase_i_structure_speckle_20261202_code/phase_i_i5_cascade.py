"""冻结并运行 I5 学习级联 Screen。"""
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
PROTOCOL_PATH = REPO / "protocols/mmcanet_phase_i/phase_i_i5_cascade_screen_v1.json"
CONFIG_ROOT = REPO / "configs/phase_i/i5_cascade_screen_v1"
COHORT_ROOT = RUN_ROOT / "data/phase_i_i5_cohorts_v1"
SEEDS = (202612201, 202612202, 202612203)
MODELS = ("cascade_dn_sr", "cascade_sr_dn")
LOOKS = (1, 2, 3, 4, 6, 8)


def _sha(value: Any, label: str) -> str:
    result = str(value)
    if not re.fullmatch(r"[0-9a-f]{64}", result):
        raise ValueError(f"{label} 必须是小写 SHA-256")
    return result


def _dataset(dataset: Mapping[str, Any]) -> dict[str, Any]:
    if dataset.get("role") != "i1_screen_v2":
        raise ValueError("I5 级联只允许使用已消费的 i1_screen_v2")
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    group_ids = [int(value) for value in dataset.get("group_ids", [])]
    if group_ids != list(range(start, stop)):
        raise ValueError("I5 级联 Screen 必须完整、按冻结顺序覆盖 512 个 group")
    looks = [int(value) for value in dataset.get("looks", [])]
    if looks != list(LOOKS):
        raise ValueError("I5 级联 Screen 必须覆盖冻结的六个 look")
    raw_replicates = dataset.get("noise_replicates")
    if not isinstance(raw_replicates, Mapping):
        raise ValueError("I5 级联必须绑定三份固定噪声 realization")
    replicates: dict[str, dict[str, str]] = {}
    for rep in (1, 2, 3):
        record = raw_replicates.get(rep, raw_replicates.get(str(rep)))
        if not isinstance(record, Mapping):
            raise ValueError("I5 级联必须绑定三份固定噪声 realization")
        replicates[str(rep)] = {
            "noise_bank_sha256": _sha(record.get("noise_bank_sha256"), "noise bank hash"),
            "noise_manifest_sha256": _sha(record.get("noise_manifest_sha256"), "noise manifest hash"),
        }
    if len({item["noise_bank_sha256"] for item in replicates.values()}) != 3:
        raise ValueError("三份固定噪声 bank 必须互不相同")
    return {
        "role": "i1_screen_v2",
        "group_ids": group_ids,
        "looks": looks,
        "scene_bank_sha256": _sha(dataset.get("scene_bank_sha256"), "scene bank hash"),
        "scene_manifest_sha256": _sha(dataset.get("scene_manifest_sha256"), "scene manifest hash"),
        "noise_replicates": replicates,
    }


def build_cascade_screen_protocol(
    *,
    dataset: Mapping[str, Any],
    training_seeds: Sequence[int],
    training_data_sha256: Mapping[str, str],
    source_sha256: Mapping[str, str],
) -> dict[str, Any]:
    frozen_dataset = _dataset(dataset)
    seeds = [int(seed) for seed in training_seeds]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(seed < 0 for seed in seeds):
        raise ValueError("I5 级联 Screen 必须预先固定三个不同训练 seed")
    if not training_data_sha256:
        raise ValueError("必须绑定训练与 Selection 数据清单")
    train_hashes = {str(name): _sha(value, f"training data {name}") for name, value in training_data_sha256.items()}
    if not source_sha256:
        raise ValueError("必须绑定模型、训练、评价和协议 builder 源文件")
    sources = {str(name): _sha(value, f"source {name}") for name, value in source_sha256.items()}
    return {
        "schema_version": 1,
        "protocol_id": "phase_i_i5_cascade_screen_v1",
        "phase": "I5-CASCADE-SCREEN",
        "status": "FROZEN_BEFORE_CASCADE_TRAINING",
        "objective": "比较去斑→超分与超分→去斑的端到端学习级联，作为 I5 强基线筛选；结果仅具 Screen 描述性。",
        "models": list(MODELS),
        "model_definition": {
            "denoiser": "Phase I EDSR scale=1, num_feat=32, num_blocks=8",
            "super_resolver": "Phase I EDSR scale=2, num_feat=32, num_blocks=8",
            "cascade_dn_sr": "DenoiseThenSR(denoiser, super_resolver)",
            "cascade_sr_dn": "SRThenDenoise(super_resolver, denoiser)",
            "training": "从头联合优化完整级联；不冻结阶段，不使用外部预训练权重。",
        },
        "training": {
            "train_role": "i1_train_v2",
            "train_count": 8192,
            "train_data_sha256": train_hashes,
            "seeds": seeds,
            "updates": 5000,
            "batch_size": 8,
            "optimizer": "Adam",
            "learning_rate": 0.0003,
            "warmup_updates": 500,
            "schedule": "cosine",
            "schedule_horizon_updates": 5000,
            "loss": "pixel L1",
            "online_noise": True,
            "look_levels": [1, 2, 4, 8],
            "selection_every": 500,
            "checkpoint_rule": "I1 Selection 上按冻结训练 look 的平均 PSNR 选择 best；不得以 Screen 选择 epoch。",
            "amp": True,
        },
        "screen": {
            "dataset": frozen_dataset,
            "evaluation_rule": "两个方向均对每个 seed 在三个固定 noise bank 上评价；完整覆盖相同 512 group × 6 looks。",
        },
        "selection_or_model_choice": True,
        "claims_boundary": "该 Screen 已用于前序 Phase I 研究；结果只作描述性比较。单 seed 或 5,000 updates 不能证明级联已充分训练、独立泛化或候选晋级。Final 封存。",
        "source_sha256": sources,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }


def build_cascade_training_config(
    *, model_name: str, seed: int, name: str, protocol_path: str,
    protocol_sha256: str, updates: int = 5000,
) -> dict[str, Any]:
    if model_name not in MODELS:
        raise ValueError("未知 I5 cascade model_name")
    if int(seed) < 0 or isinstance(updates, bool) or int(updates) < 1:
        raise ValueError("seed 与 updates 必须是有效整数")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("run name 只能包含英文字母、数字、下划线和连字符")
    if not str(protocol_path).startswith("protocols/mmcanet_phase_i/"):
        raise ValueError("protocol_path 必须指向仓库内冻结协议")
    return {
        "name": name,
        "purpose": "i5_cascade_descriptive_screen" if int(updates) == 5000 else "i5_cascade_resource_preflight",
        "protocol_path": protocol_path,
        "protocol_sha256": _sha(protocol_sha256, "protocol hash"),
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
        "model_name": model_name,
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


def build_cascade_evaluation_protocol(
    *, template: Mapping[str, Any], model_name: str, model_id: str, seed: int,
    run_dir: str, output_root: str, source_sha256: Mapping[str, str],
    training_evidence: Mapping[str, str], noise_replicate: int,
) -> dict[str, Any]:
    if model_name not in MODELS or noise_replicate not in (1, 2, 3):
        raise ValueError("model_name 或 noise replicate 无效")
    if int(seed) < 0 or f"seed{int(seed)}" not in model_id:
        raise ValueError("model_id 必须绑定 model_name 与 seed")
    dataset = template.get("dataset")
    if not isinstance(dataset, Mapping) or dataset.get("role") != "i1_screen_v2":
        raise ValueError("评价只允许使用 i1_screen_v2")
    start, stop = PHASE_I_GROUP_RANGES["i1_screen_v2"]
    if [int(x) for x in dataset.get("group_ids", [])] != list(range(start, stop)):
        raise ValueError("评价必须完整覆盖冻结的 512 个 Screen group")
    if [int(x) for x in dataset.get("looks", [])] != list(LOOKS):
        raise ValueError("评价必须覆盖六个冻结 look")
    if int(template.get("screen_noise_replicate", -1)) != noise_replicate:
        raise ValueError("评价 protocol 与 noise replicate 不一致")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
        if template.get(flag) is not False:
            raise ValueError(f"template 必须显式记录 {flag}=false")
    sources = {str(k): _sha(v, f"source {k}") for k, v in source_sha256.items()}
    if not sources:
        raise ValueError("必须冻结 evaluator 源文件 hash")
    evidence_keys = ("training_manifest_sha256", "effective_config_sha256", "runtime_sha256", "checkpoint_sha256", "training_protocol_sha256")
    evidence = {key: _sha(training_evidence.get(key), key) for key in evidence_keys}
    for label, path in (("run_dir", run_dir), ("output_root", output_root)):
        candidate = Path(path)
        if candidate.is_absolute() or ".." in candidate.parts or not str(path).startswith("experiments/phase_i_structure_speckle_20261202_run02/runs/"):
            raise ValueError(f"{label} 必须是独立 runs 下仓库内相对路径")
    result = copy.deepcopy(dict(template))
    result.pop("protocol_sha256", None)
    result.update({
        "protocol_id": f"phase_i_i5_{model_name}_seed{int(seed)}_rep{noise_replicate:02d}_v1",
        "phase": "I5-CASCADE-SCREEN",
        "status": "FROZEN_BEFORE_SCREEN_EVALUATION",
        "objective": "固定 Screen cohort/noise bank 评价一个 I5 学习级联训练 seed；仅用于描述性比较。",
        "models": [{"model_id": model_id, "model_name": model_name, "run_dir": run_dir, "condition_modes": ["not_applicable"], **evidence}],
        "output_root": output_root,
        "source_sha256": sources,
        "training_seed": int(seed),
        "screen_noise_replicate": noise_replicate,
        "selection_or_model_choice": True,
        "claims_boundary": "Screen cohort 已重复用于 Phase I；不得作独立泛化或 Final/test 结论。",
    })
    return result


def freeze_screen_protocol() -> dict[str, Any]:
    cohort = COHORT_ROOT / "i1_screen_v2"
    scene_path = cohort / "i1_screen_v2_scenes.npy"
    scene_manifest_path = Path(str(scene_path) + ".manifest.json")
    scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
    noise_reps: dict[str, dict[str, str]] = {}
    for rep in (1, 2, 3):
        noise_path = cohort / f"i1_screen_v2_noise_rep{rep:02d}.npy"
        noise_manifest_path = Path(str(noise_path) + ".manifest.json")
        noise_reps[str(rep)] = {"noise_bank_sha256": sha256_file(noise_path), "noise_manifest_sha256": sha256_file(noise_manifest_path)}
    data = RUN_ROOT / "data"
    training_data = {
        "train_scene_manifest": sha256_file(data / "train_v2_scenes.npy.manifest.json"),
        "selection_scene_manifest": sha256_file(data / "selection_v2_scenes.npy.manifest.json"),
        "selection_fixed_noise_manifest": sha256_file(data / "selection_v2_fixed_speckle.npy.manifest.json"),
    }
    source_paths = (
        Path(__file__),
        REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_training.py",
        REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_runner.py",
        REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_models.py",
        REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py",
        REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py",
    )
    dataset = {
        "role": "i1_screen_v2",
        "group_ids": [int(record["group_id"]) for record in scene_manifest["records"]],
        "looks": list(LOOKS),
        "scene_bank_sha256": sha256_file(scene_path),
        "scene_manifest_sha256": sha256_file(scene_manifest_path),
        "noise_replicates": noise_reps,
    }
    protocol = build_cascade_screen_protocol(
        dataset=dataset,
        training_seeds=SEEDS,
        training_data_sha256=training_data,
        source_sha256={path.name: sha256_file(path) for path in source_paths},
    )
    if PROTOCOL_PATH.exists():
        frozen = verify_frozen_protocol(PROTOCOL_PATH)
        core = {key: value for key, value in frozen.items() if key != "protocol_sha256"}
        if core != protocol:
            raise ValueError("既有 I5 cascade 协议与当前输入/source hash 不一致")
    else:
        write_frozen_protocol(PROTOCOL_PATH, protocol)
        frozen = verify_frozen_protocol(PROTOCOL_PATH)
    CONFIG_ROOT.mkdir(parents=True, exist_ok=True)
    for model_name in MODELS:
        for seed in SEEDS:
            name = f"i5_{model_name}_seed{seed}_5000"
            config = build_cascade_training_config(
                model_name=model_name, seed=seed, name=name,
                protocol_path=PROTOCOL_PATH.relative_to(REPO).as_posix(),
                protocol_sha256=frozen["protocol_sha256"],
            )
            path = CONFIG_ROOT / f"{model_name}_seed{seed}.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")) != config:
                    raise FileExistsError(path)
            else:
                path.write_text(json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return frozen


def freeze_evaluation_protocols() -> list[dict[str, Any]]:
    from experiments.phase_i_structure_speckle_20261202_code.phase_i_protocol_evaluator import SOURCE_PATHS

    evaluator_sources = {path.name: sha256_file(path) for path in SOURCE_PATHS}
    frozen_protocol = verify_frozen_protocol(PROTOCOL_PATH)
    outputs: list[dict[str, Any]] = []
    for model_name in MODELS:
        for seed in SEEDS:
            run_name = f"i5_{model_name}_seed{seed}_5000"
            run_dir = RUN_ROOT / "runs" / run_name
            required = ("best.pt", "config.json", "runtime.json", "manifest.json")
            if any(not (run_dir / name).is_file() for name in required):
                raise FileNotFoundError(f"训练证据不完整：{run_dir}")
            run_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            if run_manifest.get("protocol_sha256") != frozen_protocol["protocol_sha256"]:
                raise ValueError(f"{run_name} training protocol hash mismatch")
            for rep in (1, 2, 3):
                template_path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_edsr40k_screen_addendum_rep{rep:02d}_v2.json"
                template = verify_frozen_protocol(template_path)
                output_root = f"experiments/phase_i_structure_speckle_20261202_run02/runs/i5_{model_name}_eval_seed{seed}_rep{rep:02d}_v1"
                protocol = build_cascade_evaluation_protocol(
                    template=template, model_name=model_name,
                    model_id=f"{model_name}_seed{seed}", seed=seed,
                    run_dir=f"experiments/phase_i_structure_speckle_20261202_run02/runs/{run_name}",
                    output_root=output_root, source_sha256=evaluator_sources,
                    training_evidence={
                        "training_manifest_sha256": sha256_file(run_dir / "manifest.json"),
                        "effective_config_sha256": sha256_file(run_dir / "config.json"),
                        "runtime_sha256": sha256_file(run_dir / "runtime.json"),
                        "checkpoint_sha256": sha256_file(run_dir / "best.pt"),
                        "training_protocol_sha256": run_manifest["protocol_sha256"],
                    },
                    noise_replicate=rep,
                )
                path = REPO / f"protocols/mmcanet_phase_i/phase_i_i5_{model_name}_seed{seed}_rep{rep:02d}_v1.json"
                if path.exists():
                    frozen = verify_frozen_protocol(path)
                    if frozen.get("output_root") != output_root:
                        raise FileExistsError(path)
                else:
                    write_frozen_protocol(path, protocol)
                    frozen = verify_frozen_protocol(path)
                outputs.append(frozen)
    return outputs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "freeze-evals"))
    args = parser.parse_args()
    result = freeze_screen_protocol() if args.command == "freeze" else freeze_evaluation_protocols()
    print(json.dumps(result if isinstance(result, dict) else {"count": len(result), "protocol_ids": [item["protocol_id"] for item in result]}, ensure_ascii=False, sort_keys=True, indent=2))
