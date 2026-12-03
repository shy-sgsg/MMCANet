"""Freeze and create disjoint Phase I Screen/Final cohorts with shared noise draws."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES, SEED_NAMESPACE, derive_seed, group_role, sample_gamma_noise, stratified_generator_modes, write_scene_bank
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file, verify_frozen_protocol, write_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
PROTOCOL = REPO / "protocols/mmcanet_phase_i/phase_i_i5_cohort_generation_v1.json"
DATA_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02/data/phase_i_i5_cohorts_v1"
LOOKS = (1, 2, 3, 4, 6, 8)
REPLICATES = (1, 2, 3)
ROLES = ("i1_screen_v2", "i1_final_v2")


def _sha_array(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze() -> dict[str, Any]:
    if PROTOCOL.exists():
        raise FileExistsError(PROTOCOL)
    role_ids = {}
    for role in ROLES:
        start, stop = PHASE_I_GROUP_RANGES[role]
        role_ids[role] = list(range(start, stop))
        if len(role_ids[role]) != 512 or any(group_role(group_id) != role for group_id in role_ids[role]):
            raise ValueError(f"role count/range mismatch for {role}")
    if set(role_ids[ROLES[0]]) & set(role_ids[ROLES[1]]):
        raise ValueError("Screen and Final group IDs overlap")
    protocol = {
        "schema_version": 1,
        "protocol_id": "phase_i_i5_cohort_generation_v1",
        "phase": "I5",
        "status": "FROZEN_BEFORE_COHORT_MATERIALIZATION",
        "objective": "建立互斥的 512 组 Screen 与 512 组 Final synthetic cohort，并为每组固定 3 次 Gamma 噪声 realization。",
        "generator_version": "phase_i_global_domain_six_scene_v1",
        "image_size_hr": [128, 128],
        "scale": 2,
        "looks": list(LOOKS),
        "noise_replicates": list(REPLICATES),
        "noise_model": "Gamma(shape=L, scale=1/L)，每个方法共享相同 scene、look 和 replicate 输入。",
        "group_ids_by_role": role_ids,
        "generator_mode_rule": "phase_i_data.stratified_generator_modes; all six scene types and both generator modes balanced by source group.",
        "noise_seed_rule": f"{SEED_NAMESPACE}:phase_i_i5:{role}:group={{{{group_id}}}}:L={{{{look}}}}:rep={{{{replicate}}}}",
        "data_root": DATA_ROOT.relative_to(REPO).as_posix(),
        "final_access_rule": "Final 仅在 Screen 候选、权重、评价矩阵和成功规则冻结后开启；生成哈希不等于评价访问。",
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
        "source_sha256": {
            "phase_i_data.py": sha256_file(REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_data.py"),
            "phase_i_governance.py": sha256_file(REPO / "experiments/phase_i_structure_speckle_20261202_code/phase_i_governance.py"),
            "phase_i_i5_cohorts.py": sha256_file(Path(__file__)),
        },
    }
    write_frozen_protocol(PROTOCOL, protocol)
    return verify_frozen_protocol(PROTOCOL)


def _write_noise_bank(role: str, group_ids: list[int], *, size: int = 128) -> list[dict[str, Any]]:
    destination_root = DATA_ROOT / role
    destination_root.mkdir(parents=True, exist_ok=True)
    manifests = []
    lr_size = size // 2
    for replicate in REPLICATES:
        path = destination_root / f"{role}_noise_rep{replicate:02d}.npy"
        manifest_path = Path(str(path) + ".manifest.json")
        if path.exists() or manifest_path.exists():
            raise FileExistsError(path)
        bank = __import__("numpy").lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(group_ids), len(LOOKS), 1, lr_size, lr_size))
        records = []
        for row, group_id in enumerate(group_ids):
            for look_index, look in enumerate(LOOKS):
                key = f"{SEED_NAMESPACE}:phase_i_i5:{role}:group={group_id}:L={look}:rep={replicate}"
                seed = derive_seed(key)
                values = sample_gamma_noise((lr_size, lr_size), looks=look, seed=seed)
                bank[row, look_index, 0] = values
                records.append({"group_id": group_id, "looks": look, "replicate": replicate, "noise_seed": seed})
        bank.flush()
        del bank
        manifest = {
            "schema_version": 1,
            "role": role,
            "replicate": replicate,
            "group_ids": group_ids,
            "looks_levels": list(LOOKS),
            "shape": [len(group_ids), len(LOOKS), 1, lr_size, lr_size],
            "noise_model": "Gamma(shape=L, scale=1/L)",
            "records": records,
            "bank_path": path.relative_to(REPO).as_posix(),
            "bank_sha256": _sha_array(path),
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
        }
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
        manifests.append({"bank_path": path.relative_to(REPO).as_posix(), "bank_sha256": manifest["bank_sha256"], "manifest_path": manifest_path.relative_to(REPO).as_posix(), "manifest_sha256": sha256_file(manifest_path)})
    return manifests


def materialize() -> dict[str, Any]:
    protocol = verify_frozen_protocol(PROTOCOL)
    if protocol["source_sha256"].get("phase_i_i5_cohorts.py") != sha256_file(Path(__file__)):
        raise ValueError("I5 cohort source hash differs from frozen protocol")
    if DATA_ROOT.exists():
        raise FileExistsError(DATA_ROOT)
    DATA_ROOT.mkdir(parents=True)
    result: dict[str, Any] = {"protocol": PROTOCOL.relative_to(REPO).as_posix(), "protocol_sha256": protocol["protocol_sha256"], "roles": {}, "test_set_accessed": False, "test_set_used": False}
    for role in ROLES:
        ids = [int(value) for value in protocol["group_ids_by_role"][role]]
        modes = stratified_generator_modes(ids)
        scene_path = DATA_ROOT / role / f"{role}_scenes.npy"
        scene_manifest = write_scene_bank(scene_path, ids, generator_modes=modes)
        scene_manifest_path = Path(str(scene_path) + ".manifest.json")
        noise_manifests = _write_noise_bank(role, ids)
        result["roles"][role] = {
            "group_count": len(ids),
            "scene_type_counts": dict(Counter(record["scene_type"] for record in scene_manifest["records"])),
            "generator_mode_counts": dict(Counter(record["generator_mode"] for record in scene_manifest["records"])),
            "scene_bank": scene_path.relative_to(REPO).as_posix(),
            "scene_bank_sha256": sha256_file(scene_path),
            "scene_manifest": scene_manifest_path.relative_to(REPO).as_posix(),
            "scene_manifest_sha256": sha256_file(scene_manifest_path),
            "noise_replicates": noise_manifests,
        }
    if set(protocol["group_ids_by_role"][ROLES[0]]) & set(protocol["group_ids_by_role"][ROLES[1]]):
        raise RuntimeError("Screen/Final group overlap detected")
    with (DATA_ROOT / "cohort_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    result["cohort_manifest_sha256"] = sha256_file(DATA_ROOT / "cohort_manifest.json")
    return result


if __name__ == "__main__":
    frozen = freeze() if not PROTOCOL.exists() else verify_frozen_protocol(PROTOCOL)
    if DATA_ROOT.exists():
        raise FileExistsError(DATA_ROOT)
    print(json.dumps({"frozen_protocol": PROTOCOL.relative_to(REPO).as_posix(), "protocol_sha256": frozen["protocol_sha256"], "materialized": materialize()}, ensure_ascii=False))
