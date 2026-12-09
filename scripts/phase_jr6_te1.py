"""JR6 TE1 的冻结数据准备与成对训练入口。"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from experiments.phase_i_structure_speckle_20261202_code import phase_i_data


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr6_te1_independent_replication_v1r2.json"
DEFAULT_OUTPUT_ROOT = ROOT / "experiments/phase_jr_te1_replication_20261204_v1"
SOURCE_FILES = (
    "phase_i_data.py",
    "phase_i_models.py",
    "phase_i_training.py",
    "phase_i_metrics.py",
    "phase_i_governance.py",
)
SOURCE_ROOT = ROOT / "experiments/phase_i_structure_speckle_20261202_code"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_data_manifest_binding(manifest: Mapping[str, Any], expected_sha256: str) -> None:
    if manifest.get("data_manifest_sha256") != expected_sha256:
        raise ValueError("training data manifest hash does not match the current frozen input manifest")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def load_jr6_protocol(path: Path = PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    validate_jr6_protocol(protocol)
    return protocol


def validate_jr6_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("protocol_id") not in {
        "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1",
        "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1R1",
        "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1R2",
    }:
        raise ValueError("JR6 协议 ID 不匹配")
    data_contract = protocol["data_contract"]
    cohorts = data_contract["cohorts"]
    role_ids: dict[str, set[int]] = {}
    for name, cohort in cohorts.items():
        role = cohort["group_role"]
        start, stop = map(int, cohort["id_range"])
        if phase_i_data.PHASE_I_GROUP_RANGES.get(role) != (start, stop):
            raise ValueError(f"{name} 的 ID 区间与生成器登记不一致")
        if stop - start != int(cohort["count"]):
            raise ValueError(f"{name} 的组数与 ID 区间长度不一致")
        if not (start < stop):
            raise ValueError(f"{name} 的 ID 区间无效")
        role_ids[name] = set(range(start, stop))
        generator = cohort["generator_mode"]
        if generator not in {"independent", "phase_g_port"}:
            raise ValueError(f"{name} 的生成器名称无效")
    names = list(role_ids)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if role_ids[left] & role_ids[right]:
                raise ValueError(f"JR6 cohort 重叠：{left} / {right}")
    for name, cohort in cohorts.items():
        start, stop = map(int, cohort["id_range"])
        for old_name, (old_start, old_stop) in phase_i_data.PHASE_I_GROUP_RANGES.items():
            if old_name in {item["group_role"] for item in cohorts.values()}:
                continue
            if start < old_stop and old_start < stop:
                raise ValueError(f"JR6 cohort {name} 与历史角色 {old_name} 重叠")
    training = protocol["training"]
    if len(set(training["seeds"])) != 3 or training["updates"] != 40_000:
        raise ValueError("JR6 必须使用三个不同 seed 与冻结的 40,000 updates")
    if protocol["protocol_id"].endswith("V1R1"):
        if training["batch_size"] != 32 or training["amp_growth_interval"] <= training["updates"]:
            raise ValueError("JR6 v1r1 必须使用 batch32 并在训练步数内保持 AMP 初始 scale")
    if protocol["protocol_id"].endswith("V1R2"):
        if (
            training["batch_size"] != 32
            or training["amp_growth_interval"] <= training["updates"]
            or training.get("checkpoint_every_updates") != 500
            or training.get("runs_subdirectory") != "runs_v1r2"
        ):
            raise ValueError("JR6 v1r2 必须使用 batch32、500 步可恢复检查点和隔离 run 目录")
    if protocol["screening"]["evaluation_after_all_checkpoints"] is not True:
        raise ValueError("Screen 必须在六个 checkpoint 完成后才开放")
    if protocol["authorization_and_resources"]["gpu_training_authorized"] is not True:
        raise ValueError("JR6 GPU 训练尚未授权")


def group_ids_for_role(role: str) -> list[int]:
    if role not in phase_i_data.PHASE_I_GROUP_RANGES:
        raise KeyError(role)
    start, stop = phase_i_data.PHASE_I_GROUP_RANGES[role]
    return list(range(start, stop))


def _estimated_persistent_bytes(protocol: dict[str, Any]) -> int:
    contract = protocol["data_contract"]
    cohorts = contract["cohorts"]
    hr_pixels = int(np.prod(contract["hr_shape"], dtype=np.int64))
    lr_pixels = int(np.prod(contract["lr_shape"], dtype=np.int64))
    scene_bytes = sum(int(item["count"]) * hr_pixels * 4 for item in cohorts.values())
    fixed_noise_count = sum(
        int(item["count"]) for name, item in cohorts.items() if name != "train"
    )
    fixed_noise_bytes = fixed_noise_count * len(contract["looks"]) * lr_pixels * 4
    spatial_count = sum(
        int(cohorts[name]["count"])
        for name in protocol["screening"]["spatial_correlated_stress"]["screen_roles"]
    )
    spatial_bytes = spatial_count * lr_pixels * 4
    return scene_bytes + fixed_noise_bytes + spatial_bytes + 64 * 1024 * 1024


def _check_disk_budget(protocol: dict[str, Any], *, expected_bytes: int = 0) -> None:
    limits = protocol["authorization_and_resources"]
    persistent_limit = int(limits["persistent_added_bytes_limit"])
    minimum_free = int(limits["minimum_free_disk_bytes"])
    if expected_bytes > persistent_limit:
        raise RuntimeError("JR6 预计新增持久化产物超过冻结上限")
    available = shutil.disk_usage(ROOT).free
    if available - expected_bytes < minimum_free:
        raise RuntimeError("JR6 运行后无法保留冻结的最小磁盘余量")


def _run_attempt_directories(runs_root: Path, variant: str, seed: int) -> list[Path]:
    base = runs_root / f"{variant}_seed_{seed}"
    attempts = sorted(runs_root.glob(f"{variant}_seed_{seed}_attempt_*"))
    return ([base] if base.exists() else []) + attempts


def _next_run_directory(runs_root: Path, variant: str, seed: int) -> Path:
    attempts = _run_attempt_directories(runs_root, variant, seed)
    if not attempts:
        return runs_root / f"{variant}_seed_{seed}"
    index = 2
    while True:
        candidate = runs_root / f"{variant}_seed_{seed}_attempt_{index:02d}"
        if not candidate.exists():
            return candidate
        index += 1


def _validate_completed_run(
    run_dir: Path,
    protocol: dict[str, Any],
    *,
    variant: str,
    seed: int,
    data_manifest_sha256: str,
) -> Path:
    checkpoint_path = run_dir / "best.pt"
    config_path = run_dir / "config.json"
    runtime_path = run_dir / "runtime.json"
    manifest_path = run_dir / "jr6_manifest.json"
    if not all(path.is_file() for path in (checkpoint_path, config_path, runtime_path, manifest_path)):
        raise RuntimeError(f"训练 run 不完整：{run_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loss = protocol["training"]["losses"][variant]
    loss_name = "pixel" if variant == "M0" else "pixel_edge"
    if config.get("seed") != seed or config.get("updates") != protocol["training"]["updates"]:
        raise ValueError(f"训练配置不匹配：{variant} seed {seed}")
    expected_fields = {
        "batch_size": int(protocol["training"]["batch_size"]),
        "learning_rate": float(protocol["training"]["learning_rate"]),
        "model_name": str(protocol["training"]["model"]),
        "look_levels": list(protocol["data_contract"]["looks"]),
        "online_noise": bool(protocol["training"]["online_noise"]),
        "conditioned": bool(protocol["training"]["conditioned"]),
        "channels": int(protocol["training"]["channels"]),
        "blocks": int(protocol["training"]["blocks"]),
        "multiscale": bool(protocol["training"]["multiscale"]),
        "dual_branch": bool(protocol["training"]["dual_branch"]),
        "embed_dim": int(protocol["training"]["embed_dim"]),
        "selection_every": int(protocol["training"]["selection_every"]),
        "amp": bool(protocol["training"]["amp"]),
        "amp_initial_scale": float(protocol["training"]["amp_initial_scale"]),
        "amp_growth_interval": int(protocol["training"]["amp_growth_interval"]),
        "warmup_updates": int(protocol["training"]["warmup_updates"]),
        "schedule_horizon_updates": int(protocol["training"]["schedule_horizon_updates"]),
    }
    if protocol["protocol_id"].endswith("V1R2"):
        expected_fields["checkpoint_every_updates"] = int(protocol["training"]["checkpoint_every_updates"])
    for key, expected in expected_fields.items():
        if config.get(key) != expected:
            raise ValueError(f"训练配置字段 {key} 与协议不匹配：{variant} seed {seed}")
    if config.get("loss_name") != loss_name:
        raise ValueError(f"损失配置不匹配：{variant} seed {seed}")
    actual_weights = config.get("loss_weights", {})
    for component in ("pixel", "edge"):
        if float(actual_weights.get(component, 0.0)) != float(loss["weights"].get(component, 0.0)):
            raise ValueError(f"损失权重不匹配：{variant} seed {seed} {component}")
    checkpoint_sha = _sha256_file(checkpoint_path)
    config_sha = _sha256_file(config_path)
    expected_training_source_sha = (
        _sha256_file(ROOT / protocol["training"]["source_code"])
        if protocol["protocol_id"].endswith("V1R2")
        else None
    )
    if (
        runtime.get("updates") != protocol["training"]["updates"]
        or runtime.get("checkpoint_sha256") != checkpoint_sha
        or manifest.get("protocol_id") != protocol["protocol_id"]
        or manifest.get("protocol_sha256") != _sha256_file(PROTOCOL_PATH)
        or manifest.get("seed") != seed
        or manifest.get("variant") != variant
        or manifest.get("loss_name") != loss_name
        or manifest.get("updates") != protocol["training"]["updates"]
        or runtime.get("parameters", {}).get("total") != protocol["training"]["parameters_expected"]
        or manifest.get("checkpoint_sha256") != checkpoint_sha
        or manifest.get("config_sha256") != config_sha
        or (
            expected_training_source_sha is not None
            and manifest.get("jr6_training_source_sha256") != expected_training_source_sha
        )
    ):
        raise ValueError(f"训练产物哈希或身份不匹配：{variant} seed {seed}")
    require_data_manifest_binding(manifest, data_manifest_sha256)
    return checkpoint_path


def spatial_correlated_gamma_noise(
    *, count: int, size: int, looks: int, seed: int, sigma: float
) -> np.ndarray:
    """按复高斯 looks 与单位方差频域平滑生成空间相关 Gamma 强度噪声。"""
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in (count, size, looks)):
        raise ValueError("count、size、looks 必须为正整数")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma 必须是非负有限数")
    rng = np.random.default_rng(int(seed))
    if sigma == 0:
        return rng.gamma(shape=looks, scale=1.0 / looks, size=(count, size, size)).astype(np.float32)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    filt = np.exp(-2.0 * np.pi**2 * sigma**2 * (fy**2 + fx**2))
    norm = float(np.sqrt(np.mean(filt**2)))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("空间滤波归一化常数无效")
    power = np.zeros((count, size, size), dtype=np.float32)
    for _ in range(looks):
        real = rng.standard_normal((count, size, size), dtype=np.float32)
        imag = rng.standard_normal((count, size, size), dtype=np.float32)
        look = ((real + 1j * imag) * np.float32(1.0 / np.sqrt(2.0))).astype(np.complex64)
        look = np.fft.ifft2(np.fft.fft2(look, axes=(-2, -1)) * filt, axes=(-2, -1)) / norm
        power += (look.real**2 + look.imag**2).astype(np.float32)
    return power / np.float32(looks)


def _write_spatial_noise_bank(path: Path, *, role: str, cohort: dict[str, Any], stress: dict[str, Any]) -> dict[str, Any]:
    if path.exists():
        raise FileExistsError(path)
    seed = phase_i_data.derive_seed(f"jr6-spatial-stress-v1:{role}:L={stress['looks'][0]}")
    ids = group_ids_for_role(cohort["group_role"])
    lr_size = int(load_jr6_protocol()["data_contract"]["lr_shape"][-1])
    values = spatial_correlated_gamma_noise(
        count=len(ids),
        size=lr_size,
        looks=int(stress["looks"][0]),
        seed=seed,
        sigma=float(stress["sigma_lr_pixels"]),
    )
    np.save(path, values, allow_pickle=False)
    return {
        "role": role,
        "group_ids": [ids[0], ids[-1]],
        "count": len(ids),
        "looks": int(stress["looks"][0]),
        "sigma_lr_pixels": float(stress["sigma_lr_pixels"]),
        "noise_seed": int(seed),
        "path": str(path.relative_to(path.parents[1])),
        "sha256": _sha256_file(path),
        "bytes": path.stat().st_size,
    }


def prepare_data(output_root: Path = DEFAULT_OUTPUT_ROOT, protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    protocol = load_jr6_protocol() if protocol is None else protocol
    validate_jr6_protocol(protocol)
    output_root = Path(output_root)
    if not output_root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JR6 产物必须保存在 JDSR 仓库目录内")
    if output_root.exists():
        raise FileExistsError(output_root)
    estimate = _estimated_persistent_bytes(protocol)
    _check_disk_budget(protocol, expected_bytes=estimate)
    before = shutil.disk_usage(ROOT).free
    output_root.mkdir(parents=True, exist_ok=False)
    data_root = output_root / "data"
    data_root.mkdir()
    artifacts: dict[str, Any] = {}
    for name, cohort in protocol["data_contract"]["cohorts"].items():
        ids = group_ids_for_role(cohort["group_role"])
        mode = cohort["generator_mode"]
        mode_map = {group_id: mode for group_id in ids}
        scene_name = f"{name}_scenes.npy"
        noise_name = f"{name}_fixed_speckle.npy"
        scene_manifest = phase_i_data.write_scene_bank(
            data_root / scene_name, ids, generator_modes=mode_map, size=int(protocol["data_contract"]["hr_shape"][-1])
        )
        entry: dict[str, Any] = {
            "group_role": cohort["group_role"],
            "count": len(ids),
            "generator_mode": mode,
            "scene_bank": scene_name,
            "scene_bank_sha256": scene_manifest["bank_sha256"],
            "scene_manifest": f"{scene_name}.manifest.json",
            "group_ids_sha256": _sha256_bytes(np.asarray(ids, dtype="<i8").tobytes()),
        }
        if name != "train":
            noise_manifest = phase_i_data.write_fixed_noise_bank(
                data_root / noise_name,
                ids,
                looks_levels=protocol["data_contract"]["looks"],
                size=int(protocol["data_contract"]["hr_shape"][-1]),
            )
            entry.update({
                "fixed_noise_bank": noise_name,
                "fixed_noise_sha256": noise_manifest["bank_sha256"],
                "fixed_noise_manifest": f"{noise_name}.manifest.json",
            })
        artifacts[name] = entry
    stress = protocol["screening"]["spatial_correlated_stress"]
    spatial_entries = {}
    for role in stress["screen_roles"]:
        cohort = protocol["data_contract"]["cohorts"][role]
        name = f"{role}_correlated_L{stress['looks'][0]}.npy"
        spatial_entries[role] = _write_spatial_noise_bank(data_root / name, role=role, cohort=cohort, stress=stress)
    file_records = {}
    for path in sorted(data_root.rglob("*")):
        if path.is_file():
            relative = str(path.relative_to(output_root))
            file_records[relative] = {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}
    protocol_bytes = _canonical_json(protocol)
    manifest = {
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": _sha256_file(PROTOCOL_PATH),
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cohorts": artifacts,
        "spatial_correlated_noise": spatial_entries,
        "files": file_records,
        "file_manifest_sha256": _sha256_bytes(_canonical_json(file_records)),
        "protocol_canonical_sha256": _sha256_bytes(protocol_bytes),
        "bytes_written": sum(entry["bytes"] for entry in file_records.values()),
        "estimated_max_bytes": estimate,
        "disk_free_before_bytes": before,
        "disk_free_after_bytes": shutil.disk_usage(ROOT).free,
        "screen_pixels_used_for_training_or_selection": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    manifest_path = output_root / "data_manifest.json"
    data_bytes = sum(entry["bytes"] for entry in file_records.values())
    persistent_limit = int(protocol["authorization_and_resources"]["persistent_added_bytes_limit"])
    if data_bytes + 64 * 1024 * 1024 > persistent_limit:
        raise RuntimeError("JR6 合成数据实际占用超过新增持久化预算")
    if shutil.disk_usage(ROOT).free < int(protocol["authorization_and_resources"]["minimum_free_disk_bytes"]):
        raise RuntimeError("JR6 合成数据生成后低于最小磁盘余量")
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def _deferred_payload_paths(manifest: dict[str, Any], payload_roles: set[str] | None) -> set[str]:
    if payload_roles is None:
        return set()
    deferred: set[str] = set()
    for name, cohort in manifest.get("cohorts", {}).items():
        if name in payload_roles:
            continue
        for key in ("scene_bank", "fixed_noise_bank"):
            if cohort.get(key):
                deferred.add(f"data/{cohort[key]}")
    for role, entry in manifest.get("spatial_correlated_noise", {}).items():
        if role not in payload_roles and entry.get("path"):
            deferred.add(str(entry["path"]))
    return deferred


def verify_data_manifest(output_root: Path, *, payload_roles: set[str] | None = None) -> dict[str, Any]:
    output_root = Path(output_root)
    manifest_path = output_root / "data_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = load_jr6_protocol()
    amendment = protocol.get("amendment", {})
    accepted_protocols = {(protocol["protocol_id"], _sha256_file(PROTOCOL_PATH))}
    pending_amendments = [amendment]
    while pending_amendments:
        current_amendment = pending_amendments.pop()
        parent_id = current_amendment.get("parent_protocol_id")
        parent_sha = current_amendment.get("parent_protocol_sha256")
        if parent_id and parent_sha:
            accepted_protocols.add((parent_id, parent_sha))
        prior = current_amendment.get("preserved_prior_amendment")
        if isinstance(prior, dict):
            pending_amendments.append(prior)
    if (manifest.get("protocol_id"), manifest.get("protocol_sha256")) not in accepted_protocols:
        raise ValueError("JR6 数据 manifest 与当前协议及其明确父协议不匹配")
    cohorts = protocol["data_contract"]["cohorts"]
    if set(manifest.get("cohorts", {})) != set(cohorts):
        raise ValueError("JR6 数据 cohort 集合与当前训练协议不匹配")
    deferred_payload_paths = _deferred_payload_paths(manifest, payload_roles)
    for name, cohort in cohorts.items():
        entry = manifest["cohorts"][name]
        ids = group_ids_for_role(cohort["group_role"])
        if (
            entry.get("group_role") != cohort["group_role"]
            or entry.get("count") != cohort["count"]
            or entry.get("generator_mode") != cohort["generator_mode"]
            or entry.get("group_ids_sha256") != _sha256_bytes(np.asarray(ids, dtype="<i8").tobytes())
        ):
            raise ValueError(f"JR6 cohort manifest 与当前协议不匹配：{name}")
        scene_manifest_path = output_root / "data" / entry["scene_manifest"]
        scene_manifest = json.loads(scene_manifest_path.read_text(encoding="utf-8"))
        scene_ids = [int(row["group_id"]) for row in scene_manifest.get("records", [])]
        if scene_ids != ids or any(row.get("generator_mode") != cohort["generator_mode"] for row in scene_manifest["records"]):
            raise ValueError(f"JR6 scene manifest 与当前协议不匹配：{name}")
        if name != "train":
            noise_manifest = json.loads(
                (output_root / "data" / entry["fixed_noise_manifest"]).read_text(encoding="utf-8")
            )
            if noise_manifest.get("group_ids") != ids or noise_manifest.get("looks_levels") != protocol["data_contract"]["looks"]:
                raise ValueError(f"JR6 固定噪声 manifest 与当前协议不匹配：{name}")
    if set(manifest.get("spatial_correlated_noise", {})) != set(
        protocol["screening"]["spatial_correlated_stress"]["screen_roles"]
    ):
        raise ValueError("JR6 空间相关噪声 cohort 与当前协议不匹配")
    for relative, expected in manifest["files"].items():
        path = output_root / relative
        if relative in deferred_payload_paths:
            if not path.is_file() or path.stat().st_size != expected["bytes"]:
                raise ValueError(f"JR6 延后哈希的 payload 缺失或大小不匹配：{relative}")
            continue
        if not path.is_file() or path.stat().st_size != expected["bytes"] or _sha256_file(path) != expected["sha256"]:
            raise ValueError(f"JR6 输入文件与冻结 manifest 不匹配：{relative}")
    manifest["payload_sha256_verification_deferred"] = sorted(deferred_payload_paths)
    return manifest


def require_complete_training_matrix(output_root: Path, protocol: dict[str, Any]) -> dict[tuple[str, int], Path]:
    output_root = Path(output_root)
    data_manifest_path = output_root / "data_manifest.json"
    if not data_manifest_path.is_file():
        raise FileNotFoundError(f"JR6 training data manifest is missing: {data_manifest_path}")
    data_manifest_sha256 = _sha256_file(data_manifest_path)
    required: dict[tuple[str, int], Path] = {}
    runs_root = output_root / protocol["training"].get("runs_subdirectory", "runs")
    for variant, loss in protocol["training"]["losses"].items():
        for seed in protocol["training"]["seeds"]:
            run_dirs = _run_attempt_directories(runs_root, variant, int(seed))
            completed = [run_dir for run_dir in run_dirs if (run_dir / "jr6_manifest.json").is_file()]
            if not completed:
                raise RuntimeError("Screen 开启前必须完成六个训练 seed/loss checkpoint")
            valid = [
                _validate_completed_run(
                    run_dir,
                    protocol,
                    variant=variant,
                    seed=int(seed),
                    data_manifest_sha256=data_manifest_sha256,
                )
                for run_dir in completed
            ]
            if len(valid) != 1:
                raise RuntimeError(f"每个 seed/loss 必须恰有一个已封存 checkpoint：{variant} seed {seed}")
            required[(variant, int(seed))] = valid[0]
    if len(required) != 6:
        raise RuntimeError("Screen gate 要求六个已验证 checkpoint")
    return required


def _environment_record(torch: Any) -> dict[str, Any]:
    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "gpu_name": device_name,
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "cudnn": torch.backends.cudnn.version(),
    }


def train_matrix(output_root: Path = DEFAULT_OUTPUT_ROOT, *, device: str = "cuda") -> list[dict[str, Any]]:
    import torch

    if load_jr6_protocol()["protocol_id"].endswith("V1R2"):
        from scripts.phase_jr6_training import train_resumable_model as selected_trainer
    else:
        from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import train_model as selected_trainer

    output_root = Path(output_root)
    if not output_root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("JR6 产物必须保存在 JDSR 仓库目录内")
    protocol = load_jr6_protocol()
    _check_disk_budget(protocol)
    data_manifest = verify_data_manifest(output_root, payload_roles={"train", "selection"})
    data_root = output_root / "data"
    train_cohort = protocol["data_contract"]["cohorts"]["train"]
    selection_cohort = protocol["data_contract"]["cohorts"]["selection"]
    train_bank = np.load(data_root / data_manifest["cohorts"]["train"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection_bank = np.load(data_root / data_manifest["cohorts"]["selection"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection_noise = np.load(data_root / data_manifest["cohorts"]["selection"]["fixed_noise_bank"], mmap_mode="r", allow_pickle=False)
    if len(train_bank) != train_cohort["count"] or len(selection_bank) != selection_cohort["count"]:
        raise ValueError("JR6 训练/Selection 样本数与冻结协议不符")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("已授权 JR6 训练，但 CUDA 当前不可见")
    env = _environment_record(torch)
    environment_path = output_root / "environment.json"
    if not environment_path.exists():
        with environment_path.open("x", encoding="utf-8") as stream:
            json.dump(env, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
    elif json.loads(environment_path.read_text(encoding="utf-8")) != env:
        raise RuntimeError("AISAR 环境与此前 JR6 environment.json 不一致")
    runs_root = output_root / protocol["training"].get("runs_subdirectory", "runs")
    runs_root.mkdir(exist_ok=True)
    records: list[dict[str, Any]] = []
    data_manifest_sha = _sha256_file(output_root / "data_manifest.json")
    protocol_sha = _sha256_file(PROTOCOL_PATH)
    phase_i_source_hashes = {name: _sha256_file(SOURCE_ROOT / name) for name in SOURCE_FILES}
    jr6_orchestrator_sha = _sha256_file(Path(__file__))
    branch_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    branch_name = subprocess.run(
        ["git", "branch", "--show-current"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    branch_dirty = bool(subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip())
    jr6_training_source_sha = (
        _sha256_file(ROOT / protocol["training"]["source_code"])
        if protocol["protocol_id"].endswith("V1R2")
        else None
    )
    losses = protocol["training"]["losses"]
    for seed in protocol["training"]["seeds"]:
        for variant, loss in losses.items():
            run_dirs = _run_attempt_directories(runs_root, variant, int(seed))
            completed = [run_dir for run_dir in run_dirs if (run_dir / "jr6_manifest.json").is_file()]
            if len(completed) > 1:
                raise RuntimeError(f"发现多个已封存 run：{variant} seed {seed}")
            if completed:
                checkpoint_path = _validate_completed_run(
                    completed[0], protocol, variant=variant, seed=int(seed),
                    data_manifest_sha256=data_manifest_sha,
                )
                runtime = json.loads((completed[0] / "runtime.json").read_text(encoding="utf-8"))
                row = {
                    "variant": variant,
                    "seed": int(seed),
                    "run_dir": str(completed[0].relative_to(output_root)),
                    "elapsed_s": float(runtime["elapsed_s"]),
                    "updates_per_s": float(runtime["updates_per_s"]),
                    "peak_cuda_memory_bytes": runtime["peak_cuda_memory_bytes"],
                    "parameters": runtime["parameters"]["total"],
                    "checkpoint_sha256": _sha256_file(checkpoint_path),
                    "status": "verified_existing",
                }
                records.append(row)
                print(f"复用已核验训练：{variant} seed={seed}。", flush=True)
                continue
            resumable = [
                run_dir
                for run_dir in run_dirs
                if (run_dir / "resume_state.pt").is_file()
                and not (run_dir / "jr6_manifest.json").exists()
                and not (run_dir / "failure.json").exists()
            ]
            if len(resumable) > 1:
                raise RuntimeError(f"发现多个未封存可恢复 run：{variant} seed {seed}")
            resume = bool(resumable)
            run_dir = resumable[0] if resume else _next_run_directory(runs_root, variant, int(seed))
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            loss_name = "pixel" if variant == "M0" else "pixel_edge"
            command_text = (
                "conda run --no-capture-output -n AISAR python -m scripts.phase_jr6_te1 train "
                f"--output-root {output_root} --device {device}"
            )
            try:
                trainer_kwargs: dict[str, Any] = {
                    "run_dir": run_dir,
                    "train_bank": train_bank,
                    "train_group_ids": group_ids_for_role(train_cohort["group_role"]),
                    "selection_bank": selection_bank,
                    "selection_fixed_noise": selection_noise,
                    "seed": int(seed),
                    "updates": int(protocol["training"]["updates"]),
                    "batch_size": int(protocol["training"]["batch_size"]),
                    "learning_rate": float(protocol["training"]["learning_rate"]),
                    "model_name": str(protocol["training"]["model"]),
                    "loss_name": loss_name,
                    "loss_weights": {"edge": float(loss["weights"].get("edge", 0.0))},
                    "look_levels": protocol["data_contract"]["looks"],
                    "online_noise": bool(protocol["training"]["online_noise"]),
                    "conditioned": bool(protocol["training"]["conditioned"]),
                    "channels": int(protocol["training"]["channels"]),
                    "blocks": int(protocol["training"]["blocks"]),
                    "multiscale": bool(protocol["training"]["multiscale"]),
                    "dual_branch": bool(protocol["training"]["dual_branch"]),
                    "embed_dim": int(protocol["training"]["embed_dim"]),
                    "selection_every": int(protocol["training"]["selection_every"]),
                    "device": device,
                    "use_amp": bool(protocol["training"]["amp"]),
                    "amp_initial_scale": float(protocol["training"]["amp_initial_scale"]),
                    "amp_growth_interval": int(protocol["training"]["amp_growth_interval"]),
                    "warmup_updates": int(protocol["training"]["warmup_updates"]),
                    "schedule_horizon_updates": int(protocol["training"]["schedule_horizon_updates"]),
                }
                if protocol["protocol_id"].endswith("V1R2"):
                    trainer_kwargs.update({
                        "checkpoint_every_updates": int(protocol["training"]["checkpoint_every_updates"]),
                        "resume": resume,
                        "resume_fingerprint": {
                            "protocol_sha256": protocol_sha,
                            "data_manifest_sha256": data_manifest_sha,
                            "variant": variant,
                            "seed": int(seed),
                        },
                        "command_text": command_text,
                    })
                result = selected_trainer(**trainer_kwargs)
            except Exception as error:
                failure_path = run_dir / "failure.json"
                if run_dir.is_dir() and not failure_path.exists():
                    with failure_path.open("x", encoding="utf-8") as stream:
                        json.dump({
                            "status": "FAILED",
                            "variant": variant,
                            "seed": int(seed),
                            "error_type": type(error).__name__,
                            "error": str(error),
                            "test_set_accessed": False,
                            "test_set_used": False,
                        }, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                        stream.write("\n")
                raise
            torch.cuda.synchronize() if device.startswith("cuda") else None
            checkpoint_path = run_dir / "best.pt"
            config_path = run_dir / "config.json"
            runtime_path = run_dir / "runtime.json"
            if not checkpoint_path.is_file() or not runtime_path.is_file():
                raise RuntimeError(f"训练没有生成完整 checkpoint/runtime：{variant} seed {seed}")
            checkpoint_sha = _sha256_file(checkpoint_path)
            config_sha = _sha256_file(config_path)
            manifest = {
                "schema_version": "1.0",
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": protocol_sha,
                "data_manifest_sha256": data_manifest_sha,
                "variant": variant,
                "seed": int(seed),
                "loss_name": loss_name,
                "updates": int(protocol["training"]["updates"]),
                "checkpoint_sha256": checkpoint_sha,
                "config_sha256": config_sha,
                "phase_i_source_sha256": phase_i_source_hashes,
                "jr6_orchestrator_sha256": jr6_orchestrator_sha,
                "jr6_training_source_sha256": jr6_training_source_sha,
                "branch_head_at_run_start": branch_head,
                "branch_name_at_run_start": branch_name,
                "branch_dirty_at_run_start": branch_dirty,
                "run_resumed_from_complete_state": resume,
                "resumable_state_save_every_updates": protocol["training"].get("checkpoint_every_updates"),
                "environment": env,
                "elapsed_wall_seconds_wrapper": time.perf_counter() - started,
                "screen_data_used": False,
                "test_set_accessed": False,
                "test_set_used": False,
                "historical_confirmation_payload_accessed": False,
                "historical_confirmation_payload_used": False,
            }
            with (run_dir / "jr6_manifest.json").open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
                stream.write("\n")
            row = {
                "variant": variant,
                "seed": int(seed),
                "run_dir": str(run_dir.relative_to(output_root)),
                "elapsed_s": float(result["elapsed_s"]),
                "updates_per_s": float(result["updates_per_s"]),
                "peak_cuda_memory_bytes": result["peak_cuda_memory_bytes"],
                "parameters": result["parameters"]["total"],
                "checkpoint_sha256": checkpoint_sha,
                "status": "trained",
            }
            records.append(row)
            del result
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"训练完成：{variant} seed={seed}，{row['elapsed_s']:.1f} 秒，"
                f"{row['updates_per_s']:.2f} updates/s，峰值显存 {row['peak_cuda_memory_bytes']} 字节。",
                flush=True,
            )
    ledger = output_root / protocol["training"].get("resource_ledger", "training_resource_ledger.csv")
    if not ledger.exists():
        import csv
        with ledger.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]) if records else [])
            writer.writeheader()
            writer.writerows(records)
    require_complete_training_matrix(output_root, protocol)
    actual_bytes = sum(path.stat().st_size for path in output_root.rglob("*") if path.is_file())
    if actual_bytes > int(protocol["authorization_and_resources"]["persistent_added_bytes_limit"]):
        raise RuntimeError("JR6 新增持久化产物超过冻结上限")
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JR6 TE1 独立复核")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare", help="冻结并物化新合成 cohort")
    prepare_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    train_parser = subparsers.add_parser("train", help="训练 M0/M1 三个配对 seed")
    train_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    train_parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        manifest = prepare_data(args.output_root)
        print(f"JR6 合成 cohort 已冻结：{args.output_root}；持久化 {manifest['bytes_written']} 字节。")
        return 0
    if args.command == "train":
        records = train_matrix(args.output_root, device=args.device)
        print(f"JR6 六条训练全部完成：{len(records)} 个配对 run。")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
