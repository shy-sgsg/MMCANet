"""Command-line entry points for Phase I data preparation and training."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    HR_SIZE,
    LOOKS_LEVELS,
    PHASE_I_GROUP_RANGES,
    select_balanced_group_subset,
    stratified_generator_modes,
    write_fixed_noise_bank,
    write_scene_bank,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    create_run_manifest,
    sha256_file,
    verify_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import train_model

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run01"
DATA_ROOT = RUN_ROOT / "data"
I1_RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02"
I1_DATA_ROOT = I1_RUN_ROOT / "data"
CODE_FILES = [
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_models.py"),
    Path(__file__).with_name("phase_i_training.py"),
    Path(__file__).with_name("phase_i_governance.py"),
]


def _ids(role: str) -> list[int]:
    start, stop = PHASE_I_GROUP_RANGES[role]
    return list(range(start, stop))


def _existing(path: Path) -> bool:
    return path.exists()


def snapshot_run_sources(destination: Path, source_paths: list[Path]) -> Path:
    snapshot_dir = destination / "source_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    files: dict[str, str] = {}
    for source in source_paths:
        target = snapshot_dir / source.name
        shutil.copy2(source, target)
        files[source.name] = sha256_file(target)
    manifest_path = snapshot_dir / "manifest.json"
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump({"files_sha256": files}, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest_path


def prepare_primary_data(data_root: Path = DATA_ROOT) -> dict[str, Any]:
    data_root.mkdir(parents=True, exist_ok=True)
    roles = ("train", "selection", "diagnostic", "i0_diagnostic")
    before = shutil.disk_usage(data_root).free
    started = time.perf_counter()
    created: dict[str, Any] = {}
    for role in roles:
        ids = _ids(role)
        scene_path = data_root / f"{role}_scenes.npy"
        fixed_path = data_root / f"{role}_fixed_speckle.npy"
        scene_manifest = write_scene_bank(scene_path, ids, size=HR_SIZE)
        fixed_manifest = write_fixed_noise_bank(fixed_path, ids, looks_levels=LOOKS_LEVELS, size=HR_SIZE)
        created[role] = {
            "count": len(ids),
            "scene_bank": str(scene_path),
            "scene_bank_sha256": scene_manifest["bank_sha256"],
            "scene_manifest": str(scene_path.with_suffix(scene_path.suffix + ".manifest.json")),
            "fixed_speckle_bank": str(fixed_path),
            "fixed_speckle_sha256": fixed_manifest["bank_sha256"],
            "fixed_speckle_manifest": str(fixed_path.with_suffix(fixed_path.suffix + ".manifest.json")),
            "test_set_accessed": False,
            "test_set_used": False,
        }
    elapsed = time.perf_counter() - started
    after = shutil.disk_usage(data_root).free
    summary = {
        "phase": "I",
        "data_roles": created,
        "image_sizes": {"hr": [HR_SIZE, HR_SIZE], "lr": [HR_SIZE // 2, HR_SIZE // 2]},
        "looks_levels": list(LOOKS_LEVELS),
        "bytes_written_estimate": before - after,
        "disk_free_before_bytes": before,
        "disk_free_after_bytes": after,
        "elapsed_s": elapsed,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    summary_path = data_root / "primary_data_preparation.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    with summary_path.open("xb") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    return summary


def prepare_i1_cohorts(data_root: Path = I1_DATA_ROOT) -> dict[str, Any]:
    """Create the independent, generator-stratified I1 train/selection/diagnostic cohorts."""
    data_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    before = shutil.disk_usage(data_root).free
    roles = {
        "i1_train_v2": "train_v2",
        "i1_selection_v2": "selection_v2",
        "i1_diagnostic_v2": "diagnostic_v2",
    }
    created: dict[str, Any] = {}
    for group_role_name, file_prefix in roles.items():
        ids = _ids(group_role_name)
        modes = stratified_generator_modes(ids)
        scene_path = data_root / f"{file_prefix}_scenes.npy"
        fixed_path = data_root / f"{file_prefix}_fixed_speckle.npy"
        scene_manifest = write_scene_bank(scene_path, ids, generator_modes=modes, size=HR_SIZE)
        fixed_manifest = write_fixed_noise_bank(fixed_path, ids, looks_levels=LOOKS_LEVELS, size=HR_SIZE)
        created[group_role_name] = {
            "count": len(ids),
            "scene_bank": str(scene_path),
            "scene_bank_sha256": scene_manifest["bank_sha256"],
            "scene_manifest": str(scene_path.with_suffix(scene_path.suffix + ".manifest.json")),
            "fixed_speckle_bank": str(fixed_path),
            "fixed_speckle_sha256": fixed_manifest["bank_sha256"],
            "fixed_speckle_manifest": str(fixed_path.with_suffix(fixed_path.suffix + ".manifest.json")),
            "generator_mode_counts": {mode: list(modes.values()).count(mode) for mode in ("phase_g_port", "independent")},
            "test_set_accessed": False,
            "test_set_used": False,
        }
    summary = {
        "phase": "I1",
        "generator_assignment": "balanced by scene_type and overall using stratified_generator_modes",
        "data_roles": created,
        "image_sizes": {"hr": [HR_SIZE, HR_SIZE], "lr": [HR_SIZE // 2, HR_SIZE // 2]},
        "looks_levels": list(LOOKS_LEVELS),
        "bytes_written_estimate": before - shutil.disk_usage(data_root).free,
        "disk_free_before_bytes": before,
        "disk_free_after_bytes": shutil.disk_usage(data_root).free,
        "elapsed_s": time.perf_counter() - started,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    summary_path = data_root / "i1_data_preparation_v2.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    with summary_path.open("xb") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    return summary


def prepare_cohort(role: str, data_root: Path = I1_DATA_ROOT) -> dict[str, Any]:
    if role not in {"screen", "final_independent"}:
        raise ValueError("only screen/final cohorts are created on demand")
    protocol_path = REPO / "protocols/mmcanet_phase_i/phase_i_frozen_v1.json"
    if not protocol_path.exists():
        raise FileNotFoundError("freeze the Phase I protocol before materializing Screen/Final cohorts")
    protocol = verify_frozen_protocol(protocol_path)
    group_role_name, file_prefix = {
        "screen": ("i1_screen_v2", "screen_v2"),
        "final_independent": ("i1_final_v2", "final_v2"),
    }[role]
    role_path = data_root / f"{file_prefix}_scenes.npy"
    fixed_path = data_root / f"{file_prefix}_fixed_speckle.npy"
    if role_path.exists() or fixed_path.exists():
        raise FileExistsError(role_path if role_path.exists() else fixed_path)
    ids = _ids(group_role_name)
    before = shutil.disk_usage(data_root).free
    modes = stratified_generator_modes(ids)
    scenes = write_scene_bank(role_path, ids, generator_modes=modes, size=HR_SIZE)
    noise = write_fixed_noise_bank(fixed_path, ids, looks_levels=LOOKS_LEVELS, size=HR_SIZE)
    result = {
        "role": role,
        "group_role": group_role_name,
        "protocol_sha256": protocol["protocol_sha256"],
        "count": len(ids),
        "scene_bank_sha256": scenes["bank_sha256"],
        "fixed_noise_sha256": noise["bank_sha256"],
        "generator_mode_counts": {mode: list(modes.values()).count(mode) for mode in ("phase_g_port", "independent")},
        "disk_free_before_bytes": before,
        "disk_free_after_bytes": shutil.disk_usage(data_root).free,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    return result


def profile_training(data_root: Path = DATA_ROOT, updates: int = 100) -> dict[str, Any]:
    train = np.load(data_root / "train_scenes.npy", mmap_mode="r")[:64]
    train_ids = _ids("train")[:64]
    selection = np.load(data_root / "selection_scenes.npy", mmap_mode="r")[:16]
    selection_noise = np.load(data_root / "selection_fixed_speckle.npy", mmap_mode="r")[:16]
    results: list[dict[str, Any]] = []
    for model_name, name in (("edsr", "preflight_edsr"), ("ssdc", "preflight_ssdc")):
        result = train_model(
            run_dir=RUN_ROOT / "runs" / f"{name}_s20261203_{updates}",
            train_bank=train,
            train_group_ids=train_ids,
            selection_bank=selection,
            selection_fixed_noise=selection_noise,
            seed=20261203,
            updates=updates,
            batch_size=8,
            model_name=model_name,
            loss_name="pixel",
            look_levels=LOOKS_LEVELS,
            online_noise=True,
            channels=32,
            blocks=8,
            selection_every=max(1, updates // 2),
            device="cuda",
            use_amp=True,
        )
        results.append({key: value for key, value in result.items() if key != "model"})
    summary = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "updates_each": updates,
        "train_groups": train_ids,
        "selection_groups": _ids("selection")[:16],
        "models": results,
        "cuda_peak_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    path = RUN_ROOT / "runs" / f"preflight_summary_{updates}.json"
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    return summary


def run_training(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol_path = REPO / config["protocol_path"]
    protocol = verify_frozen_protocol(protocol_path)
    if config.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise ValueError("run config protocol SHA does not match frozen protocol")
    role = str(config.get("train_role", "train"))
    if role not in {"train", "i1_train_v2"}:
        raise ValueError("candidate training must use a frozen Phase I train role")
    count = int(config["train_count"])
    if count not in {512, 8192}:
        raise ValueError("training cohort size must be 512 or 8192")
    data_root = Path(config.get("data_root", DATA_ROOT))
    if not data_root.is_absolute():
        data_root = REPO / data_root
    run_root = Path(config.get("run_root", RUN_ROOT))
    if not run_root.is_absolute():
        run_root = REPO / run_root
    train_files = config.get("data_files", {})
    train_scene_path = data_root / train_files.get("train_scenes", "train_scenes.npy")
    train_noise_path = data_root / train_files.get("train_fixed_noise", "train_fixed_speckle.npy")
    selection_scene_path = data_root / train_files.get("selection_scenes", "selection_scenes.npy")
    selection_noise_path = data_root / train_files.get("selection_fixed_noise", "selection_fixed_speckle.npy")
    train_start, train_stop = PHASE_I_GROUP_RANGES[role]
    if count > train_stop - train_start:
        raise ValueError("train_count exceeds the frozen train role")
    all_train_group_ids = list(range(train_start, train_start + (train_stop - train_start)))
    train_manifest_path = train_scene_path.with_suffix(train_scene_path.suffix + ".manifest.json")
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    manifest_group_ids = [int(record["group_id"]) for record in train_manifest["records"]]
    if manifest_group_ids != all_train_group_ids:
        raise ValueError("train manifest group IDs differ from frozen role order")
    if "train_group_ids" in config:
        train_group_ids = [int(group_id) for group_id in config["train_group_ids"]]
        if len(train_group_ids) != count or len(set(train_group_ids)) != count or not set(train_group_ids) <= set(all_train_group_ids):
            raise ValueError("configured train_group_ids must be unique members of the frozen train role")
        modes = {int(record["group_id"]): str(record["generator_mode"]) for record in train_manifest["records"]}
        if select_balanced_group_subset(all_train_group_ids, modes, count) != train_group_ids:
            raise ValueError("configured train_group_ids differ from the frozen balanced subset")
        row_by_id = {group_id: row for row, group_id in enumerate(manifest_group_ids)}
        train_rows = [row_by_id[group_id] for group_id in train_group_ids]
    else:
        train_group_ids = all_train_group_ids[:count]
        train_rows = list(range(count))
    train_all = np.load(train_scene_path, mmap_mode="r")
    fixed_all = np.load(train_noise_path, mmap_mode="r")
    train_bank = train_all if train_rows == list(range(len(train_all))) else train_all[train_rows]
    fixed_bank = fixed_all if train_rows == list(range(len(fixed_all))) else fixed_all[train_rows]
    selection_bank = np.load(selection_scene_path, mmap_mode="r")
    selection_noise = np.load(selection_noise_path, mmap_mode="r")
    output = run_root / "runs" / config["name"]
    command = (
        "conda run --no-capture-output -n AISAR python -m "
        "experiments.phase_i_structure_speckle_20261202_code.phase_i_runner train --config "
        f"{config_path.as_posix()}\n"
    )
    input_files: dict[str, Path] = {
        "run_config": config_path,
        "train_scene_bank": train_scene_path,
        "train_scene_manifest": train_manifest_path,
        "selection_scene_bank": selection_scene_path,
        "selection_fixed_noise": selection_noise_path,
        "selection_fixed_noise_manifest": selection_noise_path.with_suffix(selection_noise_path.suffix + ".manifest.json"),
    }
    if not bool(config["online_noise"]):
        input_files["train_fixed_noise"] = train_noise_path
        input_files["train_fixed_noise_manifest"] = train_noise_path.with_suffix(train_noise_path.suffix + ".manifest.json")
    try:
        result = train_model(
            run_dir=output,
            train_bank=train_bank,
            train_group_ids=train_group_ids,
            train_fixed_noise=fixed_bank,
            selection_bank=selection_bank,
            selection_fixed_noise=selection_noise,
            seed=int(config["seed"]),
            updates=int(config["updates"]),
            batch_size=int(config["batch_size"]),
            learning_rate=float(config.get("learning_rate", 3e-4)),
            model_name=str(config["model_name"]),
            loss_name=str(config.get("loss_name", "pixel")),
            loss_weights=config.get("loss_weights"),
            look_levels=tuple(int(x) for x in config.get("look_levels", LOOKS_LEVELS)),
            online_noise=bool(config["online_noise"]),
            conditioned=bool(config.get("conditioned", False)),
            channels=int(config.get("channels", 32)),
            blocks=int(config.get("blocks", 8)),
            multiscale=bool(config.get("multiscale", True)),
            dual_branch=bool(config.get("dual_branch", True)),
            embed_dim=int(config.get("embed_dim", 32)),
            selection_every=int(config["selection_every"]),
            device="cuda",
            use_amp=bool(config.get("amp", True)),
            amp_initial_scale=float(config.get("amp_initial_scale", 32768.0)),
            amp_growth_interval=int(config.get("amp_growth_interval", 2000)),
            warmup_updates=int(config["warmup_updates"]) if "warmup_updates" in config else None,
            schedule_horizon_updates=int(config["schedule_horizon_updates"]) if "schedule_horizon_updates" in config else None,
            gradient_diagnostic_steps=tuple(int(step) for step in config.get("gradient_diagnostic_steps", ())),
        )
    except Exception as error:
        with (output / "command.txt").open("x", encoding="utf-8") as stream:
            stream.write(command)
        source_snapshot_manifest = snapshot_run_sources(output, CODE_FILES)
        input_files["source_snapshot_manifest"] = source_snapshot_manifest
        input_files.update({f"source_snapshot_{path.stem}": output / "source_snapshot" / path.name for path in CODE_FILES})
        for name, path in {
            "train_log": output / "train_log.csv",
            "selection_log": output / "selection_log.csv",
            "best_checkpoint": output / "best.pt",
            "failure_record": output / "failure.json",
            "command": output / "command.txt",
        }.items():
            if path.exists():
                input_files[name] = path
        manifest = create_run_manifest(
            output / "manifest.json",
            protocol_path=protocol_path,
            code_paths=CODE_FILES,
            input_files=input_files,
            role="failed_training_attempt",
            configuration={**config, "status": "FAILED", "exception_type": type(error).__name__, "exception_message": str(error), "command": command.strip()},
        )
        raise
    with (output / "command.txt").open("x", encoding="utf-8") as stream:
        stream.write(command)
    source_snapshot_manifest = snapshot_run_sources(output, CODE_FILES)
    input_files["source_snapshot_manifest"] = source_snapshot_manifest
    input_files.update({f"source_snapshot_{path.stem}": output / "source_snapshot" / path.name for path in CODE_FILES})
    input_files.update({
        "train_log": output / "train_log.csv",
        "selection_log": output / "selection_log.csv",
        "runtime": output / "runtime.json",
        "best_checkpoint": output / "best.pt",
        "command": output / "command.txt",
    })
    manifest = create_run_manifest(
        output / "manifest.json",
        protocol_path=protocol_path,
        code_paths=CODE_FILES,
        input_files=input_files,
        role=str(config.get("purpose", "training_screen")),
        configuration={**config, "command": command.strip()},
    )
    return {"runtime": {key: value for key, value in result.items() if key != "model"}, "manifest_sha256": sha256_file(output / "manifest.json"), "protocol_sha256": manifest["protocol_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare-primary")
    i1_data_parser = subparsers.add_parser("prepare-i1-data")
    i1_data_parser.add_argument("--data-root", default=str(I1_DATA_ROOT))
    profile_parser = subparsers.add_parser("profile")
    profile_parser.add_argument("--updates", type=int, default=100)
    cohort_parser = subparsers.add_parser("prepare-cohort")
    cohort_parser.add_argument("--role", choices=("screen", "final_independent"), required=True)
    cohort_parser.add_argument("--data-root", default=str(I1_DATA_ROOT))
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "prepare-primary":
        result = prepare_primary_data()
    elif args.command == "prepare-i1-data":
        result = prepare_i1_cohorts(Path(args.data_root))
    elif args.command == "profile":
        result = profile_training(updates=args.updates)
    elif args.command == "prepare-cohort":
        result = prepare_cohort(args.role, Path(args.data_root))
    elif args.command == "train":
        result = run_training(Path(args.config))
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
