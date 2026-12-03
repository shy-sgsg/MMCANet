"""Predeclared 256x256 HR image-size transfer diagnostic for Phase I1."""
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

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    LOOKS_LEVELS,
    stratified_generator_modes,
    write_fixed_noise_bank,
    write_scene_bank,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_evaluation import (
    aggregate_group_metrics,
    evaluate_fixed_noise,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import (
    environment_record,
    sha256_file,
    verify_frozen_protocol,
    write_frozen_protocol,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import (
    count_parameters,
    estimate_conv_macs,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model


REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO / "experiments/phase_i_structure_speckle_20261202_run02"
PROTOCOL_PATH = REPO / "protocols/mmcanet_phase_i/phase_i_i1_size_generalization_v1.json"
DATA_ROOT = RUN_ROOT / "data/i1_size_generalization_v1"
OUTPUT_ROOT = RUN_ROOT / "runs/i1_size_generalization_v1"
GROUP_IDS = tuple(range(160_000_000, 160_000_072))
SOURCES = (
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_evaluation.py"),
    Path(__file__).with_name("phase_i_governance.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
    Path(__file__).with_name("phase_i_models.py"),
    Path(__file__).with_name("phase_i_training.py"),
)
MODEL_CONFIGS = {
    "D0": REPO / "configs/phase_i/i1_v4_40k_retry/d0_fixed_retry01.json",
    "D1": REPO / "configs/phase_i/i1_v4_40k/d1_online.json",
    "D2": REPO / "configs/phase_i/i1_v4_40k/d2_fixed.json",
    "D3": REPO / "configs/phase_i/i1_v4_40k/d3_online.json",
}


def _write_json_create(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def prepare() -> dict[str, Any]:
    if PROTOCOL_PATH.exists() or DATA_ROOT.exists():
        raise FileExistsError(PROTOCOL_PATH if PROTOCOL_PATH.exists() else DATA_ROOT)
    i1_protocol = verify_frozen_protocol(REPO / "protocols/mmcanet_phase_i/phase_i_i1_data_convergence_v4_40k.json")
    model_runs: dict[str, dict[str, Any]] = {}
    for condition, config_path in MODEL_CONFIGS.items():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        model_runs[condition] = {
            "condition_id": condition,
            "run_name": str(config["name"]),
            "config_path": config_path.relative_to(REPO).as_posix(),
            "config_sha256": sha256_file(config_path),
            "model_name": str(config["model_name"]),
        }
    protocol = {
        "protocol_id": "phase_i_i1_size_generalization_v1",
        "phase": "I1",
        "purpose": "Descriptive transfer diagnostic from 128x128 HR training to fresh 256x256 HR scenes; not model selection or Screen/Final.",
        "base_i1_protocol_sha256": i1_protocol["protocol_sha256"],
        "data": {
            "role": "fresh_diagnostic_only",
            "group_ids": list(GROUP_IDS),
            "group_count": len(GROUP_IDS),
            "hr_size": 256,
            "lr_size": 128,
            "scene_type_and_generator_mode": "balanced across the six frozen scene types and both Phase I generator modes",
            "looks": list(LOOKS_LEVELS),
            "noise": "one frozen Gamma realization per group and look; identical inputs across all evaluated models",
            "scene_file": "scenes_256.npy",
            "noise_file": "fixed_speckle_256.npy",
        },
        "models": model_runs,
        "evaluation": {
            "selection_or_model_choice": False,
            "metrics": "phase_i_metrics.evaluate_recovery group-level rows, aggregated by model and look",
            "device": "cuda",
            "batch_size": 8,
            "inference": "eval + inference_mode; strict checkpoint load; identical fixed input tensors",
            "claim_boundary": "Exploratory size-transfer diagnostic only; not a formal generalization gate or independent final result.",
        },
        "source_sha256": {path.name: sha256_file(path) for path in SOURCES},
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    protocol_sha = write_frozen_protocol(PROTOCOL_PATH, protocol)
    DATA_ROOT.mkdir(parents=True, exist_ok=False)
    generator_modes = stratified_generator_modes(GROUP_IDS)
    scene_path = DATA_ROOT / "scenes_256.npy"
    noise_path = DATA_ROOT / "fixed_speckle_256.npy"
    scene_manifest = write_scene_bank(scene_path, GROUP_IDS, generator_modes=generator_modes, size=256)
    noise_manifest = write_fixed_noise_bank(noise_path, GROUP_IDS, looks_levels=LOOKS_LEVELS, size=256)
    result = {
        "protocol_sha256": protocol_sha,
        "scene_bank_sha256": scene_manifest["bank_sha256"],
        "scene_manifest_sha256": sha256_file(scene_path.with_suffix(scene_path.suffix + ".manifest.json")),
        "fixed_noise_bank_sha256": noise_manifest["bank_sha256"],
        "fixed_noise_manifest_sha256": sha256_file(noise_path.with_suffix(noise_path.suffix + ".manifest.json")),
        "scene_count": len(GROUP_IDS),
        "generator_mode_counts": {mode: list(generator_modes.values()).count(mode) for mode in ("phase_g_port", "independent")},
        "data_root": DATA_ROOT.relative_to(REPO).as_posix(),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    _write_json_create(DATA_ROOT / "preparation_manifest.json", result)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return result


def _load_strict_checkpoint(run_config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = make_model(
        str(run_config["model_name"]),
        conditioned=bool(run_config.get("conditioned", False)),
        channels=int(run_config.get("channels", 32)),
        blocks=int(run_config.get("blocks", 8)),
        multiscale=bool(run_config.get("multiscale", True)),
        dual_branch=bool(run_config.get("dual_branch", True)),
        embed_dim=int(run_config.get("embed_dim", 32)),
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model


def evaluate() -> dict[str, Any]:
    protocol = verify_frozen_protocol(PROTOCOL_PATH)
    expected_sources = protocol["source_sha256"]
    actual_sources = {path.name: sha256_file(path) for path in SOURCES}
    if actual_sources != expected_sources:
        raise ValueError("size-generalization source code differs from frozen protocol")
    if OUTPUT_ROOT.exists():
        raise FileExistsError(OUTPUT_ROOT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the frozen size-transfer protocol")
    device = torch.device("cuda")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    references = np.array(np.load(DATA_ROOT / "scenes_256.npy", mmap_mode="r"), dtype=np.float32, copy=True)
    noise_bank = np.load(DATA_ROOT / "fixed_speckle_256.npy", mmap_mode="r")
    scene_manifest = json.loads((DATA_ROOT / "scenes_256.npy.manifest.json").read_text(encoding="utf-8"))
    group_ids = [int(record["group_id"]) for record in scene_manifest["records"]]
    metadata = {int(record["group_id"]): record for record in scene_manifest["records"]}
    speckle_by_look = {look: np.array(noise_bank[:, index], dtype=np.float32, copy=True) for index, look in enumerate(LOOKS_LEVELS)}
    all_rows: list[dict[str, Any]] = []
    model_summaries: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for condition, entry in protocol["models"].items():
            run_dir = RUN_ROOT / "runs" / entry["run_name"]
            runtime = json.loads((run_dir / "runtime.json").read_text(encoding="utf-8"))
            run_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
            checkpoint_path = run_dir / "best.pt"
            checkpoint_sha = sha256_file(checkpoint_path)
            if checkpoint_sha != runtime.get("checkpoint_sha256"):
                raise ValueError(f"checkpoint hash does not match runtime for {condition}")
            if run_manifest.get("protocol_sha256") != protocol["base_i1_protocol_sha256"]:
                raise ValueError(f"I1 protocol hash mismatch for {condition}")
            run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            model = _load_strict_checkpoint(run_config, checkpoint_path, device)
            parameter_count = count_parameters(model)
            macs = estimate_conv_macs(model, (1, 1, 128, 128), device)
            model_started = time.perf_counter()
            rows = evaluate_fixed_noise(
                model,
                references,
                speckle_by_look,
                group_ids,
                model_id=condition,
                seed=int(run_config["seed"]),
                metadata_by_group=metadata,
                device=device,
                batch_size=8,
            )
            model_summaries.append({
                "condition_id": condition,
                "checkpoint_sha256": checkpoint_sha,
                "parameter_count": parameter_count,
                "macs_per_128x128_lr_image": macs,
                "inference_elapsed_s": time.perf_counter() - model_started,
            })
            all_rows.extend(rows)
        summary_rows = aggregate_group_metrics(all_rows)
        for filename, rows in (("per_group_metrics.csv", all_rows), ("summary_by_model_look.csv", summary_rows)):
            path = OUTPUT_ROOT / filename
            fieldnames = sorted({name for row in rows for name in row})
            with path.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        manifest = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "protocol_path": PROTOCOL_PATH.relative_to(REPO).as_posix(),
            "protocol_sha256": protocol["protocol_sha256"],
            "environment": environment_record(),
            "git": {"head": __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip(), "branch": __import__("subprocess").run(["git", "branch", "--show-current"], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()},
            "data_sha256": {
                "scenes": sha256_file(DATA_ROOT / "scenes_256.npy"),
                "scene_manifest": sha256_file(DATA_ROOT / "scenes_256.npy.manifest.json"),
                "fixed_speckle": sha256_file(DATA_ROOT / "fixed_speckle_256.npy"),
                "fixed_noise_manifest": sha256_file(DATA_ROOT / "fixed_speckle_256.npy.manifest.json"),
            },
            "source_sha256": actual_sources,
            "models": model_summaries,
            "rows": len(all_rows),
            "summary_rows": len(summary_rows),
            "elapsed_s": time.perf_counter() - started,
            "result_sha256": {
                "per_group_metrics.csv": sha256_file(OUTPUT_ROOT / "per_group_metrics.csv"),
                "summary_by_model_look.csv": sha256_file(OUTPUT_ROOT / "summary_by_model_look.csv"),
            },
            "selection_or_model_choice": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
        }
        _write_json_create(OUTPUT_ROOT / "manifest.json", manifest)
        print(json.dumps({"output_root": OUTPUT_ROOT.relative_to(REPO).as_posix(), "protocol_sha256": protocol["protocol_sha256"], "rows": len(all_rows), "models": model_summaries, "elapsed_s": manifest["elapsed_s"]}, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        return manifest
    except Exception as error:
        _write_json_create(OUTPUT_ROOT / "failure.json", {
            "status": "FAILED",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            "test_set_accessed": False,
            "test_set_used": False,
        })
        raise


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare()
    else:
        evaluate()


if __name__ == "__main__":
    main()
