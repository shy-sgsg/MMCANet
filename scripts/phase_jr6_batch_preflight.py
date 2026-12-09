"""按冻结协议比较 JR6 batch32/64 的 CUDA 吞吐。"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.phase_i_structure_speckle_20261202_code import phase_i_data
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import train_model


ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr6_batch_parallelism_preflight_v1_20261204.json"
JR6_DEFAULT_ROOT = ROOT / "experiments/phase_jr_te1_replication_20261204_v1"
PHASE_I_SOURCE_ROOT = ROOT / "experiments/phase_i_structure_speckle_20261202_code"
PHASE_I_SOURCES = ("phase_i_data.py", "phase_i_models.py", "phase_i_training.py")


def decide_batch64_adoption(paired_gains: list[float]) -> bool:
    if len(paired_gains) != 3 or any(not np.isfinite(value) for value in paired_gains):
        raise ValueError("batch64 决策必须有三组有限的配对吞吐差")
    return bool(float(np.median(paired_gains)) >= 0.10 and sum(value > 0.0 for value in paired_gains) >= 2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_allowed_data(jr6_root: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    manifest_path = jr6_root / "data_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
        raise ValueError("JR6 data manifest 已记录 test 访问")
    cohorts = manifest.get("cohorts", {})
    if not {"train", "selection"} <= set(cohorts):
        raise ValueError("JR6 data manifest 缺少 train/selection cohort")
    files = manifest.get("files", {})
    allowed_relatives: set[str] = set()
    for name in ("train", "selection"):
        cohort = cohorts[name]
        allowed_relatives.add(f"data/{cohort['scene_bank']}")
        allowed_relatives.add(f"data/{cohort['scene_manifest']}")
        if name == "selection":
            allowed_relatives.add(f"data/{cohort['fixed_noise_bank']}")
            allowed_relatives.add(f"data/{cohort['fixed_noise_manifest']}")
    for relative in sorted(allowed_relatives):
        expected = files.get(relative)
        path = jr6_root / relative
        if expected is None or not path.is_file():
            raise ValueError(f"JR6 允许 cohort 文件缺失：{relative}")
        if path.stat().st_size != int(expected["bytes"]) or _sha256(path) != expected["sha256"]:
            raise ValueError(f"JR6 train/selection 文件哈希不匹配：{relative}")
    expected_roles = {
        "train": ("jr6_train", 210_000_000, 210_008_192, "independent"),
        "selection": ("jr6_selection", 220_000_000, 220_000_256, "independent"),
    }
    for name, (role, start, stop, mode) in expected_roles.items():
        cohort = cohorts[name]
        if (
            cohort.get("group_role") != role
            or cohort.get("generator_mode") != mode
            or int(cohort.get("count", -1)) != stop - start
        ):
            raise ValueError(f"JR6 {name} cohort 与冻结组范围不一致")
        scene_manifest = json.loads((jr6_root / "data" / cohort["scene_manifest"]).read_text(encoding="utf-8"))
        if (
            [int(row["group_id"]) for row in scene_manifest.get("records", [])] != list(range(start, stop))
            or any(row.get("generator_mode") != mode for row in scene_manifest.get("records", []))
        ):
            raise ValueError(f"JR6 {name} scene manifest ID 与冻结范围不一致")
    train = np.load(jr6_root / "data" / cohorts["train"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection = np.load(jr6_root / "data" / cohorts["selection"]["scene_bank"], mmap_mode="r", allow_pickle=False)
    selection_noise = np.load(jr6_root / "data" / cohorts["selection"]["fixed_noise_bank"], mmap_mode="r", allow_pickle=False)
    if train.shape != (8192, 1, 128, 128) or selection.shape != (256, 1, 128, 128):
        raise ValueError("JR6 train/selection 张量 shape 与协议不符")
    if selection_noise.shape != (256, 4, 1, 64, 64):
        raise ValueError("JR6 selection 固定噪声 shape 与协议不符")
    if train.dtype != np.float32 or selection.dtype != np.float32 or selection_noise.dtype != np.float32:
        raise ValueError("JR6 train/selection 张量 dtype 必须为 float32")
    return manifest, train, selection, selection_noise


def run_preflight(jr6_root: Path = JR6_DEFAULT_ROOT) -> dict[str, Any]:
    jr6_root = Path(jr6_root)
    protocol = json.loads(PREFLIGHT_PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "PHASE-JR6-BATCH-PARALLELISM-PREFLIGHT-V1":
        raise ValueError("JR6 batch 并行预检协议 ID 不匹配")
    output_path = jr6_root / "batch_parallelism_preflight_v1.json"
    if output_path.exists():
        raise FileExistsError(output_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 当前不可见，未启动吞吐预检")
    data_manifest, train_bank, selection_bank, selection_noise = _read_allowed_data(jr6_root)
    train_ids = list(range(210_000_000, 210_008_192))
    gpu = torch.cuda.get_device_properties(0)
    free_before, total_before = torch.cuda.mem_get_info()
    temp_root = Path(tempfile.mkdtemp(prefix="jr6_batch_preflight_", dir="/tmp"))
    started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    try:
        for index, item in enumerate(protocol["comparison"]["execution_order"], start=1):
            batch_size = int(item["batch_size"])
            seed = int(item["seed"])
            run_dir = temp_root / f"run_{index:02d}_batch{batch_size}_seed{seed}"
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            before = time.perf_counter()
            result = train_model(
                run_dir=run_dir,
                train_bank=train_bank,
                train_group_ids=train_ids,
                selection_bank=selection_bank,
                selection_fixed_noise=selection_noise,
                seed=seed,
                updates=int(protocol["comparison"]["updates_per_run"]),
                batch_size=batch_size,
                learning_rate=float(protocol["training"]["learning_rate"]),
                model_name=str(protocol["training"]["model"]),
                loss_name="pixel",
                loss_weights={"pixel": 1.0},
                look_levels=protocol["training"]["look_levels"],
                online_noise=bool(protocol["training"]["online_noise"]),
                conditioned=bool(protocol["training"]["conditioned"]),
                channels=int(protocol["training"]["channels"]),
                blocks=int(protocol["training"]["blocks"]),
                selection_every=int(protocol["training"]["selection_every"]),
                device="cuda",
                use_amp=bool(protocol["training"]["amp"]),
                amp_initial_scale=float(protocol["training"]["amp_initial_scale"]),
                amp_growth_interval=int(protocol["training"]["amp_growth_interval"]),
                warmup_updates=int(protocol["training"]["warmup_updates"]),
                schedule_horizon_updates=int(protocol["training"]["schedule_horizon_updates"]),
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - before
            rows.append({
                "batch_size": batch_size,
                "seed": seed,
                "updates": int(result["updates"]),
                "elapsed_seconds": float(elapsed),
                "updates_per_second": int(result["updates"]) / elapsed,
                "samples_per_second": batch_size * int(result["updates"]) / elapsed,
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "selection_psnr_db": float(result["best_selection_psnr_db"]),
                "status": "COMPLETE",
            })
            del result
            torch.cuda.empty_cache()
            print(
                f"并行预检 {index}/6：batch{batch_size} seed={seed}，"
                f"{rows[-1]['samples_per_second']:.1f} samples/s，"
                f"峰值分配显存 {rows[-1]['peak_cuda_allocated_bytes']} 字节。",
                flush=True,
            )
        by_seed: dict[int, dict[int, dict[str, Any]]] = {}
        for row in rows:
            by_seed.setdefault(int(row["seed"]), {})[int(row["batch_size"])] = row
        paired = [
            {
                "seed": seed,
                "batch32_samples_per_second": group[32]["samples_per_second"],
                "batch64_samples_per_second": group[64]["samples_per_second"],
                "batch64_relative_gain": group[64]["samples_per_second"] / group[32]["samples_per_second"] - 1.0,
            }
            for seed, group in sorted(by_seed.items())
        ]
        gains = [float(row["batch64_relative_gain"]) for row in paired]
        median_gain = float(np.median(gains))
        adopt = decide_batch64_adoption(gains)
        free_after, total_after = torch.cuda.mem_get_info()
        source_hashes = {name: _sha256(PHASE_I_SOURCE_ROOT / name) for name in PHASE_I_SOURCES}
        record: dict[str, Any] = {
            "schema_version": "1.0",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": _sha256(PREFLIGHT_PROTOCOL),
            "jr6_protocol_id": data_manifest.get("protocol_id"),
            "jr6_data_manifest_sha256": _sha256(jr6_root / "data_manifest.json"),
            "started_at_utc": started_utc,
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "gpu": {
                "name": gpu.name,
                "total_memory_bytes": int(gpu.total_memory),
                "free_memory_before_bytes": int(free_before),
                "reported_total_before_bytes": int(total_before),
                "free_memory_after_bytes": int(free_after),
                "reported_total_after_bytes": int(total_after),
            },
            "run_results": rows,
            "paired_results": paired,
            "batch64_median_samples_per_second_gain": median_gain,
            "batch64_positive_pairs": sum(gain > 0.0 for gain in gains),
            "batch64_adopted_for_next_protocol": bool(adopt),
            "phase_i_source_sha256": source_hashes,
            "preflight_source_sha256": _sha256(Path(__file__)),
            "temporary_outputs_removed": True,
            "screen_data_accessed": False,
            "screen_data_used": False,
            "test_set_accessed": False,
            "test_set_used": False,
            "historical_confirmation_payload_accessed": False,
            "historical_confirmation_payload_used": False,
        }
        with output_path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
        return record
    except Exception as error:
        failure_path = jr6_root / "batch_parallelism_preflight_failure_v1.json"
        if not failure_path.exists():
            failure = {
                "status": "FAILED",
                "error_type": type(error).__name__,
                "error": str(error),
                "temporary_output_root": str(temp_root),
                "started_at_utc": started_utc,
                "test_set_accessed": False,
                "test_set_used": False,
                "screen_data_accessed": False,
                "screen_data_used": False,
            }
            failure_path.write_text(json.dumps(failure, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if output_path.is_file():
            shutil.rmtree(temp_root)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="JR6 batch32/64 CUDA 吞吐预检")
    parser.add_argument("--jr6-root", type=Path, default=JR6_DEFAULT_ROOT)
    args = parser.parse_args(argv)
    record = run_preflight(args.jr6_root)
    print(
        "JR6 batch 吞吐预检完成："
        f"batch64 中位样本吞吐提升 {100 * record['batch64_median_samples_per_second_gain']:.1f}%；"
        f"是否采用={record['batch64_adopted_for_next_protocol']}。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
