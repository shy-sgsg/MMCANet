from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location(
        "phase_jr6_training_under_test", ROOT / "scripts/phase_jr6_training.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _arguments(run_dir: Path, train_bank: np.ndarray, selection_bank: np.ndarray, selection_noise: np.ndarray):
    return {
        "run_dir": run_dir,
        "train_bank": train_bank,
        "train_group_ids": [11, 12, 13],
        "selection_bank": selection_bank,
        "selection_fixed_noise": selection_noise,
        "seed": 71,
        "updates": 4,
        "batch_size": 2,
        "learning_rate": 3e-4,
        "model_name": "edsr",
        "loss_name": "pixel_edge",
        "loss_weights": {"edge": 0.05},
        "look_levels": [1, 2],
        "online_noise": True,
        "channels": 4,
        "blocks": 1,
        "selection_every": 2,
        "device": "cpu",
        "use_amp": False,
        "warmup_updates": 1,
        "schedule_horizon_updates": 4,
        "checkpoint_every_updates": 2,
    }


def _rows_without_elapsed(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [{key: value for key, value in row.items() if key != "elapsed_s"} for row in csv.DictReader(stream)]


def test_split_and_resumed_training_matches_uninterrupted_run(tmp_path: Path):
    trainer = _module().train_resumable_model
    rng = np.random.default_rng(17)
    train_bank = rng.uniform(0.05, 0.95, size=(3, 1, 16, 16)).astype(np.float32)
    selection_bank = rng.uniform(0.05, 0.95, size=(2, 1, 16, 16)).astype(np.float32)
    selection_noise = rng.gamma(2.0, 0.5, size=(2, 4, 1, 8, 8)).astype(np.float32)

    reference_dir = tmp_path / "continuous"
    reference = trainer(**_arguments(reference_dir, train_bank, selection_bank, selection_noise))
    resumed_dir = tmp_path / "resumed"
    first_half = trainer(
        **_arguments(resumed_dir, train_bank, selection_bank, selection_noise),
        stop_after_updates=2,
    )
    assert first_half["status"] == "paused"
    assert (resumed_dir / "resume_state.pt").is_file()
    resumed = trainer(
        **_arguments(resumed_dir, train_bank, selection_bank, selection_noise),
        resume=True,
    )

    assert reference["status"] == resumed["status"] == "complete"
    assert reference["best_step"] == resumed["best_step"]
    assert reference["best_selection_psnr_db"] == resumed["best_selection_psnr_db"]
    assert _rows_without_elapsed(reference_dir / "train_log.csv") == _rows_without_elapsed(resumed_dir / "train_log.csv")
    assert _rows_without_elapsed(reference_dir / "selection_log.csv") == _rows_without_elapsed(resumed_dir / "selection_log.csv")
    reference_checkpoint = torch.load(reference_dir / "best.pt", map_location="cpu", weights_only=False)
    resumed_checkpoint = torch.load(resumed_dir / "best.pt", map_location="cpu", weights_only=False)
    assert reference_checkpoint["step"] == resumed_checkpoint["step"]
    assert reference_checkpoint["state_dict"].keys() == resumed_checkpoint["state_dict"].keys()
    for key in reference_checkpoint["state_dict"]:
        assert torch.equal(reference_checkpoint["state_dict"][key], resumed_checkpoint["state_dict"][key])
    assert not (resumed_dir / "resume_state.pt").exists()


def test_resume_rejects_changed_training_fingerprint(tmp_path: Path):
    trainer = _module().train_resumable_model
    rng = np.random.default_rng(23)
    train_bank = rng.uniform(0.05, 0.95, size=(3, 1, 16, 16)).astype(np.float32)
    selection_bank = rng.uniform(0.05, 0.95, size=(2, 1, 16, 16)).astype(np.float32)
    selection_noise = rng.gamma(2.0, 0.5, size=(2, 4, 1, 8, 8)).astype(np.float32)
    args = _arguments(tmp_path / "run", train_bank, selection_bank, selection_noise)
    trainer(**args, stop_after_updates=2, resume_fingerprint={"manifest": "a"})
    with np.testing.assert_raises_regex(ValueError, "恢复配置"):
        trainer(**args, resume=True, resume_fingerprint={"manifest": "b"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 设备")
def test_cuda_amp_resume_restores_cpu_and_cuda_rng_states(tmp_path: Path):
    trainer = _module().train_resumable_model
    rng = np.random.default_rng(29)
    train_bank = rng.uniform(0.05, 0.95, size=(3, 1, 16, 16)).astype(np.float32)
    selection_bank = rng.uniform(0.05, 0.95, size=(2, 1, 16, 16)).astype(np.float32)
    selection_noise = rng.gamma(2.0, 0.5, size=(2, 4, 1, 8, 8)).astype(np.float32)
    arguments = _arguments(tmp_path / "cuda_reference", train_bank, selection_bank, selection_noise)
    arguments["device"] = "cuda"
    arguments["use_amp"] = True
    reference = trainer(**arguments)

    resumed_dir = tmp_path / "cuda_resumed"
    partial = _arguments(resumed_dir, train_bank, selection_bank, selection_noise)
    partial["device"] = "cuda"
    partial["use_amp"] = True
    trainer(**partial, stop_after_updates=2)
    resumed = trainer(**partial, resume=True)

    reference_state = torch.load(tmp_path / "cuda_reference" / "best.pt", map_location="cpu", weights_only=False)["state_dict"]
    resumed_state = torch.load(resumed_dir / "best.pt", map_location="cpu", weights_only=False)["state_dict"]
    assert reference["status"] == resumed["status"] == "complete"
    assert max(float((reference_state[key] - resumed_state[key]).abs().max()) for key in reference_state) < 1e-6
