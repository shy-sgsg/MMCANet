from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import torch

import scripts.phase_k_training as phase_k_training
from scripts.phase_k_models import build_phase_k_model
from scripts.phase_k_training import load_model_checkpoint, train_model


def _arguments(run_dir: Path, train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray):
    return {
        "run_dir": run_dir,
        "model_factory": lambda: build_phase_k_model("direct_hr", features=4, blocks=1),
        "train_inputs": train_x,
        "train_targets": train_y,
        "selection_inputs": val_x,
        "selection_targets": val_y,
        "seed": 71,
        "updates": 4,
        "batch_size": 2,
        "learning_rate": 3e-4,
        "loss_name": "clean_l1",
        "selection_rule": "psnr",
        "device": "cpu",
        "use_amp": False,
        "selection_every": 2,
        "checkpoint_every": 2,
    }


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {key: value for key, value in row.items() if key != "elapsed_s"}
            for row in csv.DictReader(stream)
        ]


def test_full_state_resume_matches_uninterrupted_training(tmp_path: Path):
    rng = np.random.default_rng(17)
    train_x = rng.uniform(0.05, 0.95, size=(4, 1, 8, 8)).astype(np.float32)
    train_y = rng.uniform(0.05, 0.95, size=(4, 1, 16, 16)).astype(np.float32)
    val_x = rng.uniform(0.05, 0.95, size=(2, 1, 8, 8)).astype(np.float32)
    val_y = rng.uniform(0.05, 0.95, size=(2, 1, 16, 16)).astype(np.float32)

    continuous_dir = tmp_path / "continuous"
    continuous = train_model(**_arguments(continuous_dir, train_x, train_y, val_x, val_y))
    resumed_dir = tmp_path / "resumed"
    split = train_model(
        **_arguments(resumed_dir, train_x, train_y, val_x, val_y), stop_after_updates=2
    )
    assert split["status"] == "paused"
    resumed = train_model(
        **_arguments(resumed_dir, train_x, train_y, val_x, val_y), resume=True
    )

    assert continuous["status"] == resumed["status"] == "complete"
    assert continuous["best_step"] == resumed["best_step"]
    assert continuous["best_selection_metric"] == resumed["best_selection_metric"]
    assert _rows(continuous_dir / "train_log.csv") == _rows(resumed_dir / "train_log.csv")
    assert _rows(continuous_dir / "selection_log.csv") == _rows(resumed_dir / "selection_log.csv")
    uninterrupted_checkpoint = torch.load(continuous_dir / "best.pt", map_location="cpu", weights_only=False)
    resumed_checkpoint = torch.load(resumed_dir / "best.pt", map_location="cpu", weights_only=False)
    for name in uninterrupted_checkpoint["model_state_dict"]:
        assert torch.equal(
            uninterrupted_checkpoint["model_state_dict"][name],
            resumed_checkpoint["model_state_dict"][name],
        )


def test_resume_rejects_changed_input_fingerprint(tmp_path: Path):
    rng = np.random.default_rng(21)
    train_x = rng.random((3, 1, 8, 8), dtype=np.float32)
    train_y = rng.random((3, 1, 16, 16), dtype=np.float32)
    val_x = rng.random((2, 1, 8, 8), dtype=np.float32)
    val_y = rng.random((2, 1, 16, 16), dtype=np.float32)
    arguments = _arguments(tmp_path / "run", train_x, train_y, val_x, val_y)
    train_model(**arguments, stop_after_updates=2, input_fingerprint={"protocol": "a"})

    with pytest.raises(ValueError, match="fingerprint"):
        train_model(**arguments, resume=True, input_fingerprint={"protocol": "b"})


def test_noisy_supervision_checkpoint_selection_needs_only_noisy_validation_targets(tmp_path: Path):
    rng = np.random.default_rng(25)
    train_x = rng.random((3, 1, 8, 8), dtype=np.float32)
    train_y = rng.random((3, 1, 16, 16), dtype=np.float32)
    val_x = rng.random((2, 1, 8, 8), dtype=np.float32)
    noisy_val_y = rng.random((2, 1, 16, 16), dtype=np.float32)
    arguments = _arguments(tmp_path / "noisy", train_x, train_y, val_x, noisy_val_y)
    arguments["loss_name"] = "noisy_mse"
    arguments["selection_rule"] = "loss"

    result = train_model(**arguments)

    assert result["status"] == "complete"
    assert result["selection_target_role"] == "noisy_validation_target"


def test_checkpoint_contract_loads_strictly_and_rejects_other_architecture(tmp_path: Path):
    rng = np.random.default_rng(29)
    train_x = rng.random((2, 1, 8, 8), dtype=np.float32)
    train_y = rng.random((2, 1, 16, 16), dtype=np.float32)
    val_x = rng.random((1, 1, 8, 8), dtype=np.float32)
    val_y = rng.random((1, 1, 16, 16), dtype=np.float32)
    run_dir = tmp_path / "run"
    train_model(**_arguments(run_dir, train_x, train_y, val_x, val_y))

    load_model_checkpoint(run_dir / "best.pt", build_phase_k_model("direct_hr", features=4, blocks=1))
    with pytest.raises(RuntimeError):
        load_model_checkpoint(run_dir / "best.pt", build_phase_k_model("direct_hr", features=8, blocks=1))


def test_amp_scaler_policy_is_explicit_and_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(33)
    train_x = rng.random((2, 1, 8, 8), dtype=np.float32)
    train_y = rng.random((2, 1, 16, 16), dtype=np.float32)
    val_x = rng.random((1, 1, 8, 8), dtype=np.float32)
    val_y = rng.random((1, 1, 16, 16), dtype=np.float32)
    arguments = _arguments(tmp_path / "scaler_policy", train_x, train_y, val_x, val_y)
    arguments.update({
        "updates": 1,
        "selection_every": 1,
        "checkpoint_every": 1,
        "amp_scaler_init_scale": 4096.0,
        "amp_scaler_growth_interval": 1_000_000,
    })

    captured: dict[str, object] = {}
    original_scaler = torch.amp.GradScaler

    def recording_scaler(*args, **kwargs):
        captured.update(kwargs)
        return original_scaler(*args, **kwargs)

    monkeypatch.setattr(phase_k_training.torch.amp, "GradScaler", recording_scaler)
    result = train_model(**arguments)

    config = __import__("json").loads((arguments["run_dir"] / "config.json").read_text(encoding="utf-8"))
    assert result["status"] == "complete"
    assert captured["init_scale"] == 4096.0
    assert captured["growth_interval"] == 1_000_000
    assert config["amp_scaler"] == {
        "enabled": False,
        "init_scale": 4096.0,
        "growth_interval": 1_000_000,
    }
