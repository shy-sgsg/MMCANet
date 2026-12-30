from __future__ import annotations

import csv
import json

import pytest
import torch
from torch import nn

from scripts.phase_l_training import (
    PHASE_L_AMP_GROWTH_INTERVAL,
    PHASE_L_AMP_INIT_SCALE,
    _same_resume_environment,
    freeze_phase_l_checkpoint,
    load_phase_l_checkpoint,
    select_reference_targets,
    train_phase_l_stage,
)


class _TinyRestorer(nn.Module):
    def __init__(self, channels: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, values):
        return self.conv(values)


def test_resume_environment_ignores_volatile_git_dirty_counts_but_checks_hardware_software():
    saved = {
        "torch": "2.8.0",
        "gpu": "RTX 3050",
        "git_commit": "abc123",
        "git_dirty": True,
        "git_dirty_entries": 4,
    }
    resumed = {**saved, "git_dirty": True, "git_dirty_entries": 27}
    changed_cuda = {**resumed, "cuda_build": "13.0"}

    assert _same_resume_environment(saved, resumed)
    assert not _same_resume_environment(saved, changed_cuda)


def test_fixed_and_dynamic_reference_target_policies_are_distinct_and_reproducible():
    bank = torch.tensor(
        [[[[[0.0]]], [[[2.0]]], [[[4.0]]], [[[6.0]]]]],
        dtype=torch.float32,
    )
    indices = torch.tensor([0], dtype=torch.int64)
    fixed = select_reference_targets(
        bank,
        indices,
        reference_count=2,
        target_strategy="fixed_reference_mean",
    )
    generator_a = torch.Generator().manual_seed(29)
    generator_b = torch.Generator().manual_seed(29)
    dynamic_a = select_reference_targets(
        bank,
        indices,
        reference_count=1,
        target_strategy="dynamic_reference_mean",
        generator=generator_a,
    )
    dynamic_b = select_reference_targets(
        bank,
        indices,
        reference_count=1,
        target_strategy="dynamic_reference_mean",
        generator=generator_b,
    )

    assert fixed.item() == 1.0
    assert dynamic_a.item() in {0.0, 2.0, 4.0, 6.0}
    assert dynamic_a.item() != 3.0
    assert torch.equal(dynamic_a, dynamic_b)


def test_training_stage_writes_reproducible_run_and_strict_checkpoint(tmp_path):
    torch.manual_seed(5)
    inputs = torch.rand((4, 1, 8, 8), dtype=torch.float32)
    references = torch.stack(
        [
            torch.full((4, 1, 8, 8), 0.3),
            torch.full((4, 1, 8, 8), 0.5),
        ],
        dim=1,
    )
    selection_inputs = torch.rand((3, 1, 8, 8), dtype=torch.float32)
    selection_targets = torch.full((3, 1, 8, 8), 0.4, dtype=torch.float32)
    model = _TinyRestorer()
    run_dir = tmp_path / "run"

    result = train_phase_l_stage(
        run_dir=run_dir,
        model=model,
        train_inputs=inputs,
        train_reference_bank=references,
        selection_inputs=selection_inputs,
        selection_targets=selection_targets,
        seed=19,
        updates=3,
        batch_size=2,
        learning_rate=0.01,
        scale_factor=1,
        target_strategy="fixed_reference_mean",
        reference_count=2,
        training_target_role="noisy_reference_mean",
        selection_target_role="clean_development_reference",
        selection_every=1,
        checkpoint_every=1,
        log_every=1,
        device="cpu",
        use_amp=False,
        input_fingerprint={"split": "virtual", "test_set_accessed": False, "test_set_used": False},
    )

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    with (run_dir / "train_log.csv").open(newline="", encoding="utf-8") as stream:
        train_rows = list(csv.DictReader(stream))
    with (run_dir / "selection_log.csv").open(newline="", encoding="utf-8") as stream:
        selection_rows = list(csv.DictReader(stream))

    assert result["status"] == "complete"
    assert result["completed_updates"] == 3
    assert manifest["status"] == "complete"
    assert manifest["test_set_accessed"] is False and manifest["test_set_used"] is False
    assert manifest["training_target_role"] == "noisy_reference_mean"
    assert manifest["selection_target_role"] == "clean_development_reference"
    assert config["input_fingerprint_sha256"] == manifest["input_fingerprint_sha256"]
    assert config["amp_scaler_init_scale"] is None
    assert config["amp_scaler_growth_interval"] is None
    assert len(train_rows) == 3 and len(selection_rows) == 3
    assert (run_dir / "checkpoints/best.pt").is_file()
    assert (run_dir / "checkpoints/last.pt").is_file()
    assert (run_dir / "checkpoints/resume_state.pt").is_file()
    freeze = freeze_phase_l_checkpoint(run_dir)
    assert freeze["checkpoint_sha256"] == manifest["checkpoint_sha256"]["best.pt"]

    restored = _TinyRestorer()
    loaded = load_phase_l_checkpoint(run_dir / "checkpoints/best.pt", restored, strict=True)
    assert loaded["step"] in {1, 2, 3}


def test_cuda_amp_scaler_scale_remains_fixed_through_maximum_matrix_budget():
    assert PHASE_L_AMP_INIT_SCALE == 4096.0
    assert PHASE_L_AMP_GROWTH_INTERVAL > 30_000


def test_checkpoint_loader_fails_closed_on_model_shape_mismatch(tmp_path):
    source = _TinyRestorer(channels=1)
    destination = _TinyRestorer(channels=2)
    checkpoint = tmp_path / "best.pt"
    torch.save({"model_state_dict": source.state_dict(), "step": 1}, checkpoint)

    with pytest.raises(RuntimeError):
        load_phase_l_checkpoint(checkpoint, destination, strict=True)


def test_training_stage_refuses_to_overwrite_an_existing_run_directory(tmp_path):
    run_dir = tmp_path / "existing"
    run_dir.mkdir()

    with pytest.raises(FileExistsError):
        train_phase_l_stage(
            run_dir=run_dir,
            model=_TinyRestorer(),
            train_inputs=torch.zeros((1, 1, 8, 8)),
            train_reference_bank=torch.zeros((1, 1, 1, 8, 8)),
            selection_inputs=torch.zeros((1, 1, 8, 8)),
            selection_targets=torch.zeros((1, 1, 8, 8)),
            seed=1,
            updates=1,
            batch_size=1,
            learning_rate=1e-3,
            scale_factor=1,
            target_strategy="fixed_reference_mean",
            reference_count=1,
            training_target_role="clean_reference",
            selection_target_role="clean_development_reference",
            device="cpu",
            use_amp=False,
            input_fingerprint={},
        )


def test_training_stage_resume_matches_uninterrupted_cpu_run(tmp_path):
    torch.manual_seed(41)
    initial = _TinyRestorer()
    initial_state = {key: value.detach().clone() for key, value in initial.state_dict().items()}
    inputs = torch.rand((5, 1, 8, 8), dtype=torch.float32)
    references = torch.stack(
        [torch.full((5, 1, 8, 8), 0.2), torch.full((5, 1, 8, 8), 0.6)], dim=1
    )
    selection_inputs = torch.rand((3, 1, 8, 8), dtype=torch.float32)
    selection_targets = torch.full((3, 1, 8, 8), 0.4, dtype=torch.float32)

    def run(run_dir, *, resume=False, stop_after_updates=None):
        model = _TinyRestorer()
        model.load_state_dict(initial_state, strict=True)
        return train_phase_l_stage(
            run_dir=run_dir,
            model=model,
            train_inputs=inputs,
            train_reference_bank=references,
            selection_inputs=selection_inputs,
            selection_targets=selection_targets,
            seed=73,
            updates=4,
            batch_size=2,
            learning_rate=0.01,
            scale_factor=1,
            target_strategy="dynamic_reference_mean",
            reference_count=1,
            training_target_role="dynamic_noisy_reference",
            selection_target_role="clean_development_reference",
            selection_every=1,
            checkpoint_every=1,
            log_every=1,
            device="cpu",
            use_amp=False,
            input_fingerprint={"split": "resume-virtual"},
            resume=resume,
            stop_after_updates=stop_after_updates,
        )

    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    uninterrupted = run(uninterrupted_dir)
    paused = run(resumed_dir, stop_after_updates=2)
    resumed = run(resumed_dir, resume=True)

    uninterrupted_checkpoint = load_phase_l_checkpoint(
        uninterrupted_dir / "checkpoints/best.pt", _TinyRestorer(), strict=True
    )
    resumed_checkpoint = load_phase_l_checkpoint(
        resumed_dir / "checkpoints/best.pt", _TinyRestorer(), strict=True
    )
    assert paused["status"] == "paused" and paused["completed_updates"] == 2
    assert resumed["status"] == "complete" and resumed["completed_updates"] == 4
    assert uninterrupted["best_step"] == resumed["best_step"]
    for name, value in uninterrupted_checkpoint["model_state_dict"].items():
        assert torch.equal(value, resumed_checkpoint["model_state_dict"][name])
