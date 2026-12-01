import pytest
import torch
from torch import nn
import numpy as np


def test_bicubic_and_lee_contracts_preserve_declared_shapes_and_domain():
    from experiments.phase_g_sar_jdsr_20261201.runner import bicubic_x2, lee_filter_intensity

    image = torch.full((2, 1, 16, 16), 0.4)
    upsampled = bicubic_x2(image)
    filtered = lee_filter_intensity(image[0, 0].numpy(), looks=4)

    assert upsampled.shape == (2, 1, 32, 32)
    assert torch.allclose(upsampled, 0.4 * torch.ones_like(upsampled), atol=1e-6)
    assert filtered.shape == (16, 16)
    assert filtered.dtype.name == "float32"
    assert torch.isfinite(torch.from_numpy(filtered)).all()
    with pytest.raises(ValueError):
        bicubic_x2(torch.rand(1, 3, 16, 16))
    with pytest.raises(ValueError):
        lee_filter_intensity(image[0, 0].numpy(), looks=2)


def test_run_directory_and_checkpoint_are_fail_closed(tmp_path):
    from experiments.phase_g_sar_jdsr_20261201.runner import create_unique_run_dir, save_checkpoint_new

    run_dir = create_unique_run_dir(tmp_path / "run_a")
    assert run_dir.is_dir()
    with pytest.raises(FileExistsError):
        create_unique_run_dir(run_dir)
    checkpoint = run_dir / "state.pt"
    save_checkpoint_new(checkpoint, {"value": torch.tensor([1.0])})
    with pytest.raises(FileExistsError):
        save_checkpoint_new(checkpoint, {"value": torch.tensor([2.0])})


def test_runner_rejects_protected_payload_flags_and_nonfinite_data():
    from experiments.phase_g_sar_jdsr_20261201.runner import validate_run_metadata

    metadata = {
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "confirmation_payload_used": False,
    }
    validate_run_metadata(metadata)
    with pytest.raises(ValueError):
        validate_run_metadata({**metadata, "test_set_accessed": True})
    with pytest.raises(ValueError):
        validate_run_metadata({**metadata, "confirmation_payload_used": True})


def _small_model():
    return nn.Sequential(nn.Conv2d(1, 1, kernel_size=1))


def test_training_resume_matches_uninterrupted_and_records_cost(tmp_path):
    from experiments.phase_g_sar_jdsr_20261201.runner import fit_supervised

    inputs = torch.linspace(0.0, 1.0, 8 * 1 * 8 * 8).reshape(8, 1, 8, 8)
    targets = (0.7 * inputs + 0.1).clamp(0.0, 1.0)
    config = {
        "updates": 6,
        "batch_size": 4,
        "learning_rate": 0.01,
        "eval_every": 3,
        "seed": 21,
        "config_hash": "frozen-config-v1",
    }

    torch.manual_seed(84)
    uninterrupted = _small_model()
    full = fit_supervised(
        uninterrupted,
        inputs,
        targets,
        selection_inputs=inputs,
        selection_targets=targets,
        config=config,
    )

    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    torch.manual_seed(84)
    first_half = _small_model()
    partial = fit_supervised(
        first_half,
        inputs,
        targets,
        selection_inputs=inputs,
        selection_targets=targets,
        config={**config, "updates": 3},
        checkpoint_dir=checkpoint_dir,
        run_key="resume_case",
    )
    torch.manual_seed(1)
    resumed_model = _small_model()
    resumed = fit_supervised(
        resumed_model,
        inputs,
        targets,
        selection_inputs=inputs,
        selection_targets=targets,
        config=config,
        checkpoint_dir=checkpoint_dir,
        run_key="resume_case_continued",
        resume_from=partial["latest_checkpoint"],
    )

    assert full["updates"] == resumed["updates"] == 6
    assert full["parameter_count"] == resumed["parameter_count"]
    assert full["elapsed_seconds"] >= 0.0
    assert full["best_selection_psnr_db"] == pytest.approx(resumed["best_selection_psnr_db"])
    for left, right in zip(uninterrupted.parameters(), resumed_model.parameters()):
        assert torch.allclose(left, right, atol=1e-7, rtol=0.0)
    assert partial["latest_checkpoint"].is_file()


def test_resume_refuses_config_hash_mismatch(tmp_path):
    from experiments.phase_g_sar_jdsr_20261201.runner import fit_supervised

    inputs = torch.rand(4, 1, 8, 8)
    targets = torch.rand_like(inputs)
    model = _small_model()
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    saved = fit_supervised(
        model,
        inputs,
        targets,
        selection_inputs=inputs,
        selection_targets=targets,
        config={
            "updates": 2,
            "batch_size": 2,
            "learning_rate": 0.001,
            "eval_every": 1,
            "seed": 5,
            "config_hash": "config-a",
        },
        checkpoint_dir=checkpoint_dir,
        run_key="mismatch",
    )
    with pytest.raises(ValueError, match="config hash"):
        fit_supervised(
            _small_model(),
            inputs,
            targets,
            selection_inputs=inputs,
            selection_targets=targets,
            config={
                "updates": 3,
                "batch_size": 2,
                "learning_rate": 0.001,
                "eval_every": 1,
                "seed": 5,
                "config_hash": "config-b",
            },
            checkpoint_dir=checkpoint_dir,
            run_key="mismatch_continued",
            resume_from=saved["latest_checkpoint"],
        )


def test_group_evaluator_preserves_order_and_rejects_resized_predictions(tmp_path):
    from experiments.phase_g_sar_jdsr_20261201.runner import evaluate_group_set, write_csv_new

    references = torch.full((2, 1, 18, 18), 0.4)
    inputs = torch.full((2, 1, 9, 9), 0.4)
    data = {
        "group_ids": (33, 7),
        "role": "diagnostic",
        "scene_types": ("continuous_geometry", "piecewise_regions"),
        "y": inputs,
        "x": references,
    }
    rows = evaluate_group_set(
        data,
        looks=4,
        predictors={"fixed": lambda _values: np.full((2, 18, 18), 0.4, dtype=np.float32)},
    )
    assert [row["group_id"] for row in rows] == [33, 7]
    assert rows[0]["role"] == "diagnostic"
    assert rows[0]["psnr_db"] > 100.0
    result_path = write_csv_new(tmp_path / "metrics.csv", rows)
    assert result_path.is_file()
    with pytest.raises(FileExistsError):
        write_csv_new(result_path, rows)
    with pytest.raises(ValueError, match="unexpected shape"):
        evaluate_group_set(
            data,
            looks=4,
            predictors={"bad_resize": lambda _values: np.full((2, 19, 18), 0.4, dtype=np.float32)},
        )


def test_baseline_entrypoint_imports_and_exposes_run():
    from experiments.phase_g_sar_jdsr_20261201 import run_baselines

    assert callable(run_baselines.run)
