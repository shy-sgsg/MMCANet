from __future__ import annotations

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_swinir import (
    build_swinir_evaluation_protocol,
    build_swinir_screen_protocol,
    build_swinir_training_config,
)


def _dataset(role: str = "i1_screen_v2", count: int = 512) -> dict[str, object]:
    return {
        "role": role,
        "group_ids": list(range(140000000, 140000000 + count)),
        "looks": [1, 2, 3, 4, 6, 8],
        "scene_bank_sha256": "a" * 64,
        "scene_manifest_sha256": "b" * 64,
        "noise_replicates": {
            1: {"noise_bank_sha256": "c" * 64, "noise_manifest_sha256": "d" * 64},
            2: {"noise_bank_sha256": "e" * 64, "noise_manifest_sha256": "f" * 64},
            3: {"noise_bank_sha256": "0" * 64, "noise_manifest_sha256": "1" * 64},
        },
    }


def _protocol(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "protocol_id": "phase_i_i5_swinir_screen_v1",
        "dataset": _dataset(),
        "training_seeds": [202612101, 202612102, 202612103],
        "training_updates": 5000,
        "source_sha256": {"phase_i_training.py": "2" * 64},
    }
    values.update(overrides)
    return build_swinir_screen_protocol(**values)


def test_swinir_screen_protocol_freezes_three_seeds_and_non_final_screen() -> None:
    result = _protocol()
    assert result["status"] == "FROZEN_BEFORE_SWINIR_TRAINING"
    assert result["phase"] == "I5-SWINIR-SCREEN"
    assert result["training"]["updates"] == 5000
    assert result["training"]["train_count"] == 8192
    assert result["screen"]["dataset"]["role"] == "i1_screen_v2"
    assert result["screen"]["dataset"]["noise_replicates"]["3"]["noise_bank_sha256"] == "0" * 64
    assert result["selection_or_model_choice"] is True
    assert result["test_set_accessed"] is False
    assert result["test_set_used"] is False
    assert result["historical_phase_g_or_h_evaluation_payload_accessed"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": _dataset(role="i1_final_v2")},
        {"dataset": _dataset(count=511)},
        {"training_seeds": [202612101, 202612101, 202612103]},
        {"training_seeds": [202612101, 202612102]},
        {"training_updates": 0},
        {"dataset": {**_dataset(), "noise_replicates": {1: {"noise_bank_sha256": "c" * 64}}}},
    ],
)
def test_swinir_screen_protocol_rejects_ineligible_inputs(changes: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        _protocol(**changes)


def test_swinir_training_config_binds_frozen_protocol_and_seed() -> None:
    protocol = _protocol()
    config = build_swinir_training_config(
        seed=202612102,
        name="i5_swinir_screen_seed202612102_5000",
        protocol_path="protocols/mmcanet_phase_i/phase_i_i5_swinir_screen_v1.json",
        protocol_sha256="3" * 64,
    )
    assert protocol["training"]["seeds"] == [202612101, 202612102, 202612103]
    assert config["model_name"] == "swinir"
    assert config["seed"] == 202612102
    assert config["updates"] == 5000
    assert config["protocol_sha256"] == "3" * 64
    assert config["train_role"] == "i1_train_v2"
    assert config["online_noise"] is True
    assert config["test_set_used"] is False


def test_swinir_evaluation_protocol_binds_one_seed_and_fixed_screen_replicate() -> None:
    template = {
        "protocol_id": "phase_i_i5_edsr40k_screen_addendum_rep01_v2",
        "dataset": {
            "role": "i1_screen_v2",
            "group_ids": list(range(140000000, 140000512)),
            "looks": [1, 2, 3, 4, 6, 8],
            "scene_bank_sha256": "a" * 64,
            "scene_manifest_sha256": "b" * 64,
            "noise_bank_sha256": "c" * 64,
            "noise_manifest_sha256": "d" * 64,
        },
        "screen_noise_replicate": 1,
        "models": [{"model_id": "D3_EDSR_40K"}],
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    result = build_swinir_evaluation_protocol(
        template=template,
        model_id="SwinIR_seed202612101",
        run_dir="experiments/phase_i_structure_speckle_20261202_run02/runs/i5_swinir_screen_seed202612101_5000",
        seed=202612101,
        noise_replicate=1,
        output_root="experiments/phase_i_structure_speckle_20261202_run02/runs/i5_swinir_eval_seed202612101_rep01",
        source_sha256={"phase_i_protocol_evaluator.py": "e" * 64},
        training_evidence={
            "training_manifest_sha256": "2" * 64,
            "effective_config_sha256": "3" * 64,
            "runtime_sha256": "4" * 64,
            "checkpoint_sha256": "5" * 64,
            "training_protocol_sha256": "6" * 64,
        },
    )
    assert result["status"] == "FROZEN_BEFORE_SCREEN_EVALUATION"
    assert len(result["models"]) == 1
    assert result["models"][0]["model_id"] == "SwinIR_seed202612101"
    assert result["models"][0]["model_name"] == "swinir"
    assert result["models"][0]["training_manifest_sha256"] == "2" * 64
    assert result["models"][0]["checkpoint_sha256"] == "5" * 64
    assert result["screen_noise_replicate"] == 1
    assert result["training_seed"] == 202612101
    assert result["dataset"]["noise_bank_sha256"] == "c" * 64
    assert result["selection_or_model_choice"] is True
    assert result["test_set_accessed"] is False
    assert result["test_set_used"] is False


def test_swinir_evaluation_protocol_rejects_final_and_mismatched_replicate() -> None:
    template = {
        "protocol_id": "phase_i_i5_edsr40k_screen_addendum_rep01_v2",
        "dataset": {"role": "i1_final_v2", "group_ids": [1]},
        "screen_noise_replicate": 1,
        "models": [],
        "test_set_accessed": False,
        "test_set_used": False,
    }
    with pytest.raises(ValueError):
        build_swinir_evaluation_protocol(
            template=template,
            model_id="SwinIR_seed202612101",
            run_dir="some/run",
            seed=202612101,
            noise_replicate=2,
            output_root="some/output",
            source_sha256={"source.py": "e" * 64},
            training_evidence={
                "training_manifest_sha256": "2" * 64,
                "effective_config_sha256": "3" * 64,
                "runtime_sha256": "4" * 64,
                "checkpoint_sha256": "5" * 64,
                "training_protocol_sha256": "6" * 64,
            },
        )
