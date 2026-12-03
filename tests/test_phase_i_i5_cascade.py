from __future__ import annotations

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_cascade import (
    build_cascade_evaluation_protocol,
    build_cascade_training_config,
    build_cascade_screen_protocol,
)


def _dataset(role: str = "i1_screen_v2") -> dict[str, object]:
    return {
        "role": role,
        "group_ids": list(range(140000000, 140000512)),
        "looks": [1, 2, 3, 4, 6, 8],
        "scene_bank_sha256": "a" * 64,
        "scene_manifest_sha256": "b" * 64,
        "noise_replicates": {
            str(rep): {"noise_bank_sha256": chr(98 + rep) * 64, "noise_manifest_sha256": chr(52 + rep) * 64}
            for rep in (1, 2, 3)
        },
    }


def test_cascade_screen_protocol_freezes_both_models_three_seeds_and_screen_only() -> None:
    protocol = build_cascade_screen_protocol(
        dataset=_dataset(),
        training_seeds=[202612201, 202612202, 202612203],
        training_data_sha256={"train_manifest": "c" * 64, "selection_manifest": "d" * 64},
        source_sha256={"phase_i_training.py": "e" * 64},
    )
    assert protocol["phase"] == "I5-CASCADE-SCREEN"
    assert protocol["training"]["updates"] == 5000
    assert protocol["training"]["seeds"] == [202612201, 202612202, 202612203]
    assert protocol["models"] == ["cascade_dn_sr", "cascade_sr_dn"]
    assert protocol["screen"]["dataset"]["role"] == "i1_screen_v2"
    assert protocol["selection_or_model_choice"] is True
    assert protocol["test_set_used"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": _dataset("i1_final_v2")},
        {"training_seeds": [202612201, 202612201, 202612203]},
        {"training_seeds": [202612201, 202612202]},
        {"training_data_sha256": {}},
    ],
)
def test_cascade_protocol_rejects_final_or_unbound_design(changes: dict[str, object]) -> None:
    inputs: dict[str, object] = {
        "dataset": _dataset(),
        "training_seeds": [202612201, 202612202, 202612203],
        "training_data_sha256": {"train_manifest": "c" * 64},
        "source_sha256": {"phase_i_training.py": "e" * 64},
    }
    inputs.update(changes)
    with pytest.raises(ValueError):
        build_cascade_screen_protocol(**inputs)


def test_cascade_training_config_selects_method_and_budget() -> None:
    config = build_cascade_training_config(
        model_name="cascade_dn_sr",
        seed=202612201,
        name="i5_cascade_dn_sr_seed202612201_5000",
        protocol_path="protocols/mmcanet_phase_i/phase_i_i5_cascade_screen_v1.json",
        protocol_sha256="f" * 64,
        updates=5000,
    )
    assert config["model_name"] == "cascade_dn_sr"
    assert config["updates"] == 5000
    assert config["train_count"] == 8192
    assert config["online_noise"] is True
    assert config["test_set_used"] is False


def test_cascade_evaluation_binds_checkpoint_assets_and_screen_role() -> None:
    template = {
        "dataset": _dataset(),
        "screen_noise_replicate": 2,
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    hashes = {name: "1" * 64 for name in (
        "training_manifest_sha256", "effective_config_sha256", "runtime_sha256", "checkpoint_sha256", "training_protocol_sha256"
    )}
    result = build_cascade_evaluation_protocol(
        template=template,
        model_name="cascade_dn_sr",
        model_id="Cascade_DN_SR_seed202612201",
        seed=202612201,
        run_dir="experiments/phase_i_structure_speckle_20261202_run02/runs/i5_cascade_dn_sr_seed202612201_5000",
        output_root="experiments/phase_i_structure_speckle_20261202_run02/runs/i5_cascade_dn_sr_eval_seed202612201_rep02_v1",
        source_sha256={"phase_i_protocol_evaluator.py": "2" * 64},
        training_evidence=hashes,
        noise_replicate=2,
    )
    assert result["models"][0]["model_name"] == "cascade_dn_sr"
    assert result["models"][0]["checkpoint_sha256"] == "1" * 64
    assert result["training_seed"] == 202612201
    assert result["test_set_used"] is False
