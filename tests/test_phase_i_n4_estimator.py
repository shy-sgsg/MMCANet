import torch
import pytest

from experiments.phase_i_structure_speckle_20261202_code import phase_i_n4_estimator as estimator
from experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_estimator import FEATURE_NAMES, LookEstimator, extract_features


def test_observation_feature_contract_is_finite_and_batched():
    observation = torch.full((2, 1, 16, 16), 0.3, dtype=torch.float32)
    features = extract_features(observation)
    assert features.shape == (2, len(FEATURE_NAMES))
    assert torch.isfinite(features).all()


def test_look_estimator_returns_one_log_look_per_observation():
    model = LookEstimator()
    output = model(torch.zeros(5, len(FEATURE_NAMES)))
    assert output.shape == (5,)
    assert torch.isfinite(output).all()


def test_screen_noise_manifest_uses_protocol_record_and_manifest_replicate():
    validate = getattr(estimator, "validate_screen_noise_manifest", None)
    assert callable(validate), "Screen noise manifest validator is required"
    protocol_record = {"bank_path": "noise.npy", "bank_sha256": "a" * 64}
    manifest = {
        "role": "i1_screen_v2",
        "replicate": 1,
        "bank_path": "noise.npy",
        "bank_sha256": "a" * 64,
        "group_ids": [10, 11],
        "looks_levels": [1, 2],
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    validate(manifest, protocol_record, 1, [10, 11], [1, 2])
    with pytest.raises(ValueError, match="replicate"):
        validate({**manifest, "replicate": 2}, protocol_record, 1, [10, 11], [1, 2])


def test_screen_noise_input_records_are_numbered_by_protocol_order():
    records = [
        {"bank_path": "noise_1.npy", "bank_sha256": "a" * 64, "manifest_path": "noise_1.json", "manifest_sha256": "b" * 64},
        {"bank_path": "noise_2.npy", "bank_sha256": "c" * 64, "manifest_path": "noise_2.json", "manifest_sha256": "d" * 64},
    ]
    assert estimator.screen_noise_input_files(records) == {
        "screen_noise_rep01_bank": {"path": "noise_1.npy", "sha256": "a" * 64},
        "screen_noise_rep02_bank": {"path": "noise_2.npy", "sha256": "c" * 64},
        "screen_noise_rep01_manifest": {"path": "noise_1.json", "sha256": "b" * 64},
        "screen_noise_rep02_manifest": {"path": "noise_2.json", "sha256": "d" * 64},
    }
