import importlib
import importlib.util

import numpy as np
import torch


def test_estimated_condition_uses_observation_estimate_not_oracle_look():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_restoration"
    assert importlib.util.find_spec(module_name) is not None, "N4 blind-restoration evaluation module is required"
    module = importlib.import_module(module_name)

    class FixedEstimator(torch.nn.Module):
        def forward(self, features):
            return torch.zeros(features.shape[0], device=features.device)

    class LookEchoModel(torch.nn.Module):
        def forward(self, observation, looks):
            scaled = observation * looks.reshape(-1, 1, 1, 1)
            return torch.nn.functional.interpolate(scaled, scale_factor=2, mode="nearest")

    observation = torch.ones((2, 1, 16, 16), dtype=torch.float32)
    true_looks = torch.tensor([4.0, 8.0])
    feature_mean = torch.zeros(8)
    feature_std = torch.ones(8)
    outputs, estimated_looks = module.conditioned_batch_predictions(
        LookEchoModel(),
        FixedEstimator(),
        observation,
        true_looks,
        feature_mean,
        feature_std,
    )

    assert torch.allclose(estimated_looks, torch.ones(2))
    assert torch.allclose(outputs["N3_oracle"], torch.tensor([4.0, 8.0]).view(2, 1, 1, 1).expand_as(outputs["N3_oracle"]))
    assert torch.allclose(outputs["N4_estimated"], torch.ones_like(outputs["N4_estimated"]))
    assert torch.allclose(outputs["N3_fixed_l4"], torch.full_like(outputs["N3_fixed_l4"], 4.0))
    assert torch.allclose(outputs["N3_wrong"], torch.tensor([2.0, 1.0]).view(2, 1, 1, 1).expand_as(outputs["N3_wrong"]))


def test_estimated_condition_batch_rejects_invalid_feature_statistics():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_restoration"
    module = importlib.import_module(module_name)

    class FixedEstimator(torch.nn.Module):
        def forward(self, features):
            return torch.zeros(features.shape[0], device=features.device)

    class LookEchoModel(torch.nn.Module):
        def forward(self, observation, looks):
            return observation * looks.reshape(-1, 1, 1, 1)

    observation = torch.ones((1, 1, 16, 16), dtype=torch.float32)
    with torch.no_grad():
        try:
            module.conditioned_batch_predictions(
                LookEchoModel(), FixedEstimator(), observation, torch.tensor([4.0]),
                torch.zeros(7), torch.ones(8),
            )
        except ValueError as exc:
            assert "feature_mean" in str(exc)
        else:
            raise AssertionError("invalid estimator feature statistics must fail closed")


def test_numpy_metadata_checkpoint_uses_a_restricted_weights_only_allowlist(tmp_path):
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_restoration"
    module = importlib.import_module(module_name)
    checkpoint_path = tmp_path / "local_estimator.pt"
    torch.save(
        {
            "state_dict": {"weight": torch.ones(1)},
            "feature_mean": np.zeros(8, dtype="float32"),
            "feature_std": np.ones(8, dtype="float32"),
        },
        checkpoint_path,
    )

    checkpoint = module._load_numpy_checkpoint_weights_only(checkpoint_path)

    assert checkpoint["feature_mean"].shape == (8,)
    assert checkpoint["feature_mean"].dtype.name == "float32"
    assert torch.equal(checkpoint["state_dict"]["weight"], torch.ones(1))


def test_model_file_manifest_converts_paths_to_repository_relative_strings(tmp_path):
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_restoration"
    module = importlib.import_module(module_name)
    record = module.serializable_model_file_record({
        "run_dir": module.REPO / "experiments" / "phase_i_example_run",
        "checkpoint_sha256": "a" * 64,
    })

    assert record == {"run_dir": "experiments/phase_i_example_run", "checkpoint_sha256": "a" * 64}
