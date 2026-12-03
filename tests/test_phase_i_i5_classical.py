import importlib
import importlib.util

import pytest
import torch
import numpy as np


def test_bicubic_and_lee_baselines_preserve_constant_fields_and_x2_shape():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical"
    assert importlib.util.find_spec(module_name) is not None, "I5 classical baseline adapters are required"
    baselines = importlib.import_module(module_name)
    image = torch.full((2, 1, 8, 10), 0.25, dtype=torch.float32)
    for model in (baselines.BicubicX2(), baselines.LeeBicubicX2(look=4)):
        prediction = model(image)
        assert prediction.shape == (2, 1, 16, 20)
        assert torch.isfinite(prediction).all()
        assert torch.allclose(prediction, torch.full_like(prediction, 0.25), atol=1e-6)


def test_lee_baseline_requires_positive_known_look():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical"
    assert importlib.util.find_spec(module_name) is not None, "I5 classical baseline adapters are required"
    baselines = importlib.import_module(module_name)
    with pytest.raises(ValueError, match="positive look"):
        baselines.LeeBicubicX2(look=0)


def test_read_only_numpy_inputs_are_copied_before_torch_conversion():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical"
    baselines = importlib.import_module(module_name)
    source = np.arange(8, dtype=np.float64)
    source.flags.writeable = False
    prepared = baselines.writable_float32(source)
    assert prepared.dtype == np.float32
    assert prepared.flags.writeable
    assert not np.shares_memory(prepared, source)


def test_terminal_summary_reports_output_directory_in_chinese():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical"
    baselines = importlib.import_module(module_name)
    result = {"output_root": "runs/i5_classical_screen_addendum_rep01", "rows": 6144, "elapsed_s": 69.2, "protocol_sha256": "a" * 64}
    assert baselines.cli_summary(result) == {"输出目录": "runs/i5_classical_screen_addendum_rep01", "记录数": 6144, "耗时秒": 69.2, "协议SHA256": "a" * 64}


def test_classical_baseline_rejects_group_ids_from_non_screen_role():
    baselines = importlib.import_module("experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical")
    with pytest.raises(ValueError, match="registered Screen group IDs"):
        baselines.validate_screen_group_ids(list(range(120000000, 120000512)))


def test_classical_failure_record_discloses_all_data_access_flags():
    baselines = importlib.import_module("experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_classical")
    record = baselines.failure_record(RuntimeError("fixture failure"))
    for flag in (
        "test_set_accessed", "test_set_used",
        "historical_confirmation_payload_accessed", "historical_confirmation_payload_used",
        "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used",
    ):
        assert record[flag] is False
