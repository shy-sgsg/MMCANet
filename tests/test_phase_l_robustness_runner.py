from __future__ import annotations

import json

import pytest

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_robustness_runner import (
    _condition_levels,
    _per_group_conditions,
    run_phase_l_l4_training_modes,
)
import scripts.phase_l_robustness_runner as robustness_runner


def test_l4_looks_factor_preserves_integer_contract_and_correlation_axes():
    looks = _condition_levels(12, "looks", 23)
    assert all(type(value) is int for value in looks)
    assert set(looks) == {1, 2, 4, 8}

    input_reference = _per_group_conditions(4, "input_reference_noise_correlation", 29)
    assert input_reference["reference_noise_correlation"] == [
        value**2 for value in input_reference["input_reference_noise_correlation"]
    ]
    reference_reference = _per_group_conditions(4, "reference_noise_correlation", 31)
    assert set(reference_reference) == {"reference_noise_correlation"}


def test_l4_cpu_micro_screen_trains_freezes_and_evaluates_all_modes(tmp_path):
    output = tmp_path / "l4-micro"
    result = run_phase_l_l4_training_modes(
        output_dir=output,
        architecture="Direct-HR",
        factor="looks",
        seed=73,
        updates=1,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        train_group_ids=phase_l_group_ids("train")[:2],
        development_group_ids=phase_l_group_ids("development")[:2],
    )

    expected = ["fixed_s73", "random_s73", "conditioned_s73", "rrns_s73"]
    assert result["status"] == "complete"
    assert result["completed_modes"] == expected
    assert result["test_set_accessed"] is False and result["test_set_used"] is False
    results = json.loads((output / "matrix_results.json").read_text(encoding="utf-8"))
    assert [item["run_id"] for item in results] == expected
    assert all(item["development_evaluation"]["group_count"] == 2 for item in results)
    assert all((output / "runs" / run_id / "checkpoint_freeze.json").is_file() for run_id in expected)


def test_l4_refuses_existing_output_before_materializing_data(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    output.mkdir()

    def should_not_build(*args, **kwargs):
        raise AssertionError("输出路径检查必须先于数据物化")

    monkeypatch.setattr(robustness_runner, "build_phase_l_role_arrays", should_not_build)
    with pytest.raises(FileExistsError):
        run_phase_l_l4_training_modes(
            output_dir=output,
            architecture="Direct-HR",
            factor="looks",
            seed=1,
            updates=1,
            batch_size=1,
            device="cpu",
        )
