from __future__ import annotations

import json
import csv

import numpy as np

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_l4_screen_v3 import (
    FACTOR_LEVELS,
    _condition_vector,
    balanced_factor_values,
    build_l4_bank,
    run_phase_l_l4_screen_v3,
)


def test_l4_v3_input_psf_isolated_from_reference_and_clean_target():
    group_id = phase_l_group_ids("development_l4")[0]
    low = build_l4_bank(
        "development_l4", factor="psf_sigma", factor_values=[0.5], group_ids=[group_id]
    )
    high = build_l4_bank(
        "development_l4", factor="psf_sigma", factor_values=[1.2], group_ids=[group_id]
    )
    assert not np.array_equal(low["input_lr"], high["input_lr"])
    np.testing.assert_array_equal(low["clean_hr"], high["clean_hr"])
    np.testing.assert_array_equal(low["noisy_reference_hr"], high["noisy_reference_hr"])
    np.testing.assert_allclose(low["condition_vectors"][:, 1], [0.5 / 1.2])
    assert np.count_nonzero(low["condition_vectors"][:, [0, 2, 3, 4, 5, 6, 7]]) == 0


def test_l4_v3_reference_shift_does_not_change_input_and_is_hidden_from_conditioner():
    group_id = phase_l_group_ids("development_l4")[8]
    nominal = build_l4_bank(
        "development_l4", factor="shift_px", factor_values=[0.0], group_ids=[group_id]
    )
    shifted = build_l4_bank(
        "development_l4", factor="shift_px", factor_values=[1.0], group_ids=[group_id]
    )
    np.testing.assert_array_equal(nominal["input_lr"], shifted["input_lr"])
    np.testing.assert_array_equal(nominal["clean_hr"], shifted["clean_hr"])
    assert not np.array_equal(nominal["noisy_reference_hr"], shifted["noisy_reference_hr"])
    assert np.count_nonzero(shifted["condition_vectors"]) == 0
    assert np.count_nonzero(_condition_vector("reference_noise_correlation", 0.6)) == 0


def test_l4_v3_input_looks_sweep_keeps_reference_looks_and_noise_fixed():
    group_id = phase_l_group_ids("development_l4")[16]
    one_look = build_l4_bank(
        "development_l4", factor="looks", factor_values=[1], group_ids=[group_id]
    )
    eight_looks = build_l4_bank(
        "development_l4", factor="looks", factor_values=[8], group_ids=[group_id]
    )
    assert not np.array_equal(one_look["input_lr"], eight_looks["input_lr"])
    np.testing.assert_array_equal(one_look["noisy_reference_hr"], eight_looks["noisy_reference_hr"])
    assert one_look["conditions_per_group"][0]["reference_looks"] == 4
    assert eight_looks["conditions_per_group"][0]["reference_looks"] == 4
    np.testing.assert_allclose(one_look["condition_vectors"][:, 0], [1 / 8])
    np.testing.assert_allclose(eight_looks["condition_vectors"][:, 0], [1.0])


def test_l4_v3_input_reference_correlation_holds_reference_pair_correlation_feasible():
    group_id = phase_l_group_ids("development_l4")[24]
    bank = build_l4_bank(
        "development_l4", factor="input_reference_noise_correlation", factor_values=[0.6],
        group_ids=[group_id],
    )
    conditions = bank["conditions_per_group"][0]
    assert conditions["input_reference_noise_correlation"] == 0.6
    assert conditions["reference_noise_correlation"] == 0.36
    assert conditions["input_reference_noise_correlation"] ** 2 <= conditions["reference_noise_correlation"]
    assert np.count_nonzero(bank["condition_vectors"]) == 0


def test_l4_v3_factor_assignments_are_balanced_and_repeatable():
    ids = phase_l_group_ids("train")[:20]
    first = balanced_factor_values("train", "looks", seed=43, group_ids=ids)
    second = balanced_factor_values("train", "looks", seed=43, group_ids=ids)
    assert first == second
    assert sorted(first) == sorted([1, 2, 4, 8] * 5)
    assert set(FACTOR_LEVELS) == {
        "looks", "psf_sigma", "intensity_scale", "input_noise_spatial_sigma",
        "input_reference_noise_correlation", "reference_noise_correlation", "shift_px",
        "local_change_fraction",
    }


def test_l4_v3_cpu_micro_matrix_freezes_all_arms_without_opening_eval(tmp_path):
    train_ids = phase_l_group_ids("train")[:2]
    development_ids = phase_l_group_ids("development_l4")[:2]
    output = tmp_path / "l4-v3-micro"
    status = run_phase_l_l4_screen_v3(
        output_dir=output,
        seed=93,
        updates=1,
        batch_size=2,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        train_group_ids=train_ids,
        development_group_ids=development_ids,
    )
    result = json.loads((output / "matrix_results.json").read_text(encoding="utf-8"))
    assert status["status"] == "development_screen_complete_combination_unselected"
    assert len(result["arms"]) == 25
    assert len(status["completed_arms"]) == 25
    assert status["test_set_accessed"] is False
    assert status["evaluation_l4_accessed"] is False
    assert status["l6_evaluation_accessed"] is False
    assert status["stress_accessed"] is False
    assert (output / "development_factor_screen/per_group_metrics.csv").is_file()
    assert (output / "development_factor_screen/reference_target_diagnostics.csv").is_file()
    assert all((output / "runs" / arm["run_id"] / "checkpoint_freeze.json").is_file()
               for arm in result["arms"])
    with (output / "development_factor_screen/per_group_metrics.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    target_rows = [row for row in rows if row["factor"] == "shift_px"]
    assert len(target_rows) == 4 * len(development_ids)
    assert {row["factor_level"] for row in target_rows} == {"training_range"}
