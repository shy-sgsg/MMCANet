from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_l4_analysis_v3 import _select_combination_effects
from scripts.phase_l_l4_screen_v3 import PROTOCOL_PATH
from scripts import phase_l_l4_combination_v3 as combination


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2), encoding="utf-8")


def _screen_fixture(tmp_path, selected_factors):
    matrix = tmp_path / "screen"
    data_dir = matrix / "development_factor_screen"
    data_dir.mkdir(parents=True)
    train_ids = phase_l_group_ids("train")[:2]
    development_ids = phase_l_group_ids("development_l4")[:2]
    status_path = matrix / "matrix_status.json"
    results_path = matrix / "matrix_results.json"
    dataset_path = matrix / "dataset_manifest.json"
    metrics_path = data_dir / "per_group_metrics.csv"
    target_path = data_dir / "reference_target_diagnostics.csv"
    for path in (metrics_path, target_path):
        path.write_text("group_id\n1\n", encoding="utf-8")

    flags = {
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    protocol_sha = _sha(PROTOCOL_PATH)
    _write(status_path, {"status": "development_screen_complete_combination_unselected", **flags})
    _write(results_path, {
        "status": "development_screen_complete_combination_unselected",
        "protocol_sha256": protocol_sha,
        "development_per_group_metrics_sha256": _sha(metrics_path),
        "reference_target_diagnostics_sha256": _sha(target_path),
        **flags,
    })
    _write(dataset_path, {
        "training_fixed_anchor": {"group_ids": list(train_ids)},
        "selection_development_l4_nominal": {"group_ids": list(development_ids)},
        **flags,
    })
    decision_path = tmp_path / "analysis" / "l4_factor_decision.json"
    decision = {
        "status": "development_factor_selection_complete",
        "protocol_sha256": protocol_sha,
        "matrix_dir": str(matrix.resolve()),
        "development_group_count": len(development_ids),
        "matrix_results_sha256": _sha(results_path),
        "development_metrics_sha256": _sha(metrics_path),
        "reference_target_diagnostics_sha256": _sha(target_path),
        "selected_factors": selected_factors,
        **flags,
    }
    _write(decision_path, decision)
    _write(decision_path.parent / "analysis_manifest.json", {
        "status": "complete",
        "input_hashes": {
            "matrix_status_sha256": _sha(status_path),
            "matrix_results_sha256": _sha(results_path),
            "dataset_manifest_sha256": _sha(dataset_path),
            "per_group_metrics_sha256": _sha(metrics_path),
            "reference_target_diagnostics_sha256": _sha(target_path),
            "protocol_sha256": protocol_sha,
        },
        "outputs": {"l4_factor_decision.json": _sha(decision_path)},
        **flags,
    })
    return matrix, decision_path.parent


def test_joint_factor_assignment_is_balanced_and_covariance_feasible():
    ids = phase_l_group_ids("train")[:20]
    factors = ["input_reference_noise_correlation", "reference_noise_correlation"]
    assignments = combination.balanced_joint_factor_values(
        "train", factors, seed=31, group_ids=ids
    )
    assert len(assignments) == len(ids)
    assert all(
        row["input_reference_noise_correlation"] ** 2
        <= row["reference_noise_correlation"] + 1e-12
        for row in assignments
    )
    counts = combination._balanced_counts(assignments)
    assert len(counts) == 11
    assert {item["group_count"] for item in counts} == {1, 2}
    assert max(item["group_count"] for item in counts) - min(
        item["group_count"] for item in counts
    ) == 1


def test_l4_combined_bank_keeps_input_looks_and_reference_conditions_separate():
    ids = phase_l_group_ids("train")[:2]
    assignments = [
        {"looks": 8, "shift_px": 1.0},
        {"looks": 2, "shift_px": 0.25},
    ]
    bank = combination.build_l4_combined_bank(
        "train",
        factors=["looks", "shift_px"],
        factor_values_by_group=assignments,
        condition_factors=["looks"],
        group_ids=ids,
    )
    nominal = combination.build_l4_combined_bank(
        "train",
        factors=["looks", "shift_px"],
        condition_factors=["looks"],
        group_ids=ids,
    )
    assert bank["input_lr"].shape == (2, 1, 64, 64)
    assert bank["noisy_reference_hr"].shape == (2, 8, 1, 128, 128)
    np.testing.assert_array_equal(bank["clean_hr"], nominal["clean_hr"])
    assert not np.array_equal(bank["input_lr"], nominal["input_lr"])
    assert all(row["reference_looks"] == 4 for row in bank["conditions_per_group"])
    assert np.count_nonzero(bank["condition_vectors"][:, 1:]) == 0
    np.testing.assert_allclose(bank["condition_vectors"][:, 0], [1.0, 0.25])


def test_analyzer_skips_infeasible_correlation_pair_and_selects_next_ranked_factor():
    effects = [
        {
            "factor": "input_reference_noise_correlation",
            "selected_level": 0.6,
            "severity_psnr_drop_db": 0.8,
            "qualifies_for_combination": True,
        },
        {
            "factor": "reference_noise_correlation",
            "selected_level": 0.1,
            "severity_psnr_drop_db": 0.7,
            "qualifies_for_combination": True,
        },
        {
            "factor": "shift_px",
            "selected_level": 0.5,
            "severity_psnr_drop_db": 0.6,
            "qualifies_for_combination": True,
        },
    ]
    selected = _select_combination_effects(
        effects,
        factor_order={
            "input_reference_noise_correlation": 0,
            "reference_noise_correlation": 1,
            "shift_px": 2,
        },
    )
    assert [item["factor"] for item in selected] == [
        "input_reference_noise_correlation",
        "shift_px",
    ]


def test_combination_rejects_infeasible_selected_correlation_levels():
    factors = [
        {
            "factor": "input_reference_noise_correlation",
            "side": "reference_supervision",
            "level": 0.6,
        },
        {
            "factor": "reference_noise_correlation",
            "side": "reference_supervision",
            "level": 0.1,
        },
    ]
    with pytest.raises(ValueError, match="协方差可行"):
        combination._validate_selected_factors(factors)


def test_combo_micro_training_freezes_four_arms_before_one_time_eval(tmp_path, monkeypatch):
    selected = [{
        "factor": "looks",
        "side": "input",
        "level": 1,
        "qualifies_for_combination": True,
    }]
    matrix, analysis_dir = _screen_fixture(tmp_path, selected)
    training_dir = tmp_path / "training"
    train_ids = phase_l_group_ids("train")[:2]
    development_ids = phase_l_group_ids("development_l4")[:2]
    status = combination.train_l4_combination_v3(
        screen_matrix_dir=matrix,
        analysis_dir=analysis_dir,
        output_dir=training_dir,
        seed=71,
        updates=1,
        batch_size=2,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        train_group_ids=train_ids,
        development_group_ids=development_ids,
    )
    assert status["status"] == "training_complete_evaluation_pending"
    result = json.loads((training_dir / "combination_results.json").read_text(encoding="utf-8"))
    assert {arm["mode"] for arm in result["arms"]} == {"fixed", "random", "conditioned", "rrns"}
    assert all((training_dir / "runs" / arm["run_id"] / "checkpoint_freeze.json").is_file()
               for arm in result["arms"])
    assert status["evaluation_l4_accessed"] is False

    # Use only development_l4 fixture groups to test the evaluation gate and writer.
    original_ids = combination.phase_l_group_ids
    original_builder = combination.build_l4_combined_bank
    calls = []

    def fake_ids(role):
        return development_ids if role == "evaluation_l4" else original_ids(role)

    def fake_builder(role, **kwargs):
        calls.append(role)
        kwargs["group_ids"] = development_ids
        return original_builder("development_l4", **kwargs)

    monkeypatch.setattr(combination, "phase_l_group_ids", fake_ids)
    monkeypatch.setattr(combination, "build_l4_combined_bank", fake_builder)
    evaluated = combination.evaluate_l4_combination_v3(
        training_dir=training_dir, device="cpu", batch_size=2
    )
    assert evaluated["status"] == "evaluation_complete"
    assert evaluated["group_count"] == len(development_ids)
    assert calls == ["evaluation_l4", "evaluation_l4"]
    evaluation_status = json.loads(
        (training_dir / "evaluation_l4_once/evaluation_status.json").read_text(encoding="utf-8")
    )
    assert evaluation_status["evaluation_l4_accessed"] is True
    assert evaluation_status["test_set_accessed"] is False
    assert evaluation_status["l6_evaluation_accessed"] is False
    with pytest.raises(ValueError, match="仅完整冻结组合训练"):
        combination.evaluate_l4_combination_v3(training_dir=training_dir, device="cpu", batch_size=2)
    assert calls == ["evaluation_l4", "evaluation_l4"]
