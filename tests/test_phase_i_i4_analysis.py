import importlib
import importlib.util

import pytest


def test_i4_metrics_average_noise_replicates_within_group_before_comparison():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i4_analysis"
    assert importlib.util.find_spec(module_name) is not None, "I4 group analysis module is required"
    analysis = importlib.import_module(module_name)
    per_replicate = {
        1: [
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "20"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "21"},
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "40"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "40"},
        ],
        2: [
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "30"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "32"},
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "41"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "43"},
        ],
        3: [
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "40"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "43"},
            {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "42"},
            {"model_id": "C1", "condition_mode": "not_applicable", "look": "1", "group_id": "11", "seed": "20261206", "generator_mode": "phase_g_port", "scene_type": "step_edge", "psnr_db": "46"},
        ],
    }
    grouped = analysis.aggregate_i4_replicates(per_replicate, metrics=("psnr_db",))
    values = {(row["model_id"], row["group_id"]): row["psnr_db"] for row in grouped}
    assert values[("C0", 10)] == 30.0
    assert values[("C1", 10)] == 32.0
    assert values[("C0", 11)] == 41.0
    assert values[("C1", 11)] == 43.0
    assert len(grouped) == 4


def test_i4_aggregation_rejects_missing_noise_replicate():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i4_analysis"
    assert importlib.util.find_spec(module_name) is not None, "I4 group analysis module is required"
    analysis = importlib.import_module(module_name)
    one_row = {"model_id": "C0", "condition_mode": "not_applicable", "look": "1", "group_id": "10", "seed": "20261206", "generator_mode": "independent", "scene_type": "uniform_slow", "psnr_db": "20"}
    with pytest.raises(ValueError, match="replicate coverage"):
        analysis.aggregate_i4_replicates({1: [one_row], 2: [one_row]}, metrics=("psnr_db",))
