import importlib
import importlib.util
import math


def test_screen_analysis_averages_noise_replicates_within_group():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_n4_analysis"
    assert importlib.util.find_spec(module_name) is not None, "N4 group analysis module is required"
    analysis = importlib.import_module(module_name)
    rows = []
    estimates = {
        (2, 10): [2.0, 2.0, 4.0],
        (2, 11): [1.5, 2.0, 2.5],
        (3, 10): [2.8, 3.0, 3.2],
        (3, 11): [2.9, 3.1, 3.0],
    }
    for (look, group_id), values in estimates.items():
        for replicate, estimate in enumerate(values, start=1):
            rows.append({
                "group_id": str(group_id),
                "noise_replicate": str(replicate),
                "true_looks": str(look),
                "estimated_looks": str(estimate),
                "test_set_accessed": "False",
                "test_set_used": "False",
                "selection_or_model_choice": "True",
            })
    grouped = analysis.aggregate_screen_rows(rows)
    by_key = {(row["true_looks"], row["group_id"]): row for row in grouped}
    assert by_key[(2, 10)]["estimated_looks"] == 8.0 / 3.0
    assert math.isclose(by_key[(2, 10)]["logL_error"], math.log(4.0 / 3.0), rel_tol=0.0, abs_tol=1e-12)
    assert by_key[(2, 11)]["exact_training_level_match"] == 1
    assert by_key[(3, 10)]["nearest_training_level"] == 4
    assert math.isclose(by_key[(3, 10)]["nearest_training_logL_distance"], math.log(4.0 / 3.0), rel_tol=0.0, abs_tol=1e-12)
