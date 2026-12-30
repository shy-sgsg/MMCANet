import json
from pathlib import Path

import numpy as np
import pytest

from scripts.phase_l_l3_change_shift_mc import _draw_scene_parameters, _evaluate_scene, simulate


def _protocol():
    path = Path("protocols/phase_l/phase_l_l3_change_shift_mc_v1.json")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    protocol["design"]["calibration_pixel_count"] = 64
    protocol["design"]["replicates_per_condition"] = 1000
    protocol["design"]["conditions"] = [
        {"id": "baseline", "factor": "none", "level": 0.0},
        {"id": "change_20pct", "factor": "local_change", "level": 0.2},
        {"id": "shift_1px", "factor": "registration_shift", "level": 1.0},
    ]
    return protocol


def test_homogeneous_surface_is_invariant_to_sampling_coordinate():
    rng = np.random.default_rng(12)
    parameters = _draw_scene_parameters(rng, 16)
    parameters["family"][:] = 0
    positions = np.linspace(-1.0, 1.0, 16)
    x = np.column_stack((positions, np.zeros_like(positions), -positions))
    y = np.column_stack((-positions, np.zeros_like(positions), positions))
    values = _evaluate_scene(parameters, x, y)
    np.testing.assert_allclose(values, np.broadcast_to(values[:, :1], values.shape), rtol=0.0, atol=0.0)


def test_change_shift_simulation_is_deterministic_and_reports_bias_decomposition():
    protocol = _protocol()
    first = simulate(protocol, chunk_size=25)
    second = simulate(protocol, chunk_size=25)

    assert first == second
    assert first["conditions_count"] == 3
    assert first["bias_checks_total"] == 9
    assert [row["condition_id"] for row in first["records"]] == ["baseline", "change_20pct", "shift_1px"]
    assert "noise_free_structural_error" in first["records"][1]
    assert len(first["records"][0]["mean_normalized_estimated_weight_vector"]) == 8


def test_change_shift_simulation_rejects_invalid_condition():
    protocol = _protocol()
    protocol["design"]["conditions"] = [{"id": "bad", "factor": "unknown", "level": 1.0}]
    with pytest.raises(ValueError, match="条件因子"):
        simulate(protocol)
