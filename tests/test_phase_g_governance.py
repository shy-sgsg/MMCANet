import json

import pytest


def _load_route_function():
    try:
        from experiments.phase_g_sar_jdsr_20261201.governance import load_phase_route
    except ImportError:
        pytest.fail("Phase G route loader is not implemented")
    return load_phase_route


def _route(**overrides):
    result = {
        "schema_version": 1,
        "phase": "G",
        "status": "IN_PROGRESS",
        "historical_states": {"C2_v2": "UNJUDGED", "C3-B": "CLOSED"},
        "next_action": "TASK_A",
    }
    result.update(overrides)
    return result


def test_phase_route_loader_preserves_closed_historical_gates(tmp_path):
    path = tmp_path / "phase_route.json"
    path.write_text(json.dumps(_route()), encoding="utf-8")

    loaded = _load_route_function()(path)

    assert loaded["historical_states"] == {"C2_v2": "UNJUDGED", "C3-B": "CLOSED"}
    assert loaded["next_action"] == "TASK_A"


@pytest.mark.parametrize(
    "historical_states",
    [
        {"C2_v2": "PASSED", "C3-B": "CLOSED"},
        {"C2_v2": "UNJUDGED", "C3-B": "OPEN"},
    ],
)
def test_phase_route_loader_rejects_implicit_historical_gate_promotion(
    tmp_path, historical_states
):
    path = tmp_path / "phase_route.json"
    path.write_text(json.dumps(_route(historical_states=historical_states)), encoding="utf-8")

    with pytest.raises(ValueError, match="historical phase state"):
        _load_route_function()(path)
