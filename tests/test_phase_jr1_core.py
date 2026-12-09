from __future__ import annotations

import importlib.util
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts/phase_jr1_core.py"


def _runner():
    assert RUNNER_PATH.is_file(), "JR1 M0/M1/M2/M4 runner is missing"
    spec = importlib.util.spec_from_file_location("phase_jr1_core_under_test", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_jr1_seed_roles_are_disjoint_from_each_other_and_parent_v2():
    runner = _runner()
    current = runner.load_protocol()
    parent = runner.load_protocol(runner.PARENT_PROTOCOL_PATH)

    audit = runner.audit_seed_streams(current, parent)

    assert audit["within_protocol_overlap_count"] == 0
    assert audit["parent_v2_overlap_count"] == 0
    assert audit["performance_seed_count"] == 10


def test_preflight_builder_creates_ten_unique_training_side_scenarios():
    runner = _runner()
    protocol = runner.load_protocol()

    scenarios = runner.build_preflight_scenarios(protocol)

    assert len(scenarios) == 10
    assert len({item["seed"] for item in scenarios}) == 10
    assert all(item["subset"] == "performance_preflight" for item in scenarios)
    assert all(item["scene_kind"] in {"uniform", "heterogeneous", "low_intensity", "bright_structures"} for item in scenarios)


def test_core_evaluation_returns_finite_m0_m1_m2_and_actual_m4():
    runner = _runner()
    protocol = runner.load_protocol()
    spec = runner.build_preflight_scenarios(protocol, count=1)[0]

    result = runner.evaluate_scenario(
        spec,
        protocol,
        image_shape=(128, 128),
        m4_bootstrap_replicates=30,
    )

    metrics = result["metrics"]
    assert set(metrics) == {"M0", "M1", "M2", "M4"}
    assert math.isfinite(metrics["M0"]["maximum"])
    assert math.isfinite(metrics["M1"]["statistic"])
    assert math.isfinite(metrics["M2"]["statistic"])
    assert metrics["M4"]["selected_roi_count"] == 3
    assert metrics["M4"]["complete_blocks"] == 16
    assert metrics["M4"]["roi_size_pixels"] == 32
    assert metrics["M4"]["status"] in {"PASS", "FAIL", "UNCERTAIN"}
    assert result["access"]["test_set_accessed"] is False
    assert result["access"]["test_set_used"] is False


def test_jr1_v2_seeds_are_disjoint_from_parent_and_v1_holdouts():
    runner = _runner()
    current = runner.load_protocol()
    parent = runner.load_protocol(runner.PARENT_PROTOCOL_PATH)
    previous = runner.load_protocol(runner.PREVIOUS_PROTOCOL_PATH)

    audit = runner.audit_seed_streams(current, parent, previous)

    assert audit["within_protocol_overlap_count"] == 0
    assert audit["parent_v2_overlap_count"] == 0
    assert audit["previous_jr1_v1_overlap_count"] == 0
