from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _module():
    spec = importlib.util.spec_from_file_location(
        "phase_jr6_batch_preflight_under_test", ROOT / "scripts/phase_jr6_batch_preflight.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_batch64_rule_requires_ten_percent_median_gain_and_two_positive_pairs():
    decide = _module().decide_batch64_adoption
    assert decide([0.20, 0.12, -0.02]) is True
    assert decide([0.20, 0.05, -0.01]) is False
    assert decide([0.35, -0.02, -0.03]) is False


def test_batch64_rule_requires_three_paired_measurements():
    decide = _module().decide_batch64_adoption
    with pytest.raises(ValueError, match="三组"):
        decide([0.20, 0.15])
