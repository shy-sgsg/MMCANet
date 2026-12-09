from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "scripts/phase_jr1_m4_reanalysis.py"
    spec = importlib.util.spec_from_file_location("jr1_m4_reanalysis_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_one_sided_clopper_pearson_interval_matches_zero_event_bound():
    interval = _module().exact_one_sided_95(0, 200)
    assert interval["rate"] == 0.0
    assert interval["one_sided_95_lower"] == 0.0
    assert interval["one_sided_95_upper"] == 0.014867039231272056


def test_m4_reanalysis_marks_spatial_coverage_unavailable(tmp_path):
    csv_path = tmp_path / "metrics.csv"
    csv_path.write_text(
        "condition,subset,looks,m4_status\n"
        "primary_null_holdout,holdout,1,PASS\n"
        "primary_null_holdout,holdout,1,FAIL\n"
        "primary_step20_holdout,holdout,1,FAIL\n"
        "registration_1,stress,1,FAIL\n",
        encoding="utf-8",
    )
    result = _module().summarize_csv(csv_path)
    assert result["stable_null_holdout_by_looks"]["1"]["pass"]["successes"] == 1
    assert result["step20_holdout_by_looks"]["1"]["fail"]["successes"] == 1
    assert result["stress_by_condition"]["registration_1"]["all_looks"]["fail"]["successes"] == 1
    assert result["spatial_stable_roi_accuracy"] is None
    assert result["eligible_stable_roi_coverage"] is None
    assert result["m4_qualification_complete"] is False
