from scripts import phase_l_data
from scripts.phase_l_postgate_refine_diagnostic_v1 import (
    ROLE,
    ROLE_RANGE,
    _append_csv,
    _read_csv,
    baseline_maps_from_rows,
    paired_group_bootstrap,
    register_postgate_role,
    validate_protocol,
)


def test_postgate_group_namespace_is_disjoint_and_round_trips():
    previous = phase_l_data.PHASE_L_GROUP_RANGES.get(ROLE)
    try:
        group_ids = register_postgate_role()
        assert len(group_ids) == 256
        assert (group_ids[0], group_ids[-1] + 1) == ROLE_RANGE
        assert all(phase_l_data.phase_l_role(group_id) == ROLE for group_id in group_ids)
        for name, (start, stop) in phase_l_data.PHASE_L_GROUP_RANGES.items():
            if name != ROLE:
                assert max(ROLE_RANGE[0], start) >= min(ROLE_RANGE[1], stop)
    finally:
        if previous is None:
            phase_l_data.PHASE_L_GROUP_RANGES.pop(ROLE, None)
        else:
            phase_l_data.PHASE_L_GROUP_RANGES[ROLE] = previous


def test_frozen_protocol_matches_code_and_preserves_sealed_boundaries():
    protocol = validate_protocol()
    assert protocol["status"] == "FROZEN_BEFORE_COMPLETING_MATRIX_AFTER_PARTIAL_BUNDLE_ACCESS"
    assert protocol["analysis"]["formal_gate"] is None
    assert protocol["analysis"]["model_selection"] is False
    assert protocol["sealed_flags"]["parent_cohort_accessed_by_v1b"] is True
    assert protocol["sealed_flags"]["parent_partial_bundle_accessed_by_v1d"] is True
    assert protocol["sealed_flags"]["original_l6_evaluation_read_by_this_run"] is False
    assert protocol["sealed_flags"]["original_l6_stress_read_by_this_run"] is False
    assert protocol["sealed_flags"]["test_set_accessed"] is False
    assert protocol["sealed_flags"]["test_set_used"] is False


def test_group_bootstrap_preserves_complete_paired_seed_contract():
    rows = []
    for group_id in range(1_010_001_280, 1_010_001_536):
        for seed in (20261222, 20261223, 20261224):
            common = group_id / 1_000_000.0 + seed / 1_000_000_000.0
            rows.append(
                {
                    "condition_id": "nominal",
                    "group_id": group_id,
                    "seed": seed,
                    "method_id": "candidate",
                    "psnr_db": common + 1.0,
                }
            )
            rows.append(
                {
                    "condition_id": "nominal",
                    "group_id": group_id,
                    "seed": seed,
                    "method_id": "baseline",
                    "psnr_db": common,
                }
            )
    result = paired_group_bootstrap(
        rows,
        method_a="candidate",
        method_b="baseline",
        condition_id="nominal",
        metric="psnr_db",
        seed=7,
        replicates=80,
    )
    assert result["paired_group_count"] == 256
    assert result["paired_seed_count"] == 3
    assert abs(result["point_estimate"] - 1.0) < 1e-12
    assert abs(result["bootstrap_p05"] - 1.0) < 1e-12
    assert abs(result["bootstrap_p95"] - 1.0) < 1e-12


def test_baseline_reuse_reconstructs_paired_metric_maps():
    rows = []
    for group_id in (10, 11):
        for method_id, offset in (("bicubic", 0.0), ("lee_bicubic", 1.0)):
            rows.append(
                {
                    "condition_id": "nominal",
                    "group_id": str(group_id),
                    "method_id": method_id,
                    "psnr_db": str(20.0 + offset),
                    "rmse": str(0.1 - offset * 0.01),
                    "test_set_accessed": "False",
                    "test_set_used": "False",
                }
            )
    result = baseline_maps_from_rows(rows, condition_ids=("nominal",), group_ids=(10, 11))
    assert result["nominal"][10]["bicubic_psnr_db"] == 20.0
    assert result["nominal"][10]["lee_bicubic_psnr_db"] == 21.0
    assert result["nominal"][11]["bicubic_rmse"] == 0.1


def test_csv_writer_unions_optional_fields_across_rows_and_bundles(tmp_path):
    path = tmp_path / "metrics.csv"
    _append_csv(path, [{"group_id": 1, "psnr_db": 20.0}, {"group_id": 2, "psnr_db": 21.0, "edge": 0.5}])
    _append_csv(path, [{"group_id": 3, "psnr_db": 22.0, "bright": 0.25}])
    rows = _read_csv(path)
    assert len(rows) == 3
    assert rows[0]["edge"] == ""
    assert rows[1]["edge"] == "0.5"
    assert rows[2]["edge"] == ""
    assert rows[2]["bright"] == "0.25"
