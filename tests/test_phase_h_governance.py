import copy


def _protocol():
    return {
        "protocol_id": "phase_h_task_a_fresh_seed_replication_v1",
        "protocol_sha256": "a" * 64,
        "metric_contract_sha256": "contract-sha",
        "evaluation_group_ids": [200640, 200641],
        "gate": {
            "M3_minus_EDSR_psnr_db": {"mean_min": 0.05, "ci95_lower_gt": 0.0},
            "M3_minus_M2_psnr_db": {"ci95_lower_gt": 0.0},
            "guardrails": {
                "ssim": {"endpoint": "ci95_lower", "min": -0.005},
                "edge_correlation": {"endpoint": "ci95_lower", "min": -0.02},
                "edge_strength_absolute_ratio_deviation": {"endpoint": "ci95_upper", "max": 0.05},
                "flat_region_mae": {"endpoint": "ci95_upper", "max": 0.005},
                "background_mae": {"endpoint": "ci95_upper", "max": 0.005},
                "bright_point_absolute_mean_bias": {"endpoint": "ci95_upper", "max": 0.01},
                "bright_point_pixel_mae": {"endpoint": "ci95_upper", "max": 0.01},
            },
        },
    }


def _passing_evidence():
    guardrails = {
        "ssim": (0.001, -0.001, 0.003),
        "edge_correlation": (0.004, 0.0, 0.01),
        "edge_strength_absolute_ratio_deviation": (-0.01, -0.03, 0.02),
        "flat_region_mae": (-0.001, -0.002, 0.001),
        "background_mae": (0.0, -0.001, 0.001),
        "bright_point_absolute_mean_bias": (-0.002, -0.006, 0.005),
        "bright_point_pixel_mae": (-0.003, -0.008, 0.007),
    }
    metrics = {
        "M3_minus_EDSR_psnr_db": {
            "mean_difference": 0.08,
            "ci95_lower": 0.02,
            "ci95_upper": 0.14,
        },
        "M3_minus_M2_psnr_db": {
            "mean_difference": 0.11,
            "ci95_lower": 0.04,
            "ci95_upper": 0.18,
        },
    }
    for name, (mean, lower, upper) in guardrails.items():
        metrics[name] = {"mean_difference": mean, "ci95_lower": lower, "ci95_upper": upper}
    return {
        "protocol_sha256": "a" * 64,
        "metric_contract_sha256": "contract-sha",
        "evaluation_group_ids": [200640, 200641],
        "input_manifest_sha256": "input-sha",
        "metrics_input_manifest_sha256": "input-sha",
        "decision_input_manifest_sha256": "input-sha",
        "all_checkpoints_frozen": True,
        "evaluation_open_count": 1,
        "metrics": metrics,
        "historical_phase_g_replication_decision": {"replication_pass": True},
    }


def test_historical_true_boolean_cannot_promote_missing_h_evidence():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    result = adjudicate_gate(
        {"historical_phase_g_replication_decision": {"replication_pass": True}},
        _protocol(),
    )

    assert result["status"] == "NOT_ADJUDICATED"
    assert result["candidate_eligible_for_H2_H3"] is False


def test_missing_required_metric_fails_closed():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    del evidence["metrics"]["bright_point_pixel_mae"]

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert "bright_point_pixel_mae" in result["reasons"][0]


def test_metric_formula_version_mismatch_fails_closed():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["metric_contract_sha256"] = "different-contract"

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert "metric_contract_sha256" in " ".join(result["reasons"])


def test_protocol_sha_mismatch_fails_closed():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["protocol_sha256"] = "b" * 64

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert "protocol_sha256" in " ".join(result["reasons"])


def test_input_manifest_mismatch_fails_closed():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["metrics_input_manifest_sha256"] = "different-input"

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert "manifest" in " ".join(result["reasons"])


def test_duplicate_or_missing_evaluation_groups_fail_closed():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["evaluation_group_ids"] = [200640, 200640]

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert "evaluation_group_ids" in " ".join(result["reasons"])


def test_valid_h_evidence_can_pass_without_using_historical_boolean():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    result = adjudicate_gate(_passing_evidence(), _protocol())

    assert result["status"] == "PASS"
    assert result["candidate_eligible_for_H2_H3"] is True
    assert result["promotion_source"] == "phase_h_evidence_only"


def test_complete_but_failed_thresholds_are_fail():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["metrics"]["M3_minus_EDSR_psnr_db"]["mean_difference"] = 0.01

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "FAIL"
    assert result["candidate_eligible_for_H2_H3"] is False


def test_explicit_resource_block_is_not_a_statistical_failure():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = {"resource_blocked_reason": "CPU budget exhausted"}
    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "RESOURCE_BLOCKED"
    assert result["candidate_eligible_for_H2_H3"] is False


def test_evaluation_must_follow_frozen_checkpoints_and_open_once():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_governance import adjudicate_gate

    evidence = _passing_evidence()
    evidence["all_checkpoints_frozen"] = False
    evidence["evaluation_open_count"] = 2

    result = adjudicate_gate(evidence, _protocol())

    assert result["status"] == "NOT_ADJUDICATED"
    assert any("checkpoint" in reason or "open_count" in reason for reason in result["reasons"])
