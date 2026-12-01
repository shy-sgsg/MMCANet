"""Phase H gate 判定；禁止继承历史自动晋级布尔值。"""
from __future__ import annotations

import math
from typing import Any, Mapping


GATE_STATES = ("PASS", "FAIL", "NOT_ADJUDICATED", "RESOURCE_BLOCKED")


def _required_metric_names(protocol: Mapping[str, Any]) -> list[str]:
    gate = protocol.get("gate", {})
    required = ["M3_minus_EDSR_psnr_db", "M3_minus_M2_psnr_db"]
    required.extend(gate.get("guardrails", {}).keys())
    return list(dict.fromkeys(required))


def _valid_metric_record(record: Any) -> bool:
    if not isinstance(record, Mapping):
        return False
    for key in ("mean_difference", "ci95_lower", "ci95_upper"):
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return False
    return True


def adjudicate_gate(evidence: Mapping[str, Any], protocol: Mapping[str, Any]) -> dict[str, Any]:
    """只有当前 H 协议、冻结模型和完整同源指标可以判 PASS/FAIL。"""
    historical = evidence.get("historical_phase_g_replication_decision", {})
    historical_pass = bool(
        isinstance(historical, Mapping) and historical.get("replication_pass") is True
    )
    result: dict[str, Any] = {
        "schema_version": 1,
        "protocol_id": protocol.get("protocol_id"),
        "protocol_sha256": protocol.get("protocol_sha256"),
        "candidate_eligible_for_H2_H3": False,
        "promotion_source": "phase_h_evidence_only",
        "historical_phase_g_replication_pass_ignored": historical_pass,
        "reasons": [],
        "checks": {},
    }

    resource_reason = evidence.get("resource_blocked_reason")
    if isinstance(resource_reason, str) and resource_reason.strip():
        result.update(status="RESOURCE_BLOCKED", reasons=[resource_reason.strip()])
        return result

    reasons: list[str] = []
    expected_protocol_sha256 = protocol.get("protocol_sha256")
    if (
        not isinstance(expected_protocol_sha256, str)
        or len(expected_protocol_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_protocol_sha256)
        or evidence.get("protocol_sha256") != expected_protocol_sha256
    ):
        reasons.append("protocol_sha256 与冻结协议不一致或缺失")
    if evidence.get("metric_contract_sha256") != protocol.get("metric_contract_sha256"):
        reasons.append("metric_contract_sha256 与冻结协议不一致或缺失")
    expected_groups = protocol.get("evaluation_group_ids")
    observed_groups = evidence.get("evaluation_group_ids")
    if not isinstance(expected_groups, list) or not expected_groups:
        reasons.append("protocol evaluation_group_ids 无效")
    elif (
        not isinstance(observed_groups, list)
        or observed_groups != expected_groups
        or len(set(observed_groups)) != len(observed_groups)
    ):
        reasons.append("evaluation_group_ids 与冻结组清单不一致、缺失或重复")
    manifest_hashes = (
        evidence.get("input_manifest_sha256"),
        evidence.get("metrics_input_manifest_sha256"),
        evidence.get("decision_input_manifest_sha256"),
    )
    if not all(isinstance(value, str) and value for value in manifest_hashes) or len(set(manifest_hashes)) != 1:
        reasons.append("输入 manifest hash 缺失或不匹配")
    if evidence.get("all_checkpoints_frozen") is not True:
        reasons.append("所有 checkpoint 未在评价前冻结")
    if evidence.get("evaluation_open_count") != 1:
        reasons.append("evaluation_open_count 必须为 1")

    metrics = evidence.get("metrics")
    if not isinstance(metrics, Mapping):
        metrics = {}
    required = _required_metric_names(protocol)
    for name in required:
        if name not in metrics:
            reasons.append(f"必需指标缺失：{name}")
        elif not _valid_metric_record(metrics[name]):
            reasons.append(f"必需指标无效或非有限：{name}")
    if reasons:
        result.update(status="NOT_ADJUDICATED", reasons=reasons)
        return result

    checks: dict[str, Any] = {}
    gate = protocol["gate"]
    edsr = metrics["M3_minus_EDSR_psnr_db"]
    edsr_rule = gate["M3_minus_EDSR_psnr_db"]
    checks["M3_minus_EDSR_psnr_mean"] = {
        "observed": edsr["mean_difference"],
        "minimum": edsr_rule["mean_min"],
        "passed": edsr["mean_difference"] >= edsr_rule["mean_min"],
    }
    checks["M3_minus_EDSR_psnr_ci95_lower"] = {
        "observed": edsr["ci95_lower"],
        "strict_minimum": edsr_rule["ci95_lower_gt"],
        "passed": edsr["ci95_lower"] > edsr_rule["ci95_lower_gt"],
    }
    m2 = metrics["M3_minus_M2_psnr_db"]
    m2_rule = gate["M3_minus_M2_psnr_db"]
    checks["M3_minus_M2_psnr_ci95_lower"] = {
        "observed": m2["ci95_lower"],
        "strict_minimum": m2_rule["ci95_lower_gt"],
        "passed": m2["ci95_lower"] > m2_rule["ci95_lower_gt"],
    }
    for metric_name, rule in gate["guardrails"].items():
        record = metrics[metric_name]
        endpoint = rule["endpoint"]
        observed = record[endpoint]
        if "min" in rule:
            passed = observed >= rule["min"]
            checks[metric_name] = {
                "endpoint": endpoint,
                "observed": observed,
                "minimum": rule["min"],
                "passed": passed,
            }
        else:
            passed = observed <= rule["max"]
            checks[metric_name] = {
                "endpoint": endpoint,
                "observed": observed,
                "maximum": rule["max"],
                "passed": passed,
            }
    failed = [name for name, check in checks.items() if not check["passed"]]
    result.update(
        status="FAIL" if failed else "PASS",
        candidate_eligible_for_H2_H3=not failed,
        checks=checks,
        failed_checks=failed,
        reasons=[] if not failed else [f"冻结门槛未通过：{', '.join(failed)}"],
    )
    return result
