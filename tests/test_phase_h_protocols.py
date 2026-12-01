import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("relative_path", "expected_sha256"),
    [
        (
            "protocols/mmcanet_phase_h/phase_h_fresh_seed_replication_v2_cuda.json",
            "0cb488292400b5bdea1cead29e7eb53a0c56fdab06b9274b44e7b1c99a784841",
        ),
        (
            "protocols/mmcanet_phase_h/phase_h_noise_robustness_v1_cuda.json",
            "1ef2aa13f61c630aeda3562e7835af0db56bcd70e97da94495515cedff684cbb",
        ),
    ],
)
def test_committed_h1_h4_protocol_bytes_match_frozen_hash(relative_path, expected_sha256):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol

    protocol_bytes = (ROOT / relative_path).read_bytes()
    protocol_id = json.loads(protocol_bytes)["protocol_id"]

    assert verify_frozen_protocol(protocol_id, protocol_bytes) == expected_sha256


@pytest.mark.parametrize(
    ("relative_path", "changed_path"),
    [
        (
            "protocols/mmcanet_phase_h/phase_h_fresh_seed_replication_v2_cuda.json",
            ("statistics", "resamples"),
        ),
        (
            "protocols/mmcanet_phase_h/phase_h_noise_robustness_v1_cuda.json",
            ("decision_rules", "resamples"),
        ),
    ],
)
def test_protocol_with_same_id_but_changed_settings_is_rejected(relative_path, changed_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol

    protocol = json.loads((ROOT / relative_path).read_text(encoding="utf-8"))
    protocol[changed_path[0]][changed_path[1]] += 1
    altered_bytes = json.dumps(protocol, indent=2, ensure_ascii=False).encode("utf-8") + b"\n"

    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen_protocol(protocol["protocol_id"], altered_bytes)
