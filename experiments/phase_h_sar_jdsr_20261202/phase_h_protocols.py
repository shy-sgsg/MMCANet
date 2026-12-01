"""Phase H 已冻结协议的内容指纹。"""
from __future__ import annotations

import hashlib


FROZEN_PROTOCOL_SHA256 = {
    "phase_h_task_a_fresh_seed_replication_v2_cuda": "0cb488292400b5bdea1cead29e7eb53a0c56fdab06b9274b44e7b1c99a784841",
    "phase_h_noise_adaptation_v1_cuda": "1ef2aa13f61c630aeda3562e7835af0db56bcd70e97da94495515cedff684cbb",
    "phase_h_h1_swinir_descriptive_addendum_v1_cuda": "eb58ab9996bb6514e674436c0c571d223316b02cc8c6796c811dfb5303a65acd",
}


def verify_frozen_protocol(protocol_id: str, protocol_bytes: bytes) -> str:
    """只接受与预登记 ID 和完整字节 SHA-256 均一致的协议。"""
    expected = FROZEN_PROTOCOL_SHA256.get(protocol_id)
    if expected is None:
        raise ValueError(f"未知的 Phase H 冻结协议：{protocol_id}")
    observed = hashlib.sha256(protocol_bytes).hexdigest()
    if observed != expected:
        raise ValueError(
            f"Phase H 协议 SHA-256 与预登记值不一致：{protocol_id}"
        )
    return observed
