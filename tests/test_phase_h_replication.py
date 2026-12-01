import hashlib
import json
from pathlib import Path

import pytest


def _protocol():
    return {
        "protocol_id": "phase_h_task_a_fresh_seed_replication_v2_cuda",
        "training": {"seeds": [11, 12, 13]},
        "methods": {"EDSR_joint": {}, "M2_single_path": {}, "M3_multiscale": {}},
        "groups": {"evaluation": {"group_ids_half_open": [200640, 200642], "looks": [4, 1]}},
    }


def _protocol_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_checkpoint_freeze_requires_every_method_and_fresh_seed(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import freeze_checkpoints

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"weights")
    rows = [{"method": "EDSR_joint", "seed": 11, "path": str(checkpoint)}]

    with pytest.raises(ValueError, match="checkpoint"):
        freeze_checkpoints(tmp_path, rows, _protocol(), protocol_sha256="frozen-protocol")
    assert not (tmp_path / "all_checkpoints_frozen.json").exists()


def test_evaluation_open_fails_before_all_checkpoints_are_frozen(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import open_evaluation_once

    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(_protocol()), encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="frozen"):
        open_evaluation_once(tmp_path, protocol_path)
    assert not (tmp_path / "evaluation_open_lock.json").exists()


def test_evaluation_open_requires_frozen_checkpoint_hashes_and_is_create_once(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import (
        freeze_checkpoints,
        open_evaluation_once,
    )

    protocol = _protocol()
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    rows = []
    for seed in protocol["training"]["seeds"]:
        for method in protocol["methods"]:
            checkpoint = tmp_path / f"{method}_{seed}.pt"
            checkpoint.write_bytes(f"{method}:{seed}".encode())
            rows.append({"method": method, "seed": seed, "path": str(checkpoint)})
    freeze_checkpoints(tmp_path, rows, protocol, protocol_sha256=_protocol_sha(protocol_path))

    lock = open_evaluation_once(tmp_path, protocol_path)

    assert lock["open_count"] == 1
    assert lock["all_checkpoints_frozen"] is True
    assert lock["test_set_accessed"] is False
    with pytest.raises(FileExistsError):
        open_evaluation_once(tmp_path, protocol_path)


def test_evaluation_open_rejects_checkpoint_tampering(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import (
        freeze_checkpoints,
        open_evaluation_once,
    )

    protocol = _protocol()
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    rows = []
    for seed in protocol["training"]["seeds"]:
        for method in protocol["methods"]:
            checkpoint = tmp_path / f"{method}_{seed}.pt"
            checkpoint.write_bytes(f"{method}:{seed}".encode())
            rows.append({"method": method, "seed": seed, "path": str(checkpoint)})
    freeze_checkpoints(tmp_path, rows, protocol, protocol_sha256=_protocol_sha(protocol_path))
    (tmp_path / "EDSR_joint_11.pt").write_bytes(b"changed")

    with pytest.raises(ValueError, match="SHA-256"):
        open_evaluation_once(tmp_path, protocol_path)
    assert not (tmp_path / "evaluation_open_lock.json").exists()


def test_real_h1_protocol_freezes_all_nine_checkpoints_before_open(tmp_path):
    from experiments.phase_h_sar_jdsr_20261202.phase_h_replication import (
        freeze_checkpoints,
        open_evaluation_once,
    )

    root = Path(__file__).resolve().parents[1]
    source = root / "protocols/mmcanet_phase_h/phase_h_fresh_seed_replication_v2_cuda.json"
    protocol_bytes = source.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_bytes(protocol_bytes)
    rows = []
    for seed in protocol["training"]["seeds"]:
        for method in protocol["training"]["methods"]:
            checkpoint = tmp_path / f"{method}_{seed}.pt"
            checkpoint.write_bytes(f"frozen:{method}:{seed}".encode())
            rows.append({"method": method, "seed": seed, "path": str(checkpoint)})
    freeze_checkpoints(
        tmp_path,
        rows,
        protocol,
        protocol_sha256=hashlib.sha256(protocol_bytes).hexdigest(),
    )

    lock = open_evaluation_once(tmp_path, protocol_path)

    assert lock["open_count"] == 1
    assert len(lock["evaluation_group_ids"]) == 128
    assert lock["evaluation_group_ids"][0] == 200640
    assert lock["evaluation_group_ids"][-1] == 200767
    assert lock["looks"] == [4, 1]
