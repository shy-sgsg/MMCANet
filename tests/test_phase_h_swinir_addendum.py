import json
from pathlib import Path

import pytest


def test_addendum_protocol_is_content_frozen():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol

    root = Path(__file__).resolve().parents[1]
    protocol_path = root / "protocols/mmcanet_phase_h/phase_h_swinir_descriptive_addendum_v1_cuda.json"
    payload = protocol_path.read_bytes()
    protocol = json.loads(payload)

    assert verify_frozen_protocol(protocol["protocol_id"], payload)
    modified = json.loads(payload)
    modified["groups"]["evaluation"]["count"] += 1
    with pytest.raises(ValueError, match="SHA-256"):
        verify_frozen_protocol(protocol["protocol_id"], json.dumps(modified).encode())


def test_swinir_addendum_uses_new_evaluation_groups_only():
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import phase_h_group_role

    root = Path(__file__).resolve().parents[1]
    protocol = json.loads(
        (root / "protocols/mmcanet_phase_h/phase_h_swinir_descriptive_addendum_v1_cuda.json").read_text()
    )
    start, stop = protocol["groups"]["evaluation"]["group_ids_half_open"]

    assert (start, stop) == (200768, 200896)
    assert all(phase_h_group_role(group_id) == "evaluation" for group_id in (start, stop - 1))
    assert set(range(start, stop)).isdisjoint(range(200640, 200768))


def test_lightweight_swinir_contract():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_swinir, parameter_counts
    import torch

    model = build_swinir(scale=2, img_size=32, embed_dim=32, depths=(2, 2), num_heads=(2, 2), window_size=4)
    assert parameter_counts(model) == (80556, 80556)
    prediction = model(torch.zeros(1, 1, 32, 32))
    assert prediction.shape == (1, 1, 64, 64)



def test_swinir_audit_requires_complete_unique_method_seed_group_look_keys():
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_swinir_addendum import validate_evaluation_rows

    methods = ("EDSR_joint", "SwinIR_joint")
    seeds = (11, 12)
    groups = (200768, 200769)
    looks = (4, 1)
    rows = [
        {"method": method, "seed": seed, "group_id": group_id, "looks": look}
        for method in methods
        for seed in seeds
        for group_id in groups
        for look in looks
    ]

    assert validate_evaluation_rows(rows, methods=methods, seeds=seeds, group_ids=groups, looks=looks) == 16
    with pytest.raises(ValueError, match="重复"):
        validate_evaluation_rows(
            [*rows, rows[0]], methods=methods, seeds=seeds, group_ids=groups, looks=looks
        )
    with pytest.raises(ValueError, match="不完整"):
        validate_evaluation_rows(
            rows[:-1], methods=methods, seeds=seeds, group_ids=groups, looks=looks
        )


def test_swinir_manifest_audit_recomputes_generator_and_mask_hashes():
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_swinir_addendum import (
        _expected_manifest_records,
        _verify_manifest_row,
    )
    from experiments.phase_h_sar_jdsr_20261202.phase_h_data import make_phase_h_sample

    sample = make_phase_h_sample(200768, looks=4)
    expected_input, expected_mask = _expected_manifest_records(sample)
    _verify_manifest_row(expected_input, expected_input, label="input")
    _verify_manifest_row(expected_mask, expected_mask, label="mask")

    tampered = dict(expected_input)
    tampered["y_noisy_lr_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="生成器不匹配"):
        _verify_manifest_row(tampered, expected_input, label="input")

def test_independent_audit_bootstrap_reference_known_answer():
    from experiments.phase_h_sar_jdsr_20261202.audit_h1_swinir_addendum_v2 import (
        _paired_seed_group_bootstrap_reference,
    )

    rows = [
        {"method": "candidate", "seed": 11, "group_id": 200768, "looks": 4, "psnr_db": 2.0},
        {"method": "candidate", "seed": 11, "group_id": 200769, "looks": 4, "psnr_db": 4.0},
        {"method": "candidate", "seed": 12, "group_id": 200768, "looks": 4, "psnr_db": 6.0},
        {"method": "candidate", "seed": 12, "group_id": 200769, "looks": 4, "psnr_db": 8.0},
        {"method": "baseline", "seed": 11, "group_id": 200768, "looks": 4, "psnr_db": 0.0},
        {"method": "baseline", "seed": 11, "group_id": 200769, "looks": 4, "psnr_db": 0.0},
        {"method": "baseline", "seed": 12, "group_id": 200768, "looks": 4, "psnr_db": 0.0},
        {"method": "baseline", "seed": 12, "group_id": 200769, "looks": 4, "psnr_db": 0.0},
    ]

    result = _paired_seed_group_bootstrap_reference(
        rows,
        method_a="candidate",
        method_b="baseline",
        metric="psnr_db",
        looks=4,
        expected_seeds=(11, 12),
        expected_group_ids=(200768, 200769),
        seed=7,
        resamples=1,
    )

    assert result["mean_difference"] == 5.0
    assert result["ci95_lower"] == result["ci95_upper"] == 8.0
    assert [item["mean_difference"] for item in result["per_seed"]] == [3.0, 7.0]
