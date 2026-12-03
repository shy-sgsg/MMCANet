import importlib
import importlib.util

import pytest


def _row(group_id, replicate, value):
    return {
        "model_id": "D3_EDSR_40K",
        "condition_mode": "not_applicable",
        "look": "1",
        "group_id": str(group_id),
        "seed": "20261203",
        "generator_mode": "independent",
        "scene_type": "step_edge",
        "psnr_db": str(value),
    }


def test_i5_noise_replicates_are_averaged_within_scene_group():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    assert importlib.util.find_spec(module_name) is not None, "I5 Screen analysis module is required"
    analysis = importlib.import_module(module_name)
    rows = {
        1: [_row(10, 1, 20), _row(11, 1, 10)],
        2: [_row(10, 2, 30), _row(11, 2, 10)],
        3: [_row(10, 3, 40), _row(11, 3, 10)],
    }
    grouped = analysis.aggregate_d3_replicates(rows, metrics=("psnr_db",))
    values = {int(row["group_id"]): row["psnr_db"] for row in grouped}
    assert values == {10: 30.0, 11: 10.0}
    assert all(row["noise_replicates_averaged"] == 3 for row in grouped)


def test_i5_aggregation_rejects_incomplete_noise_replicate_set():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    assert importlib.util.find_spec(module_name) is not None, "I5 Screen analysis module is required"
    analysis = importlib.import_module(module_name)
    rows = {1: [_row(10, 1, 20)], 2: [_row(10, 2, 30)]}
    with pytest.raises(ValueError, match="replicate coverage"):
        analysis.aggregate_d3_replicates(rows, metrics=("psnr_db",))


def test_i5_protocol_validation_rejects_reused_noise_bank_hash():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    analysis = importlib.import_module(module_name)
    protocols = [
        {"screen_noise_replicate": index, "dataset": {"role": "i1_screen_v2", "scene_bank_sha256": "a" * 64, "scene_manifest_sha256": "b" * 64, "noise_bank_sha256": "c" * 64, "noise_manifest_sha256": f"{index:064x}", "group_ids": [10, 11]}}
        for index in (1, 2, 3)
    ]
    with pytest.raises(ValueError, match="distinct noise bank"):
        analysis.validate_noise_replicates(protocols)


def test_i5_protocol_validation_accepts_distinct_fixed_noise_banks():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    analysis = importlib.import_module(module_name)
    protocols = [
        {"screen_noise_replicate": index, "dataset": {"role": "i1_screen_v2", "scene_bank_sha256": "a" * 64, "scene_manifest_sha256": "b" * 64, "noise_bank_sha256": f"{index:064x}", "noise_manifest_sha256": f"{index + 10:064x}", "group_ids": [10, 11]}}
        for index in (1, 2, 3)
    ]
    assert analysis.validate_noise_replicates(protocols) == [1, 2, 3]


def test_i5_paired_comparison_includes_classical_baselines_against_d3():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    analysis = importlib.import_module(module_name)
    rows = [
        {"model_id": model, "group_id": group, "look": look, "psnr_db": (20.0 if model == "D3_EDSR_40K" else 19.0) + group + look}
        for model in ("D3_EDSR_40K", "Bicubic_X2")
        for look in (1, 2, 3, 4, 6, 8)
        for group in (10, 11)
    ]
    result = analysis._paired_rows(rows, seed=3, resamples=100, expected_groups=[10, 11], comparisons=(("Bicubic_X2", "bicubic_reference"),))
    row = next(row for row in result if row["candidate_id"] == "Bicubic_X2" and row["look"] == 1)
    assert row["baseline_id"] == "D3_EDSR_40K"
    assert row["n_groups"] == 2
    assert row["mean_delta"] == -1.0


def test_i5_noise_validation_derives_replicate_index_from_frozen_protocol_id():
    module_name = "experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis"
    analysis = importlib.import_module(module_name)
    protocols = [
        {"protocol_id": f"phase_i_i5_classical_screen_addendum_rep{index:02d}_v2", "dataset": {"role": "i1_screen_v2", "scene_bank_sha256": "a" * 64, "scene_manifest_sha256": "b" * 64, "noise_bank_sha256": f"{index:064x}", "noise_manifest_sha256": f"{index + 10:064x}", "group_ids": [10, 11]}}
        for index in (1, 2, 3)
    ]
    assert analysis.validate_noise_replicates(protocols) == [1, 2, 3]


def _screen_protocols(scene_hash="a" * 64, noise_prefix="c"):
    return [
        {
            "protocol_id": f"screen_rep{rep:02d}",
            "screen_noise_replicate": rep,
            "dataset": {
                "role": "i1_screen_v2",
                "scene_bank_sha256": scene_hash,
                "scene_manifest_sha256": "b" * 64,
                "noise_bank_sha256": f"{noise_prefix}{rep}".ljust(64, "0"),
                "noise_manifest_sha256": f"{noise_prefix}{rep+3}".ljust(64, "0"),
                "group_ids": list(range(140000000, 140000512)),
                "looks": [1, 2, 3, 4, 6, 8],
            },
        }
        for rep in (1, 2, 3)
    ]


def test_i5_protocol_alignment_rejects_cross_method_scene_hash_mismatch():
    analysis = importlib.import_module("experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis")
    protocol_sets = {"d3": _screen_protocols(), "classical": _screen_protocols()}
    for protocol in protocol_sets["classical"]:
        protocol["dataset"]["scene_bank_sha256"] = "d" * 64

    with pytest.raises(ValueError, match="scene inputs"):
        analysis.validate_screen_protocol_alignment(protocol_sets)


def test_i5_group_matrix_rejects_missing_model_group_and_scene_metadata_mismatch():
    analysis = importlib.import_module("experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis")
    rows = [
        {"model_id": model, "look": look, "group_id": group, "scene_type": "edge", "generator_mode": "independent"}
        for model in ("D3_EDSR_40K", "C0")
        for look in (1, 4)
        for group in (10, 11)
    ]
    analysis.validate_group_matrix(rows, model_ids=("D3_EDSR_40K", "C0"), expected_groups=(10, 11), looks=(1, 4))

    with pytest.raises(ValueError, match="coverage"):
        analysis.validate_group_matrix(rows[:-1], model_ids=("D3_EDSR_40K", "C0"), expected_groups=(10, 11), looks=(1, 4))

    rows[-1]["scene_type"] = "different_scene"
    with pytest.raises(ValueError, match="scene metadata"):
        analysis.validate_group_matrix(rows, model_ids=("D3_EDSR_40K", "C0"), expected_groups=(10, 11), looks=(1, 4))


def test_i5_paired_comparison_rejects_incomplete_candidate_group_coverage():
    analysis = importlib.import_module("experiments.phase_i_structure_speckle_20261202_code.phase_i_i5_analysis")
    rows = [
        {"model_id": "D3_EDSR_40K", "group_id": group, "look": 1, "psnr_db": 20.0 + group}
        for group in (10, 11)
    ] + [
        {"model_id": "C0", "group_id": 10, "look": 1, "psnr_db": 19.0}
    ]
    with pytest.raises(ValueError, match="coverage"):
        analysis._paired_rows(rows, seed=3, resamples=100, expected_groups=(10, 11), comparisons=(("C0", "candidate"),))
