import numpy as np
import pytest

from phase_l.scripts.phase_l_l5_train_scale_calibration_v1y import (
    compute_band_scale,
    select_training_assets,
)


def _role_fixture():
    protocol = {
        "evidence_inputs": {
            "acquisition_protocol_sha256": "protocol-hash",
            "acquisition_manifest_sha256": "manifest-hash",
            "independent_asset_audit_sha256": "audithash",
            "role_protocol_sha256": "roleprotocol-hash",
            "role_groups": {
                "exploratory_train": ["TRAIN-1"],
                "exploratory_development": ["DEV-1"],
            }
        }
    }
    role_groups = []
    acquisition_assets = []
    audit_assets = []
    for candidate_id, role in (("TRAIN-1", "exploratory_train"), ("DEV-1", "exploratory_development")):
        assets = []
        for date_index in range(4):
            date_utc = f"2026-01-0{date_index + 1}"
            for band in ("vv", "vh"):
                asset_id = f"{candidate_id}-{date_index}-{band.upper()}"
                sample_path = f"{asset_id}.npz"
                sample_hash = f"hash-{asset_id}"
                assets.append({
                    "asset_id": asset_id,
                    "date_utc": date_utc,
                    "band": band,
                    "sample_path": sample_path,
                    "sample_sha256": sample_hash,
                    "sample_size_bytes": 10,
                })
                acquisition_assets.append({
                    "asset_id": asset_id,
                    "candidate_id": candidate_id,
                    "band": band,
                    "date_utc": date_utc,
                    "status": "complete",
                    "sample": {"path": sample_path, "sha256": sample_hash, "size_bytes": 10},
                    "raster": {"valid_fraction": 1.0},
                })
                audit_assets.append({"asset_id": asset_id, "sample_sha256": sample_hash})
        role_groups.append({"candidate_id": candidate_id, "role": role, "assets": assets})
    role_manifest = {
        "groups": role_groups,
        "untouched_test_or_confirmation": False,
        "status": "FROZEN_EXPLORATORY_ROLES_ONLY_NO_TEST_ROLE",
        "all_groups_previously_pixel_accessed_for_qualification": True,
        "protocol_sha256": "roleprotocol-hash",
        "acquisition_manifest_sha256": "manifest-hash",
        "independent_audit_sha256": "audithash",
        "scope_flags": {"test_set_accessed": False},
    }
    acquisition = {
        "status": "complete",
        "protocol_sha256": "protocol-hash",
        "scope_flags": {"sar_test_set_accessed": False},
        "assets": acquisition_assets,
    }
    audit = {
        "status": "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY",
        "asset_count": 16,
        "protocol_sha256": "protocol-hash",
        "manifest_sha256": "manifest-hash",
        "test_set_accessed": False,
        "scope_flags": {"test_set_accessed": False},
        "assets": audit_assets,
    }
    return protocol, role_manifest, acquisition, audit


def test_scale_is_pooled_train_distribution_and_keeps_bright_tail_unclipped():
    first = np.arange(65536, dtype=np.float32).reshape(256, 256)
    second = (np.arange(65536, dtype=np.float32) * 2).reshape(256, 256)
    arrays = [(first, np.ones_like(first, dtype=bool)) for _ in range(31)]
    arrays.append((second, np.ones_like(second, dtype=bool)))
    result = compute_band_scale(arrays)
    pooled = np.concatenate([first.ravel().astype(np.float64)] * 31 + [second.ravel().astype(np.float64)])
    expected = float(np.quantile(pooled, 0.999, method="linear"))
    assert result["p99_9_linear_intensity_divisor"] == expected
    assert result["training_asset_count"] == 32
    assert result["training_valid_pixel_count"] == 32 * 256 * 256
    assert result["values_above_scale_are_clipped"] is False


def test_calibration_rejects_partial_valid_masks_and_nonfinite_or_negative_values():
    values = np.ones((256, 256), dtype=np.float32)
    partial = np.ones_like(values, dtype=bool)
    partial[0, 0] = False
    with pytest.raises(ValueError, match="100%有效"):
        compute_band_scale([(values, partial)] * 32)
    invalid = values.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="有限且非负"):
        compute_band_scale([(invalid, np.ones_like(partial))] * 32)
    negative = values.copy()
    negative[0, 0] = -1
    with pytest.raises(ValueError, match="有限且非负"):
        compute_band_scale([(negative, np.ones_like(partial))] * 32)


def test_training_asset_selection_excludes_development_pixel_assets():
    protocol, roles, acquisition, audit = _role_fixture()
    selected = select_training_assets(protocol, roles, acquisition, audit)
    assert len(selected) == 8
    assert all(item["candidate_id"] == "TRAIN-1" for item in selected)
    assert not any(item["candidate_id"] == "DEV-1" for item in selected)


def test_training_asset_selection_fails_closed_on_unexpected_roles_and_hashes():
    protocol, roles, acquisition, audit = _role_fixture()
    acquisition["scope_flags"]["evaluation_l4_accessed"] = True
    with pytest.raises(ValueError, match="禁止的数据角色"):
        select_training_assets(protocol, roles, acquisition, audit)

    protocol, roles, acquisition, audit = _role_fixture()
    acquisition["assets"][0]["sample"]["sha256"] = "changed"
    with pytest.raises(ValueError, match="不符"):
        select_training_assets(protocol, roles, acquisition, audit)
