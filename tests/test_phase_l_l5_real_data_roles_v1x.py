import hashlib
import json

import pytest

from phase_l.scripts.phase_l_l5_real_data_roles_v1x import build_role_manifest


def _fixtures():
    protocol = json.loads(
        open("protocols/phase_l/phase_l_l5_real_data_group_roles_v1x.json", encoding="utf-8").read()
    )
    protocol["evidence_inputs"]["v1t_acquisition_protocol"] = (
        "protocols/phase_l/phase_l_l5_mpc_sentinel1_12group_window_read_v1t.json"
    )
    acquisition_protocol = json.loads(
        open(protocol["evidence_inputs"]["v1t_acquisition_protocol"], encoding="utf-8").read()
    )
    assets = []
    audit_assets = []
    groups = []
    for group in acquisition_protocol["groups"]:
        candidate_id = group["candidate_id"]
        for item in group["metadata_group"]["items"]:
            for band in ("vv", "vh"):
                asset_id = f"{candidate_id}__{item['date_utc'].replace('-', '')}__{band.upper()}"
                sample_hash = hashlib.sha256(asset_id.encode()).hexdigest()
                assets.append({
                    "asset_id": asset_id,
                    "candidate_id": candidate_id,
                    "date_utc": item["date_utc"],
                    "band": band,
                    "item_id": item["item_id"],
                    "status": "complete",
                    "sample": {"path": asset_id + ".npz", "sha256": sample_hash, "size_bytes": 1},
                    "raster": {
                        "crs_authority": "EPSG:32632",
                        "window_geo_transform": [0, 10, 0, 0, 0, -10],
                        "window_shape_pixels": [256, 256],
                        "valid_fraction": 1.0,
                    },
                })
                audit_assets.append({"asset_id": asset_id, "sample_sha256": sample_hash})
        groups.append({"candidate_id": candidate_id, "pixel_grid_aligned_across_vv_vh_and_dates": True})
    acquisition = {
        "status": "complete",
        "protocol_sha256": protocol["evidence_inputs"]["v1t_acquisition_protocol_sha256"],
        "scope_flags": {
            "sar_test_set_accessed": False,
            "training_started": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        },
        "assets": assets,
    }
    audit = {
        "status": "PASS_ASSET_READS_AND_SAMPLE_INTEGRITY",
        "asset_count": 96,
        "protocol_sha256": protocol["evidence_inputs"]["v1t_acquisition_protocol_sha256"],
        "manifest_sha256": protocol["evidence_inputs"]["v1t_acquisition_manifest_sha256"],
        "test_set_accessed": False,
        "training_started": False,
        "assets": audit_assets,
        "groups": groups,
    }
    return protocol, acquisition, audit


def test_role_manifest_covers_all_groups_and_binds_assets_without_test_role():
    protocol, acquisition, audit = _fixtures()
    result = build_role_manifest(protocol, acquisition, audit)
    assert result["group_counts"] == {"exploratory_train": 8, "exploratory_development": 4}
    assert result["asset_counts"] == {"exploratory_train": 64, "exploratory_development": 32}
    assert result["all_groups_previously_pixel_accessed_for_qualification"] is True
    assert result["untouched_test_or_confirmation"] is False
    assert result["pixel_arrays_read_by_role_registration"] is False
    assert result["scope_flags"]["test_set_accessed"] is False


def test_role_manifest_rejects_group_overlap():
    protocol, acquisition, audit = _fixtures()
    protocol["group_roles"]["exploratory_development"].append("URB-01")
    with pytest.raises(ValueError, match="必须互斥"):
        build_role_manifest(protocol, acquisition, audit)


def test_role_manifest_rejects_hash_mismatch():
    protocol, acquisition, audit = _fixtures()
    acquisition["assets"][0]["sample"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash与独立审计不符"):
        build_role_manifest(protocol, acquisition, audit)


def test_role_manifest_rejects_forbidden_data_role_flag():
    protocol, acquisition, audit = _fixtures()
    acquisition["scope_flags"]["sar_test_set_accessed"] = True
    with pytest.raises(ValueError, match="冻结范围外"):
        build_role_manifest(protocol, acquisition, audit)
