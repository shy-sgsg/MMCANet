from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.phase_k_screen_integrity import expected_group_metadata, sha256_file, verify_capture_chain


def _make_chain(root):
    csv_path = root / "screen.csv"
    csv_path.write_text("method_id,seed,cohort,group_id\nK-A0,11,screen_a,720000000\n", encoding="utf-8")

    source_files = {
        "scripts/phase_k_screen_capture.py": "capture script fixture\n",
        "scripts/phase_k_screen_validation.py": "screen validator fixture\n",
        "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json": "{}\n",
    }
    for relative, contents in source_files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
    source_hashes = {relative: sha256_file(root / relative) for relative in source_files}

    cohorts = {}
    cohort_manifests = {}
    for index, role in enumerate(("screen_a", "screen_b", "screen_c")):
        start = (720 + index * 10) * 1_000_000
        frozen = {
            "count": 1,
            "group_id_start": start,
            "group_id_stop_exclusive": start + 1,
            "scene_types": ["uniform_background"],
            "looks": [1],
            "psf_sigmas": [0.0],
            "noise_correlation_scales": [1.0],
        }
        manifest_path = root / "manifests" / f"{role}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(frozen), encoding="utf-8")
        manifest_sha = sha256_file(manifest_path)
        cohort_manifests[role] = {
            "manifest": frozen,
            "path": str(manifest_path.relative_to(root)),
            "sha256": manifest_sha,
        }
        cohort_path = root / "capture" / "cohorts" / f"{role}.npz"
        cohort_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cohort_path,
            group_ids=np.asarray([start], dtype=np.int64),
            scene_types=np.asarray(["uniform_background"], dtype="U32"),
            looks=np.asarray([1], dtype=np.int16),
            psf_sigmas=np.asarray([0.0], dtype=np.float32),
            noise_correlation_scales=np.asarray([1.0], dtype=np.float32),
            references=np.zeros((1, 2, 2), dtype=np.float32),
            inputs=np.zeros((1, 1, 1), dtype=np.float32),
        )
        cohorts[role] = {
            "source_manifest_sha256": manifest_sha,
            "cohort_indices": [0],
            "group_ids": [start],
            "scene_types": ["uniform_background"],
            "looks": [1],
            "psf_sigmas": [0.0],
            "noise_correlation_scales": [1.0],
            "capture_file": str(cohort_path.relative_to(root)),
            "capture_file_sha256": sha256_file(cohort_path),
        }

    prediction_path_by_role = {}
    for index, role in enumerate(("screen_a", "screen_b", "screen_c")):
        run_path = root / "capture" / "predictions" / "K-A0_s11" / f"{role}.npz"
        run_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            run_path,
            indices=np.asarray([0], dtype=np.int16),
            group_ids=np.asarray([720_000_000 + index * 10_000_000], dtype=np.int64),
            predictions=np.zeros((1, 2, 2), dtype=np.float32),
        )
        prediction_path_by_role[role] = {
            "path": str(run_path.relative_to(root)),
            "sha256": sha256_file(run_path),
            "indices": [0],
            "group_ids": [720_000_000 + index * 10_000_000],
        }

    capture = {
        "screen_access_count": 1,
        "test_set_accessed": False,
        "test_set_used": False,
        "qualitative_protocol": "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json",
        "qualitative_protocol_sha256": source_hashes["protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json"],
        "script_sha256": source_hashes["scripts/phase_k_screen_capture.py"],
        "screen_validator_source": "scripts/phase_k_screen_validation.py",
        "screen_validator_source_sha256": source_hashes["scripts/phase_k_screen_validation.py"],
        "cohorts": cohorts,
        "runs": {"K-A0_s11": {}},
        "prediction_files": {"K-A0_s11": prediction_path_by_role},
    }
    capture_path = root / "capture" / "capture_manifest.json"
    capture_path.parent.mkdir(parents=True, exist_ok=True)
    capture_path.write_text(json.dumps(capture), encoding="utf-8")
    completion = {
        "screen_access_count": 1,
        "test_set_accessed": False,
        "test_set_used": False,
        "result_csv": str(csv_path.relative_to(root)),
        "result_csv_sha256": sha256_file(csv_path),
        "qualitative_capture_manifest": str(capture_path.relative_to(root)),
        "qualitative_capture_manifest_sha256": sha256_file(capture_path),
        "qualitative_capture_script_sha256": source_hashes["scripts/phase_k_screen_capture.py"],
        "screen_validator_source_sha256": source_hashes["scripts/phase_k_screen_validation.py"],
        "cohort_manifests": cohort_manifests,
    }
    return completion, csv_path, capture_path, prediction_path_by_role["screen_a"]["path"], cohorts["screen_a"]["capture_file"]


def test_capture_chain_verifies_csv_cohort_and_prediction_hashes(tmp_path):
    completion, _, _, _, _ = _make_chain(tmp_path)
    _, capture, verified = verify_capture_chain(tmp_path, completion)
    assert capture["screen_access_count"] == 1
    assert len(verified) == 14


@pytest.mark.parametrize(
    ("relative_path", "expected_error"),
    [
        ("scripts/phase_k_screen_capture.py", "捕获脚本 SHA256"),
        ("scripts/phase_k_screen_validation.py", "行校验源码路径或 SHA256"),
        ("protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json", "定性样本协议路径或 SHA256"),
    ],
)
def test_capture_chain_rejects_modified_protocol_or_source(tmp_path, relative_path, expected_error):
    completion, _, _, _, _ = _make_chain(tmp_path)
    source_path = tmp_path / relative_path
    source_path.write_text(source_path.read_text(encoding="utf-8") + "modified\n", encoding="utf-8")
    with pytest.raises(ValueError, match=expected_error):
        verify_capture_chain(tmp_path, completion)


def test_capture_chain_rejects_modified_screen_csv(tmp_path):
    completion, csv_path, _, _, _ = _make_chain(tmp_path)
    csv_path.write_text(csv_path.read_text(encoding="utf-8") + "K-A1,11,screen_a,720000000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV.*SHA256"):
        verify_capture_chain(tmp_path, completion)


def test_capture_chain_rejects_modified_prediction_array(tmp_path):
    completion, _, _, relative, _ = _make_chain(tmp_path)
    prediction_path = tmp_path / relative
    np.savez_compressed(
        prediction_path,
        indices=np.asarray([0], dtype=np.int16),
        group_ids=np.asarray([720_000_000], dtype=np.int64),
        predictions=np.ones((1, 2, 2), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="NPZ.*SHA256 不符"):
        verify_capture_chain(tmp_path, completion)


def test_capture_chain_rejects_modified_cohort_array(tmp_path):
    completion, _, _, _, relative = _make_chain(tmp_path)
    cohort_path = tmp_path / relative
    np.savez_compressed(
        cohort_path,
        group_ids=np.asarray([720_000_001], dtype=np.int64),
        scene_types=np.asarray(["uniform_background"], dtype="U32"),
        looks=np.asarray([1], dtype=np.int16),
        psf_sigmas=np.asarray([0.0], dtype=np.float32),
        noise_correlation_scales=np.asarray([1.0], dtype=np.float32),
        references=np.zeros((1, 2, 2), dtype=np.float32),
        inputs=np.zeros((1, 1, 1), dtype=np.float32),
    )
    with pytest.raises(ValueError, match="cohort NPZ.*SHA256"):
        verify_capture_chain(tmp_path, completion)


def test_expected_group_metadata_maps_each_frozen_cohort_manifest():
    entries = {
        role: {
            "manifest": {
                "count": 2,
                "group_id_start": start,
                "group_id_stop_exclusive": start + 2,
                "scene_types": ["uniform", "lines"],
                "looks": [1, 4],
                "psf_sigmas": [0.0, 0.5],
                "noise_correlation_scales": [1.0, 2.0],
            }
        }
        for role, start in (("screen_a", 720), ("screen_b", 730), ("screen_c", 740))
    }
    mapped = expected_group_metadata(entries)
    assert mapped["screen_b"][731] == {
        "scene_type": "lines",
        "looks": 4,
        "psf_sigma": 0.5,
        "noise_correlation_scale": 2.0,
    }
