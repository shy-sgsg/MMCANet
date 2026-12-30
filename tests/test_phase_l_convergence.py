import csv
import hashlib
import json
from pathlib import Path

import pytest

from scripts.phase_l_convergence import analyze_l1_convergence
from scripts.phase_l_training import _source_hashes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_stage_fixture(
    stage_dir: Path,
    *,
    updates: int,
    slope: float,
    selection_role: str,
    training_role: str,
    fingerprint: dict,
) -> None:
    stage_dir.mkdir(parents=True)
    configuration = {
        "updates": updates,
        "selection_target_role": selection_role,
        "training_target_role": training_role,
        "condition_dim": None,
        "train_condition_vectors_sha256": None,
        "selection_condition_vectors_sha256": None,
        "selection_every": 500,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    config_path = stage_dir / "config.json"
    _write_json(config_path, configuration)
    checkpoint_path = stage_dir / "checkpoints/best.pt"
    checkpoint_path.parent.mkdir(parents=True)
    checkpoint_path.write_bytes(f"best-{stage_dir.name}".encode("utf-8"))
    config_sha = _sha256(config_path)
    checkpoint_sha = _sha256(checkpoint_path)
    manifest_path = stage_dir / "manifest.json"
    _write_json(manifest_path, {
        "status": "complete",
        "configured_updates": updates,
        "completed_updates": updates,
        "training_target_role": training_role,
        "selection_target_role": selection_role,
        "test_set_accessed": False,
        "test_set_used": False,
        "source_sha256": _source_hashes(),
        "input_fingerprint": fingerprint,
        "config_sha256": config_sha,
        "checkpoint_sha256": {"best.pt": checkpoint_sha},
    })
    manifest_sha = _sha256(manifest_path)
    _write_json(stage_dir / "checkpoint_freeze.json", {
        "run_id": stage_dir.name,
        "checkpoint": "checkpoints/best.pt",
        "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "test_set_accessed": False,
        "test_set_used": False,
    })
    _write_json(stage_dir / "runtime.json", {"status": "complete"})
    with (stage_dir / "selection_log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("update", "selection_psnr_db", "selection_target_role"))
        writer.writeheader()
        for step in range(500, updates + 1, 500):
            writer.writerow({
                "update": step,
                "selection_psnr_db": 20.0 + slope * step / 1000.0,
                "selection_target_role": selection_role,
            })


def _make_completed_matrix(root: Path, *, slopes=(0.01, 0.03), updates=20_000) -> None:
    arms = ["L1-A", "L1-B"]
    seed = 20261216
    train_hashes = {
        "input_lr": "train-input",
        "clean_hr": "train-clean-hr",
        "noisy_reference_hr": "train-noisy-hr",
        "clean_lr": "train-clean-lr",
        "noisy_reference_lr": "train-noisy-lr",
    }
    development_hashes = {
        "input_lr": "dev-input",
        "clean_hr": "dev-clean-hr",
        "clean_lr": "dev-clean-lr",
    }
    roles = {
        "train": {
            "role": "train",
            "group_ids": [1001, 1002],
            "group_ids_sha256": "train-groups",
            "condition_vectors_sha256": "train-conditions",
            "conditions_per_group": [{}, {}],
            "array_sha256": {**train_hashes, "condition_vectors": "train-conditions"},
        },
        "development": {
            "role": "development",
            "group_ids": [2001, 2002],
            "group_ids_sha256": "dev-groups",
            "condition_vectors_sha256": "dev-conditions",
            "conditions_per_group": [{}, {}],
            "array_sha256": {**development_hashes, "condition_vectors": "dev-conditions"},
        },
    }
    _write_json(root / "matrix_config.json", {
        "seed": seed,
        "updates_per_arm": updates,
        "arms": arms,
        "training_conditions": {},
    })
    _write_json(root / "dataset_manifest.json", {
        "roles": roles,
        "test_set_accessed": False,
        "test_set_used": False,
    })
    _write_json(root / "matrix_status.json", {
        "status": "complete",
        "completed_arms": arms,
        "test_set_accessed": False,
        "test_set_used": False,
    })
    _write_json(root / "matrix_results.json", [{"arm_id": arm} for arm in arms])

    common_fingerprint = {
        "dataset_roles": {"train": 2, "development": 2},
        "train_group_ids_sha256": "train-groups",
        "development_group_ids_sha256": "dev-groups",
        "train_condition_vectors_sha256": None,
        "development_condition_vectors_sha256": "dev-conditions",
        "train_input_sha256": "train-input",
        "development_input_sha256": "dev-input",
        "test_set_accessed": False,
        "test_set_used": False,
    }
    for arm, slope in zip(arms, slopes):
        stage_dir = root / "runs" / f"{arm.lower().replace('-', '_')}_s{seed}"
        supervision = "clean" if arm == "L1-A" else "noisy"
        target_key = "clean_hr" if supervision == "clean" else "noisy_reference_hr"
        fingerprint = {
            **common_fingerprint,
            "clean_development_target_sha256": development_hashes["clean_hr"],
            "training_target_sha256": train_hashes[target_key],
        }
        _write_stage_fixture(
            stage_dir,
            updates=updates,
            slope=slope,
            selection_role="clean_development_hr",
            training_role=f"{supervision}_hr_target",
            fingerprint=fingerprint,
        )


def test_l1_convergence_reruns_all_arms_if_one_stage_is_still_improving(tmp_path):
    _make_completed_matrix(tmp_path)
    report = analyze_l1_convergence(tmp_path)

    assert report["decision"] == "RERUN_ALL_PAIRED_ARMS_AT_NEXT_COMMON_BUDGET"
    assert report["current_common_updates_per_arm"] == 20_000
    assert report["next_common_updates_per_arm"] == 25_000
    assert [row["under_converged"] for row in report["stage_reports"]] == [False, True]
    assert report["test_set_accessed"] is False
    assert report["test_set_used"] is False


def test_l1_convergence_rejects_input_hash_mismatch(tmp_path):
    _make_completed_matrix(tmp_path, slopes=(0.0, 0.0))
    dataset_path = tmp_path / "dataset_manifest.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset["roles"]["train"]["group_ids_sha256"] = "wrong-train-groups"
    _write_json(dataset_path, dataset)

    with pytest.raises(ValueError, match="输入/目标指纹"):
        analyze_l1_convergence(tmp_path)


def test_l1_convergence_refuses_non_development_roles(tmp_path):
    _make_completed_matrix(tmp_path, slopes=(0.0, 0.0))
    dataset_path = tmp_path / "dataset_manifest.json"
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset["roles"]["evaluation"] = {"role": "evaluation", "group_ids": [3001]}
    _write_json(dataset_path, dataset)

    with pytest.raises(ValueError, match="只接受 train/development"):
        analyze_l1_convergence(tmp_path)


def test_l1_convergence_checks_both_cascade_stages_and_binds_stage2_to_stage1(tmp_path):
    _make_completed_matrix(tmp_path, slopes=(0.0, 0.0))
    seed = 20261216
    matrix_config = json.loads((tmp_path / "matrix_config.json").read_text(encoding="utf-8"))
    matrix_config["arms"] = ["L1-E"]
    _write_json(tmp_path / "matrix_config.json", matrix_config)
    _write_json(tmp_path / "matrix_status.json", {
        "status": "complete",
        "completed_arms": ["L1-E"],
        "test_set_accessed": False,
        "test_set_used": False,
    })
    _write_json(tmp_path / "matrix_results.json", [{"arm_id": "L1-E"}])

    dataset = json.loads((tmp_path / "dataset_manifest.json").read_text(encoding="utf-8"))
    train = dataset["roles"]["train"]
    development = dataset["roles"]["development"]
    common = {
        "dataset_roles": {"train": 2, "development": 2},
        "train_group_ids_sha256": train["group_ids_sha256"],
        "development_group_ids_sha256": development["group_ids_sha256"],
        "train_condition_vectors_sha256": None,
        "development_condition_vectors_sha256": development["condition_vectors_sha256"],
        "train_input_sha256": train["array_sha256"]["input_lr"],
        "development_input_sha256": development["array_sha256"]["input_lr"],
        "test_set_accessed": False,
        "test_set_used": False,
    }
    run_dir = tmp_path / "runs" / f"l1_e_s{seed}"
    stage1_dir = run_dir / "stage1_denoiser"
    stage1_fingerprint = {
        **common,
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "training_target_sha256": train["array_sha256"]["clean_lr"],
        "stage": "LR denoiser",
    }
    _write_stage_fixture(
        stage1_dir,
        updates=10_000,
        slope=0.0,
        selection_role="clean_development_lr",
        training_role="clean_lr_reference",
        fingerprint=stage1_fingerprint,
    )
    stage1_checkpoint_sha = _sha256(stage1_dir / "checkpoints/best.pt")
    stage2_fingerprint = {
        **common,
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "training_target_sha256": train["array_sha256"]["clean_hr"],
        "stage": "HR super-resolution",
        "denoiser_best_checkpoint_sha256": stage1_checkpoint_sha,
    }
    _write_stage_fixture(
        run_dir / "stage2_super_resolution",
        updates=10_000,
        slope=0.03,
        selection_role="clean_development_hr",
        training_role="clean_hr_reference_after_frozen_denoiser",
        fingerprint=stage2_fingerprint,
    )

    report = analyze_l1_convergence(tmp_path)

    assert report["next_common_updates_per_arm"] == 25_000
    assert [row["selection_target_role"] for row in report["stage_reports"]] == [
        "clean_development_lr",
        "clean_development_hr",
    ]
    assert report["stage_reports"][0]["selection_target_hash_audit"]["known_legacy_inherited_clean_hr_hash"] is True
    assert [row["under_converged"] for row in report["stage_reports"]] == [False, True]
