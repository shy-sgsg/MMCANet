from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import PHASE_I_GROUP_RANGES


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "protocols/mmcanet_phase_j/jr6_te1_independent_replication_v1r1.json"


def _jr6_module():
    spec = importlib.util.spec_from_file_location("phase_jr6_te1_under_test", ROOT / "scripts/phase_jr6_te1.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_jr6_protocol_freezes_disjoint_fresh_cohorts_and_exact_te1_pair():
    assert PROTOCOL_PATH.is_file()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    contracts = protocol["data_contract"]
    cohorts = contracts["cohorts"]
    expected = {
        "train": (210_000_000, 210_008_192, "independent"),
        "selection": (220_000_000, 220_000_256, "independent"),
        "screen_same_generator": (230_000_000, 230_000_512, "independent"),
        "screen_second_generator": (240_000_000, 240_000_512, "phase_g_port"),
    }
    seen: set[int] = set()
    for name, (start, stop, generator) in expected.items():
        role = cohorts[name]["group_role"]
        assert role in PHASE_I_GROUP_RANGES
        assert PHASE_I_GROUP_RANGES[role] == (start, stop)
        assert cohorts[name]["id_range"] == [start, stop]
        assert cohorts[name]["count"] == stop - start
        assert cohorts[name]["generator_mode"] == generator
        ids = set(range(start, stop))
        assert not (ids & seen)
        seen |= ids
        assert all(
            not (start < old_stop and old_start < stop)
            for old_start, old_stop in PHASE_I_GROUP_RANGES.values()
            if (old_start, old_stop) != (start, stop)
        )
    assert contracts["looks"] == [1, 2, 4, 8]
    assert protocol["training"]["updates"] == 40_000
    assert protocol["training"]["batch_size"] == 32
    assert protocol["training"]["amp_growth_interval"] > protocol["training"]["updates"]
    assert protocol["training"]["seeds"] == [202612041, 202612042, 202612043]
    assert protocol["training"]["model"] == "edsr"
    assert protocol["training"]["losses"]["M0"]["weights"] == {"pixel": 1.0, "edge": 0.0}
    assert protocol["training"]["losses"]["M1"]["weights"] == {"pixel": 1.0, "edge": 0.05}
    assert protocol["screening"]["evaluation_after_all_checkpoints"] is True
    assert protocol["authorization_and_resources"]["gpu_hours_cap"] is None
    assert protocol["amendment"]["parent_protocol_id"] == "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1"
    assert protocol["amendment"]["screen_results_accessed"] is False


def test_jr6_v1r2_uses_resumable_batch32_protocol_after_measured_preflight():
    protocol = _jr6_module().load_jr6_protocol()
    assert protocol["protocol_id"] == "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1R2"
    assert protocol["training"]["batch_size"] == 32
    assert protocol["training"]["checkpoint_every_updates"] == 500
    assert protocol["training"]["runs_subdirectory"] == "runs_v1r2"
    assert protocol["amendment"]["batch_parallelism_preflight"]["adopt_batch64"] is False
    assert protocol["authorization_and_resources"]["gpu_hours_cap"] is None


def test_training_manifest_hash_verification_defers_screen_payloads():
    deferred_paths = _jr6_module()._deferred_payload_paths
    manifest = {
        "cohorts": {
            "train": {"scene_bank": "train.npy"},
            "selection": {"scene_bank": "selection.npy", "fixed_noise_bank": "selection_noise.npy"},
            "screen_same_generator": {"scene_bank": "screen_a.npy", "fixed_noise_bank": "screen_a_noise.npy"},
            "screen_second_generator": {"scene_bank": "screen_b.npy", "fixed_noise_bank": "screen_b_noise.npy"},
        },
        "spatial_correlated_noise": {
            "screen_same_generator": {"path": "data/screen_a_spatial.npy"},
            "screen_second_generator": {"path": "data/screen_b_spatial.npy"},
        },
    }
    deferred = deferred_paths(manifest, {"train", "selection"})
    assert "data/train.npy" not in deferred
    assert "data/selection.npy" not in deferred
    assert deferred == {
        "data/screen_a.npy", "data/screen_a_noise.npy", "data/screen_b.npy",
        "data/screen_b_noise.npy", "data/screen_a_spatial.npy", "data/screen_b_spatial.npy",
    }
    assert deferred_paths(manifest, None) == set()


def test_training_run_manifest_must_bind_current_data_manifest_hash():
    module = _jr6_module()
    valid_sha = "a" * 64
    module.require_data_manifest_binding({"data_manifest_sha256": valid_sha}, valid_sha)
    with pytest.raises(ValueError, match="training data manifest hash"):
        module.require_data_manifest_binding({"data_manifest_sha256": "b" * 64}, valid_sha)


def test_data_manifest_accepts_unchanged_v1_protocol_ancestor(tmp_path: Path):
    module = _jr6_module()
    protocol = module.load_jr6_protocol()
    v1_path = ROOT / "protocols/mmcanet_phase_j/jr6_te1_independent_replication_v1.json"
    output_root = tmp_path
    data_root = output_root / "data"
    data_root.mkdir()
    manifest = {
        "protocol_id": "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1",
        "protocol_sha256": module._sha256_file(v1_path),
        "cohorts": {},
        "spatial_correlated_noise": {},
        "files": {},
    }

    def add_payload(relative_path: str, content: bytes) -> None:
        path = output_root / relative_path
        path.write_bytes(content)
        manifest["files"][relative_path] = {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }

    for name, cohort in protocol["data_contract"]["cohorts"].items():
        ids = module.group_ids_for_role(cohort["group_role"])
        scene_manifest_name = f"{name}_scenes.npy.manifest.json"
        scene_manifest = {
            "records": [
                {"group_id": group_id, "generator_mode": cohort["generator_mode"]}
                for group_id in ids
            ]
        }
        (data_root / scene_manifest_name).write_text(json.dumps(scene_manifest), encoding="utf-8")
        entry = {
            "group_role": cohort["group_role"],
            "count": cohort["count"],
            "generator_mode": cohort["generator_mode"],
            "group_ids_sha256": hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
            "scene_manifest": scene_manifest_name,
            "scene_bank": f"{name}_scenes.npy",
        }
        add_payload(f"data/{entry['scene_bank']}", f"{name}-scenes".encode())
        if name != "train":
            entry["fixed_noise_manifest"] = f"{name}_noise.npy.manifest.json"
            entry["fixed_noise_bank"] = f"{name}_noise.npy"
            noise_manifest = {"group_ids": ids, "looks_levels": protocol["data_contract"]["looks"]}
            (data_root / entry["fixed_noise_manifest"]).write_text(json.dumps(noise_manifest), encoding="utf-8")
            add_payload(f"data/{entry['fixed_noise_bank']}", f"{name}-noise".encode())
        manifest["cohorts"][name] = entry

    for role in protocol["screening"]["spatial_correlated_stress"]["screen_roles"]:
        relative_path = f"data/{role}_spatial.npy"
        add_payload(relative_path, f"{role}-spatial".encode())
        manifest["spatial_correlated_noise"][role] = {"path": relative_path}

    (output_root / "data_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    verified = module.verify_data_manifest(output_root, payload_roles={"train", "selection"})

    assert verified["protocol_id"] == "PHASE-JR6-TE1-INDEPENDENT-REPLICATION-V1"
    assert "data/screen_same_generator_scenes.npy" in verified["payload_sha256_verification_deferred"]


def test_correlated_gamma_noise_is_seeded_unit_mean_and_inverse_looks_variance():
    spatial_correlated_gamma_noise = _jr6_module().spatial_correlated_gamma_noise

    first = spatial_correlated_gamma_noise(count=64, size=48, looks=4, seed=171, sigma=1.0)
    second = spatial_correlated_gamma_noise(count=64, size=48, looks=4, seed=171, sigma=1.0)
    assert first.shape == (64, 48, 48)
    assert np.array_equal(first, second)
    assert np.isfinite(first).all()
    assert float(first.mean()) == pytest.approx(1.0, abs=0.035)
    assert float(first.var()) == pytest.approx(0.25, abs=0.035)
    horizontal = np.corrcoef(first[:, :, :-1].ravel(), first[:, :, 1:].ravel())[0, 1]
    assert horizontal > 0.05


def test_screen_gate_requires_all_six_hash_bound_checkpoints(tmp_path: Path):
    module = _jr6_module()
    load_jr6_protocol = module.load_jr6_protocol
    require_complete_training_matrix = module.require_complete_training_matrix

    protocol = load_jr6_protocol()
    runs_root = tmp_path / protocol["training"].get("runs_subdirectory", "runs")
    data_manifest_path = tmp_path / "data_manifest.json"
    data_manifest_path.write_text("{}\n", encoding="utf-8")
    data_manifest_sha = module._sha256_file(data_manifest_path)
    with pytest.raises(RuntimeError, match="六个"):
        require_complete_training_matrix(tmp_path, protocol)

    for variant, loss in protocol["training"]["losses"].items():
        for seed in protocol["training"]["seeds"]:
            run_dir = runs_root / f"{variant}_seed_{seed}"
            run_dir.mkdir(parents=True)
            checkpoint = run_dir / "best.pt"
            checkpoint.write_bytes(f"{variant}:{seed}".encode())
            config = {
                "seed": seed,
                "updates": protocol["training"]["updates"],
                "loss_name": "pixel" if variant == "M0" else "pixel_edge",
                "loss_weights": loss["weights"],
                "batch_size": protocol["training"]["batch_size"],
                "learning_rate": protocol["training"]["learning_rate"],
                "model_name": protocol["training"]["model"],
                "look_levels": protocol["data_contract"]["looks"],
                "online_noise": protocol["training"]["online_noise"],
                "conditioned": protocol["training"]["conditioned"],
                "channels": protocol["training"]["channels"],
                "blocks": protocol["training"]["blocks"],
                "multiscale": protocol["training"]["multiscale"],
                "dual_branch": protocol["training"]["dual_branch"],
                "embed_dim": protocol["training"]["embed_dim"],
                "selection_every": protocol["training"]["selection_every"],
                "amp": protocol["training"]["amp"],
                "amp_initial_scale": protocol["training"]["amp_initial_scale"],
                "amp_growth_interval": protocol["training"]["amp_growth_interval"],
                "warmup_updates": protocol["training"]["warmup_updates"],
                "schedule_horizon_updates": protocol["training"]["schedule_horizon_updates"],
                "checkpoint_every_updates": protocol["training"]["checkpoint_every_updates"],
            }
            config_path = run_dir / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
            (run_dir / "runtime.json").write_text(json.dumps({
                "updates": protocol["training"]["updates"],
                "checkpoint_sha256": checkpoint_sha,
                "parameters": {"total": protocol["training"]["parameters_expected"]},
            }), encoding="utf-8")
            manifest = {
                "checkpoint_sha256": checkpoint_sha,
                "config_sha256": config_sha,
                "protocol_id": protocol["protocol_id"],
                "protocol_sha256": module._sha256_file(module.PROTOCOL_PATH),
                "seed": seed,
                "variant": variant,
                "updates": protocol["training"]["updates"],
                "loss_name": config["loss_name"],
                    "data_manifest_sha256": data_manifest_sha,
                "jr6_training_source_sha256": module._sha256_file(module.ROOT / protocol["training"]["source_code"]),
            }
            (run_dir / "jr6_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    matrix = require_complete_training_matrix(tmp_path, protocol)
    assert len(matrix) == 6
    selected_manifest = next(iter(matrix.values())).parent / "jr6_manifest.json"
    selected_run = json.loads(selected_manifest.read_text(encoding="utf-8"))
    selected_run["data_manifest_sha256"] = "b" * 64
    selected_manifest.write_text(json.dumps(selected_run), encoding="utf-8")
    with pytest.raises(ValueError, match="training data manifest hash"):
        require_complete_training_matrix(tmp_path, protocol)
    assert {path.name for path in matrix.values()} == {"best.pt"}
    selected_run["data_manifest_sha256"] = data_manifest_sha
    selected_manifest.write_text(json.dumps(selected_run), encoding="utf-8")
    matrix[("M1", protocol["training"]["seeds"][0])].write_bytes(b"tampered")
    with pytest.raises(ValueError, match="哈希"):
        require_complete_training_matrix(tmp_path, protocol)
