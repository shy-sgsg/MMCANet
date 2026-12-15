from __future__ import annotations

import numpy as np
import pytest

from scripts.phase_k_data import SCENE_TYPES
from scripts.phase_k_screen_capture import CAPTURE_PER_SCENE, _selection_indices


def test_capture_selection_uses_smallest_group_ids_within_each_scene_type():
    rows = [
        (1000 + scene_index * 100 + offset, scene_type)
        for scene_index, scene_type in enumerate(SCENE_TYPES)
        for offset in (7, 2, 5, 1, 4, 3)
    ]
    rows.reverse()
    group_ids = np.asarray([group_id for group_id, _ in rows], dtype=np.int64)
    scene_types = [scene_type for _, scene_type in rows]

    chosen = _selection_indices(group_ids, scene_types)

    expected = []
    for scene_type in SCENE_TYPES:
        candidates = sorted(
            (int(group_ids[index]), index)
            for index, observed_type in enumerate(scene_types)
            if observed_type == scene_type
        )
        expected.extend(index for _, index in candidates[:CAPTURE_PER_SCENE])
    assert chosen == sorted(expected)
    assert len(chosen) == len(SCENE_TYPES) * CAPTURE_PER_SCENE


def test_capture_selection_fails_when_a_scene_type_has_too_few_groups():
    group_ids = np.arange(len(SCENE_TYPES) * (CAPTURE_PER_SCENE - 1), dtype=np.int64)
    scene_types = [scene_type for scene_type in SCENE_TYPES for _ in range(CAPTURE_PER_SCENE - 1)]
    with pytest.raises(ValueError, match="场景不足"):
        _selection_indices(group_ids, scene_types)


def test_checkpoint_forward_wrapper_captures_the_same_fixed_rows_for_each_cohort(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import torch
    from torch import nn

    from scripts import phase_k_screen_capture as capture
    from scripts import run_phase_k as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(
        runner,
        "_load_protocol",
        lambda: ({"data": {"roles": {role: {"count": 4} for role in capture.ROLE_NAMES}}}, "test-protocol"),
    )
    monkeypatch.setattr(runner, "load_model_checkpoint", lambda path, model: None)
    monkeypatch.setattr(capture, "CAPTURE_ROOT", tmp_path / "capture")
    capture._STATE = {"cohorts": {}, "run_files": {}, "active": None, "cohort_meta": {}}
    for role in capture.ROLE_NAMES:
        capture._STATE["cohorts"][role] = {
            "indices": [1, 3],
            "group_ids": np.asarray([101, 103], dtype=np.int64),
            "scene_types": ["type-a", "type-b"],
        }

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"input_fingerprint": {"method_id": "K-A0"}, "seed": 17}),
        encoding="utf-8",
    )

    class ToyModel(nn.Module):
        def forward(self, inputs):
            return SimpleNamespace(prediction=inputs + 1, coarse=None, proportions=None)

    model = ToyModel()
    capture._wrap_checkpoint_loader()
    runner.load_model_checkpoint(run_dir / "best.pt", model)
    batch = torch.arange(12, dtype=torch.float32).reshape(12, 1, 1, 1).expand(-1, 1, 2, 2)
    model(batch)

    for cohort_index, role in enumerate(capture.ROLE_NAMES):
        path = capture.CAPTURE_ROOT / "predictions" / f"K-A0_s17" / f"{role}.npz"
        with np.load(path, allow_pickle=False) as saved:
            assert saved["indices"].tolist() == [1, 3]
            assert saved["group_ids"].tolist() == [101, 103]
            expected = [cohort_index * 4 + row + 1 for row in (1, 3)]
            assert saved["predictions"][:, 0, 0].tolist() == expected



def test_capture_validator_is_in_screen_source_hash_lineage(monkeypatch):
    from pathlib import Path

    from scripts import phase_k_screen_capture as capture
    from scripts import run_phase_k as runner

    original_validator = runner._validate_screen_rows
    original_source_hashes = runner._source_hashes
    monkeypatch.setattr(runner, "_validate_screen_rows", original_validator)
    monkeypatch.setattr(runner, "_source_hashes", original_source_hashes)

    capture._wrap_screen_validator()
    hashes = runner._source_hashes(("run_phase_k.py", "phase_k_statistics.py"))

    validator_path = Path("scripts/phase_k_screen_validation.py")
    assert runner._validate_screen_rows is not original_validator
    assert callable(runner._validate_screen_rows)
    assert hashes["phase_k_screen_validation.py"] == capture._file_sha256(runner.ROOT / validator_path)
    assert hashes["phase_k_screen_integrity.py"] == capture._file_sha256(runner.ROOT / "scripts/phase_k_screen_integrity.py")


def test_capture_validator_uses_complete_cohort_metadata_not_capture_subset(monkeypatch):
    from scripts import phase_k_screen_capture as capture
    from scripts import run_phase_k as runner

    monkeypatch.setattr(runner, "_validate_screen_rows", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "_source_hashes", lambda names: {})
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    capture._STATE = {
        "expected_group_metadata": {
            role: {
                start + offset: {
                    "scene_type": f"scene-{offset}",
                    "looks": offset + 1,
                    "psf_sigma": float(offset),
                    "noise_correlation_scale": float(offset + 1),
                }
                for offset in (0, 1)
            }
            for role, start in starts.items()
        }
    }
    capture._wrap_screen_validator()
    rows = [
        {
            "method_id": "K-A0",
            "seed": "11",
            "cohort": role,
            "group_id": str(group_id),
            **metadata,
        }
        for role, start in starts.items()
        for group_id, metadata in capture._STATE["expected_group_metadata"][role].items()
    ]

    runner._validate_screen_rows(rows, {("K-A0", 11)}, expected_groups_per_cohort=2)
    rows[0]["scene_type"] = "wrong-scene"
    with pytest.raises(ValueError, match="scene_type 与冻结清单不符"):
        runner._validate_screen_rows(rows, {("K-A0", 11)}, expected_groups_per_cohort=2)
