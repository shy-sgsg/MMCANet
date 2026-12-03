from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    sample_gamma_noise,
    write_fixed_noise_bank,
)


@pytest.mark.parametrize("looks", [3, 6])
def test_gamma_noise_supports_unseen_positive_integer_looks(looks):
    first = sample_gamma_noise((200_000,), looks=looks, seed=1776)
    second = sample_gamma_noise((200_000,), looks=looks, seed=1776)

    assert first.dtype == np.float32
    assert np.array_equal(first, second)
    assert float(first.mean()) == pytest.approx(1.0, abs=0.015)
    assert float(first.var()) == pytest.approx(1.0 / looks, rel=0.06)


@pytest.mark.parametrize("looks", [0, -1, 3.5, True])
def test_gamma_noise_rejects_invalid_look_values(looks):
    with pytest.raises(ValueError):
        sample_gamma_noise((16,), looks=looks, seed=3)


def test_fixed_noise_bank_preserves_declared_unseen_look_axis_and_manifest(tmp_path):
    path = tmp_path / "noise.npy"
    levels = (1, 2, 3, 4, 6, 8)
    manifest = write_fixed_noise_bank(path, [31_000_000, 31_000_001], looks_levels=levels, size=32)

    bank = np.load(path)
    saved_manifest = json.loads(path.with_suffix(".npy.manifest.json").read_text(encoding="utf-8"))
    assert bank.shape == (2, len(levels), 1, 16, 16)
    assert manifest["looks_levels"] == list(levels)
    assert saved_manifest["looks_levels"] == list(levels)
    assert [(row["group_id"], row["looks"]) for row in saved_manifest["records"]] == [
        (group_id, look) for group_id in (31_000_000, 31_000_001) for look in levels
    ]
    assert saved_manifest["test_set_accessed"] is False
    assert saved_manifest["test_set_used"] is False


@pytest.mark.parametrize("levels", [(1, 3, 3), (1, 0), (True, 4)])
def test_fixed_noise_bank_rejects_duplicate_or_invalid_levels(tmp_path, levels):
    with pytest.raises(ValueError):
        write_fixed_noise_bank(tmp_path / "noise.npy", [31_000_000], looks_levels=levels, size=32)
