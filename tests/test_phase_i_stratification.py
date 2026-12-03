from __future__ import annotations

from collections import Counter

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    PHASE_I_GROUP_RANGES,
    SCENE_TYPES,
    _scene_type,
    select_balanced_group_subset,
    stratified_generator_modes,
)


def _assert_strata_balanced(group_ids: list[int], modes: dict[int, str]) -> None:
    counts = Counter((_scene_type(group_id), modes[group_id]) for group_id in group_ids)
    mode_counts = Counter(modes[group_id] for group_id in group_ids)
    assert abs(mode_counts["phase_g_port"] - mode_counts["independent"]) <= 1
    for scene_type in SCENE_TYPES:
        assert abs(counts[(scene_type, "phase_g_port")] - counts[(scene_type, "independent")]) <= 1


@pytest.mark.parametrize(
    ("role", "count"),
    [("i1_train_v2", 512), ("i1_selection_v2", 256)],
)
def test_i1_generator_stratified_subset_is_balanced_and_reproducible(role: str, count: int):
    start, stop = PHASE_I_GROUP_RANGES[role]
    group_ids = list(range(start, stop))
    modes = stratified_generator_modes(group_ids)
    subset = select_balanced_group_subset(group_ids, modes, count)

    assert len(subset) == count
    assert set(subset) <= set(group_ids)
    _assert_strata_balanced(subset, modes)
    assert select_balanced_group_subset(list(reversed(group_ids)), modes, count) == subset


def test_i1_subset_fails_closed_when_balanced_strata_cannot_be_filled():
    group_ids = [11_000_000, 11_000_001, 11_000_002]
    modes = {11_000_000: "phase_g_port", 11_000_001: "phase_g_port", 11_000_002: "independent"}

    with pytest.raises(ValueError, match="balanced subset"):
        select_balanced_group_subset(group_ids, modes, 3)
