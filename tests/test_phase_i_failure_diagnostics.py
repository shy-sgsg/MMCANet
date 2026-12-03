from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import write_failure_record


def test_failure_record_is_create_once_and_marks_protected_sets_unread(tmp_path: Path):
    run = tmp_path / "run"
    run.mkdir()
    payload = {"update": 4107, "failure_type": "nonfinite_gradient", "amp_scale_at_failure": 131072.0}

    path = write_failure_record(run, payload)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["update"] == 4107
    assert saved["amp_scale_at_failure"] == 131072.0
    assert saved["test_set_accessed"] is False
    assert saved["test_set_used"] is False
    with pytest.raises(FileExistsError):
        write_failure_record(run, payload)
