from __future__ import annotations

import json
from pathlib import Path

from experiments.phase_i_structure_speckle_20261202_code.phase_i_runner import snapshot_run_sources
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import sha256_file


def test_snapshot_run_sources_copies_and_hashes_exact_source_files(tmp_path: Path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    source_a = source_dir / "phase_i_a.py"
    source_b = source_dir / "phase_i_b.py"
    source_a.write_text("a = 1\n", encoding="utf-8")
    source_b.write_text("b = 2\n", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    manifest_path = snapshot_run_sources(run_dir, [source_a, source_b])
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert (manifest_path.parent / source_a.name).read_bytes() == source_a.read_bytes()
    assert (manifest_path.parent / source_b.name).read_bytes() == source_b.read_bytes()
    assert payload["files_sha256"] == {
        source_a.name: sha256_file(manifest_path.parent / source_a.name),
        source_b.name: sha256_file(manifest_path.parent / source_b.name),
    }
