"""Ensure this isolated Phase L worktree wins over the parent repository copy."""
from __future__ import annotations

import sys
from pathlib import Path


PHASE_L_ROOT = Path(__file__).resolve().parents[1]
phase_l_path = str(PHASE_L_ROOT)
if phase_l_path in sys.path:
    sys.path.remove(phase_l_path)
sys.path.insert(0, phase_l_path)
