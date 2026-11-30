"""F阶段评估运行的代码身份记录。"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path


def collect_run_provenance(script_path: Path) -> dict:
    script_path = Path(script_path).resolve()
    repo_root = script_path.parent.parent
    commit = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    digest = hashlib.sha256(script_path.read_bytes()).hexdigest()
    return {
        "Git提交": commit,
        "工作区有改动": bool(status.strip()),
        "评估脚本": str(script_path),
        "评估脚本SHA256": digest,
    }
