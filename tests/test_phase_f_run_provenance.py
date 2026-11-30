import hashlib
import importlib
import subprocess
from pathlib import Path


def test_run_provenance_records_commit_dirty_state_and_script_hash(tmp_path):
    spec = importlib.util.find_spec("experiments.phase_f_run_provenance")
    assert spec is not None, "F阶段必须记录评估代码身份"
    provenance_module = importlib.import_module("experiments.phase_f_run_provenance")

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "测试"], check=True)
    script = repo / "experiments" / "evaluate.py"
    script.parent.mkdir()
    script.write_text("print('首版')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "experiments/evaluate.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "测试基线"], check=True, capture_output=True, text=True)

    clean = provenance_module.collect_run_provenance(script)
    assert clean["工作区有改动"] is False
    assert clean["Git提交"]
    assert clean["评估脚本SHA256"] == hashlib.sha256(script.read_bytes()).hexdigest()

    script.write_text("print('当前版')\n", encoding="utf-8")
    dirty = provenance_module.collect_run_provenance(script)
    assert dirty["工作区有改动"] is True
    assert dirty["评估脚本SHA256"] == hashlib.sha256(script.read_bytes()).hexdigest()
