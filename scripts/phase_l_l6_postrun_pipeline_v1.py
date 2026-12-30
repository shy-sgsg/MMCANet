"""监视冻结L6训练矩阵，并在通过runner冻结门后执行一次评价与分析。"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_REL = Path("experiments/phase_l_robust_noisy_supervision_20261216/l6_formal_20261221_v1a")
RUN_DIR = ROOT / RUN_REL
MANIFEST = RUN_DIR / "training_manifest.json"
LOG = RUN_DIR / "postrun_pipeline_recovery_20261222.log"
IDLE_LIMIT_S = 3600
POLL_S = 30


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main() -> int:
    if LOG.exists():
        raise FileExistsError(f"拒绝覆盖既有后续流程日志：{LOG}")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with LOG.open("x", encoding="utf-8") as log:
        def note(message: str) -> None:
            line = f"{utc_now()} {message}"
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)

        note("开始监视L6冻结矩阵；未读取evaluation、stress或test像元。")
        last_data_change = time.monotonic()
        last_mtime = 0.0
        last_completed_count = -1
        while True:
            manifest = read_json(MANIFEST)
            if manifest is not None:
                completed_count = len(manifest.get("completed_runs", []))
                if completed_count != last_completed_count:
                    note(f"训练矩阵已记录{completed_count}/21个完整run；状态={manifest.get('status')}。")
                    last_completed_count = completed_count
                if manifest.get("status") == "checkpoints_frozen":
                    if completed_count != 21:
                        note("冻结状态run数量不为21，停止后续评价。")
                        return 1
                    if any(manifest.get(key) is not False for key in
                           ("evaluation_accessed", "stress_accessed", "test_set_accessed", "test_set_used")):
                        note("训练冻结manifest的sealed/test flags异常，停止后续评价。")
                        return 1
                    break
            log_paths = list((RUN_DIR / "runs").rglob("train_log.csv")) if (RUN_DIR / "runs").exists() else []
            newest_mtime = max((path.stat().st_mtime for path in log_paths if path.is_file()), default=0.0)
            if newest_mtime > last_mtime:
                last_mtime = newest_mtime
                last_data_change = time.monotonic()
            if time.monotonic() - last_data_change > IDLE_LIMIT_S:
                note("训练日志连续60分钟未变化；保留现有产物并停止自动后续流程。")
                return 1
            time.sleep(POLL_S)

        evaluation_dir = RUN_DIR / "evaluation_l6_once"
        evaluation_status = read_json(evaluation_dir / "evaluation_status.json")
        if evaluation_status is None or evaluation_status.get("status") != "evaluation_complete":
            command = [sys.executable, "-m", "scripts.phase_l_l6_freeze_recovery_v1", "evaluate",
                       "--device", "cuda", "--batch-size", "64"]
            if evaluation_dir.exists():
                command.append("--resume")
            note("全部checkpoint已冻结；按v1a开始唯一evaluation/stress评价。")
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
            log.flush()
            evaluation_status = read_json(evaluation_dir / "evaluation_status.json")
            if result.returncode != 0:
                if evaluation_status is None or evaluation_status.get("status") != "evaluation_failed_resumable":
                    note(f"evaluation失败，退出码={result.returncode}，没有自动重试条件。")
                    return result.returncode or 1
                note("evaluation写入可恢复失败状态；从同一哈希化cohort与partial结果恢复一次。")
                resume_command = command if "--resume" in command else command + ["--resume"]
                result = subprocess.run(resume_command, cwd=ROOT,
                                         stdout=log, stderr=subprocess.STDOUT, text=True)
                log.flush()
                evaluation_status = read_json(evaluation_dir / "evaluation_status.json")
                if result.returncode != 0:
                    note(f"evaluation恢复失败，退出码={result.returncode}。")
                    return result.returncode or 1
            if evaluation_status is None or evaluation_status.get("status") != "evaluation_complete":
                note("evaluation退出但终态manifest未完成，停止分析。")
                return 1

        summary = read_json(evaluation_dir / "evaluation_summary.json")
        if summary is None or any(summary.get(key) is not False for key in ("test_set_accessed", "test_set_used")):
            note("evaluation摘要缺失或test flags异常，停止分析。")
            return 1
        analysis_path = evaluation_dir / "analysis_report.json"
        analysis = read_json(analysis_path)
        if analysis is None:
            note("evaluation/stress完成；运行冻结paired统计与gate分析。")
            result = subprocess.run(
                [sys.executable, "-m", "scripts.phase_l_l6_analysis_v1", "--training-dir", str(RUN_DIR)],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True,
            )
            log.flush()
            if result.returncode != 0:
                note(f"分析失败，退出码={result.returncode}；保留评价产物。")
                return result.returncode or 1
            analysis = read_json(analysis_path)
        if analysis is None or analysis.get("status") != "complete":
            note("分析终态报告缺失或状态异常。")
            return 1
        if analysis.get("sealed_flags", {}).get("test_set_accessed") is not False:
            note("分析报告test访问标记异常。")
            return 1
        note("L6 evaluation/stress与冻结分析均完成；project test未访问。")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
