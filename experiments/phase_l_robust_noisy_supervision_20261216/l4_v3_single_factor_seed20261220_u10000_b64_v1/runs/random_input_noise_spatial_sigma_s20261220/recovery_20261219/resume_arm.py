from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from scripts import phase_l_l4_screen_v3 as l4

ROOT = PROJECT_ROOT
MATRIX = ROOT / "experiments/phase_l_robust_noisy_supervision_20261216/l4_v3_single_factor_seed20261220_u10000_b64_v1"
RUN_ID = "random_input_noise_spatial_sigma_s20261220"
SEED = 20261220
FACTOR = "input_noise_spatial_sigma"
RUN_DIR = MATRIX / "runs" / RUN_ID

status = json.loads((MATRIX / "matrix_status.json").read_text(encoding="utf-8"))
assert status["completed_arms"][-1] == "rrns_intensity_scale_s20261220"
assert status["test_set_accessed"] is False and status["test_set_used"] is False
manifest = json.loads((RUN_DIR / "manifest.json").read_text(encoding="utf-8"))
resume_path = RUN_DIR / "checkpoints/resume_state.pt"
resume_state = torch.load(resume_path, map_location="cpu", weights_only=False)
RESUME_STEP = int(resume_state["completed_updates"])
assert 500 <= RESUME_STEP < 10000
assert manifest["completed_updates"] == RESUME_STEP
resume_sha = hashlib.sha256(resume_path.read_bytes()).hexdigest()
assert manifest["checkpoint_sha256"]["resume_state.pt"] == resume_sha

# Preserve any post-checkpoint rows before resuming from the last durable state.
recovery_dir = RUN_DIR / (
    "recovery_resume_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
)
recovery_dir.mkdir(exist_ok=False)
log_backup_records = {}
for filename in ("train_log.csv", "selection_log.csv"):
    log_path = RUN_DIR / filename
    backup_path = recovery_dir / filename
    shutil.copy2(log_path, backup_path)
    with log_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    steps = [int(row["update"]) for row in rows]
    if len(steps) != len(set(steps)) or steps != sorted(steps):
        raise ValueError(f"日志步序无效：{filename}")
    kept = [row for row in rows if int(row["update"]) <= RESUME_STEP]
    log_backup_records[filename] = {
        "backup": backup_path.relative_to(RUN_DIR).as_posix(),
        "backup_sha256": hashlib.sha256(backup_path.read_bytes()).hexdigest(),
        "steps_after_resume_checkpoint": [step for step in steps if step > RESUME_STEP],
    }
    if len(kept) != len(rows):
        with log_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
(recovery_dir / "recovery.json").write_text(
    json.dumps({
        "event": "resume_after_external_process_termination",
        "run_id": RUN_ID,
        "checkpoint_completed_updates": RESUME_STEP,
        "resume_state_sha256": resume_sha,
        "logs": log_backup_records,
        "test_set_accessed": False,
        "test_set_used": False,
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

train_ids = l4._ids_for_role("train", None)
development_ids = l4._ids_for_role("development_l4", None)
selection_bank = l4.build_l4_bank("development_l4", group_ids=development_ids)
factor_values = l4.balanced_factor_values("train", FACTOR, seed=SEED, group_ids=train_ids)
randomized_train = l4.build_l4_bank(
    "train", factor=FACTOR, factor_values=factor_values, group_ids=train_ids
)
protocol_sha256 = l4._sha256_file(l4.PROTOCOL_PATH)
original_stage_training = l4._stage_training

def _resume_stage_training(**kwargs):
    assert Path(kwargs["stage_dir"]) == RUN_DIR
    return original_stage_training(**kwargs, resume=True)

l4._stage_training = _resume_stage_training
torch.manual_seed(SEED)
result = l4._train_arm(
    run_dir=RUN_DIR,
    mode="random",
    factor=FACTOR,
    train_bank=randomized_train,
    selection_bank=selection_bank,
    protocol_sha256=protocol_sha256,
    seed=SEED,
    updates=10000,
    batch_size=64,
    learning_rate=3e-4,
    features=32,
    blocks=8,
    device="cuda",
    use_amp=True,
)
print(json.dumps({
    "run_id": RUN_ID,
    "resumed_from_update": RESUME_STEP,
    "completed_updates": result["training"].get("completed_updates"),
    "best_step": result["training"].get("best_step"),
    "best_selection_psnr_db": result["training"].get("best_selection_psnr_db"),
    "checkpoint_freeze": result["checkpoint_freeze"],
    "test_set_accessed": False,
    "test_set_used": False,
}, ensure_ascii=False, sort_keys=True))
