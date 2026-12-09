"""运行 JR4 固定真值含噪参考假设诊断。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from phase_jr4_noisy_reference import simulate_paired_reference_bias

PROTOCOL = ROOT / "protocols/mmcanet_phase_j/jr4_reference_assumption_simulation_v1_20261209.json"
OUTPUT_ROOT = ROOT / "experiments/phase_jr4_reference_assumption_simulation_20261209_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run() -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if OUTPUT_ROOT.exists():
        raise FileExistsError(OUTPUT_ROOT)
    simulation = protocol["simulation"]
    result = simulate_paired_reference_bias(
        seed=int(simulation["seed"]),
        trials=int(simulation["trials"]),
        pixels=int(simulation["pixels_per_trial"]),
    )
    result.update({
        "schema_version": "1.0",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(PROTOCOL),
        "simulation_source_sha256": sha256_file(Path(__file__).with_name("phase_jr4_noisy_reference.py")),
        "known_truth": True,
        "real_data_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    })
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    result_path = OUTPUT_ROOT / "jr4_reference_assumption_simulation.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    manifest = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": sha256_file(PROTOCOL),
        "source_sha256": result["simulation_source_sha256"],
        "result_sha256": sha256_file(result_path),
        "status": "COMPLETE",
        "known_truth": True,
        "real_data_accessed": False,
        "test_set_accessed": False,
        "historical_confirmation_accessed": False,
    }
    (OUTPUT_ROOT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
