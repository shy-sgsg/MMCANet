"""Summarize the frozen I1 40k training/selection runs without reading test data."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import verify_frozen_protocol

PROTOCOL = Path("protocols/mmcanet_phase_i/phase_i_i1_data_convergence_v4_40k.json")
EXPECTED_PROTOCOL_SHA256 = "0e354ab96cf86751c9867107ad2af216dbb14f77958e3faa256883a025f9c89a"
RUNS = (
    ("D0", "512", "fixed", Path("experiments/phase_i_structure_speckle_20261202_run02/runs/i1_v4_d0_512_fixed_seed20261203_40000_amp32768fixed_retry01")),
    ("D1", "512", "online", Path("experiments/phase_i_structure_speckle_20261202_run02/runs/i1_v4_d1_512_online_seed20261203_40000_amp32768fixed")),
    ("D2", "8192", "fixed", Path("experiments/phase_i_structure_speckle_20261202_run02/runs/i1_v4_d2_8192_fixed_seed20261203_40000_amp32768fixed")),
    ("D3", "8192", "online", Path("experiments/phase_i_structure_speckle_20261202_run02/runs/i1_v4_d3_8192_online_seed20261203_40000_amp32768fixed")),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_run(candidate: str, count: str, noise: str, run_dir: Path, protocol_sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = run_dir / "manifest.json"
    runtime_path = run_dir / "runtime.json"
    selection_path = run_dir / "selection_log.csv"
    for required in (manifest_path, runtime_path, selection_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    config = manifest.get("configuration", {})
    if manifest.get("protocol_sha256") != protocol_sha256 or config.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"{candidate}: training protocol fingerprint mismatch")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
        if manifest.get(flag) is not False:
            raise ValueError(f"{candidate}: {flag} must be false")
    if config.get("condition_id") != candidate or config.get("model_name") != "edsr":
        raise ValueError(f"{candidate}: candidate/model mismatch")
    if int(config.get("train_count", -1)) != int(count) or bool(config.get("online_noise")) != (noise == "online"):
        raise ValueError(f"{candidate}: data/noise configuration mismatch")
    if int(config.get("updates", -1)) != 40000 or int(config.get("seed", -1)) != 20261203:
        raise ValueError(f"{candidate}: update/seed mismatch")
    with selection_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 80:
        raise ValueError(f"{candidate}: expected 80 selection rows, got {len(rows)}")
    steps = [int(row["step"]) for row in rows]
    if steps != list(range(500, 40001, 500)):
        raise ValueError(f"{candidate}: selection steps differ from frozen schedule")
    for row in rows:
        for key in ("mean_mse", "mean_psnr_db", "mean_ssim"):
            value = float(row[key])
            if not (-float("inf") < value < float("inf")):
                raise ValueError(f"{candidate}: nonfinite {key} at step {row['step']}")
        if int(row["n_scene_looks"]) != 1024:
            raise ValueError(f"{candidate}: expected 256 groups x 4 looks per selection")
    by_step = {int(row["step"]): float(row["mean_psnr_db"]) for row in rows}
    best_step = max(by_step, key=by_step.get)
    if int(runtime.get("best_step", -1)) != best_step or abs(float(runtime.get("best_selection_psnr_db", float("nan"))) - by_step[best_step]) > 1e-9:
        raise ValueError(f"{candidate}: runtime best checkpoint does not match selection log")
    if int(runtime.get("updates", -1)) != 40000:
        raise ValueError(f"{candidate}: runtime update count is incomplete")
    for flag in ("test_set_accessed", "test_set_used"):
        if runtime.get(flag) is not False:
            raise ValueError(f"{candidate}: runtime {flag} must be false")
    checkpoint = manifest.get("input_files", {}).get("best_checkpoint", {})
    checkpoint_path = Path(checkpoint.get("path", ""))
    checkpoint_sha = checkpoint.get("sha256")
    if not checkpoint_path.is_file() or not isinstance(checkpoint_sha, str) or sha256_file(checkpoint_path) != checkpoint_sha:
        raise ValueError(f"{candidate}: best checkpoint is missing or differs from manifest")
    if runtime.get("checkpoint_sha256") != checkpoint_sha:
        raise ValueError(f"{candidate}: runtime and manifest checkpoint hashes differ")
    entry = {
        "candidate": candidate,
        "train_scenes": int(count),
        "noise_sampling": noise,
        "seed": int(config["seed"]),
        "updates": int(config["updates"]),
        "selection_groups_x_looks": 1024,
        "best_step": best_step,
        "best_selection_psnr_db": by_step[best_step],
        "final_selection_psnr_db": by_step[40000],
        "gain_35k_to_40k_db": by_step[40000] - by_step[35000],
        "final_selection_ssim": float(rows[-1]["mean_ssim"]),
        "elapsed_s": float(runtime["elapsed_s"]),
        "peak_cuda_memory_bytes": int(runtime["peak_cuda_memory_bytes"]),
        "run_dir": run_dir.as_posix(),
        "manifest_sha256": sha256_file(manifest_path),
        "selection_log_sha256": sha256_file(selection_path),
        "checkpoint_sha256": checkpoint_sha,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    return entry, rows


def analyze(output_dir: Path, repo_root: Path = Path(".")) -> dict[str, Any]:
    protocol_path = repo_root / PROTOCOL
    protocol = verify_frozen_protocol(protocol_path)
    if protocol["protocol_sha256"] != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("I1 frozen protocol fingerprint mismatch")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    summary: list[dict[str, Any]] = []
    trajectories: list[dict[str, Any]] = []
    inputs: list[dict[str, str]] = [{"path": PROTOCOL.as_posix(), "sha256": sha256_file(protocol_path)}]
    for candidate, count, noise, relative_run in RUNS:
        run_dir = repo_root / relative_run
        entry, rows = summarize_run(candidate, count, noise, run_dir, EXPECTED_PROTOCOL_SHA256)
        summary.append(entry)
        for row in rows:
            trajectories.append({"candidate": candidate, "train_scenes": count, "noise_sampling": noise, **row})
        for filename in ("manifest.json", "runtime.json", "selection_log.csv"):
            path = relative_run / filename
            inputs.append({"path": path.as_posix(), "sha256": sha256_file(repo_root / path)})
    with (output_dir / "i1_candidate_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (output_dir / "i1_convergence.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trajectories[0]))
        writer.writeheader()
        writer.writerows(trajectories)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"D0": "#0072B2", "D1": "#56B4E9", "D2": "#D55E00", "D3": "#E69F00"}
    fig, ax = plt.subplots(figsize=(9.0, 5.1), constrained_layout=True)
    for candidate, _, _, _ in RUNS:
        trajectory = [row for row in trajectories if row["candidate"] == candidate]
        ax.plot([int(row["step"]) / 1000 for row in trajectory], [float(row["mean_psnr_db"]) for row in trajectory], label=f"{candidate}: {trajectory[0]['train_scenes']} 场景 / {trajectory[0]['noise_sampling']}", color=colors[candidate], linewidth=1.8)
    ax.axvline(35, color="#555555", linestyle="--", linewidth=1.0, label="最后 5,000 步检查点")
    ax.set_xlabel("训练更新数（千步）")
    ax.set_ylabel("Selection PSNR（dB）")
    ax.set_title("I1 数据规模与在线散斑重采样收敛曲线")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    fig.savefig(output_dir / "i1_data_convergence.png", dpi=180)
    plt.close(fig)
    manifest = {
        "analysis": "phase_i_i1_data_convergence_v1",
        "protocol_sha256": EXPECTED_PROTOCOL_SHA256,
        "inputs": inputs,
        "outputs": {name: sha256_file(output_dir / name) for name in ("i1_candidate_summary.csv", "i1_convergence.csv", "i1_data_convergence.png")},
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
    }
    (output_dir / "analysis_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "phase_i_i1_analysis.py").write_bytes(Path(__file__).read_bytes())
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.out), ensure_ascii=False, indent=2))
