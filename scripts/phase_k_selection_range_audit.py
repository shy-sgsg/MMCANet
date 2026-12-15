"""冻结checkpoint前只用Selection cohort核对输出量程与PSNR裁剪差。"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts import run_phase_k as runner


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_prediction_range(prediction: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    """汇总N张HR图的raw/clipped PSNR及[0,1]越界像素。"""
    pred = np.asarray(prediction, dtype=np.float32)
    reference = np.asarray(target, dtype=np.float32)
    if pred.ndim != 3 or pred.shape != reference.shape:
        raise ValueError("prediction与target必须是相同的[N,H,W]数组")
    if not np.isfinite(pred).all() or not np.isfinite(reference).all():
        raise ValueError("prediction与target必须为有限值")
    clipped = np.clip(pred, 0.0, 1.0)
    raw_mse = np.mean((pred.astype(np.float64) - reference.astype(np.float64)) ** 2, axis=(1, 2))
    clipped_mse = np.mean((clipped.astype(np.float64) - reference.astype(np.float64)) ** 2, axis=(1, 2))

    def psnr(mse: np.ndarray) -> list[float | None]:
        return [None if value <= 0.0 else float(10.0 * math.log10(1.0 / float(value))) for value in mse]

    raw_psnr = psnr(raw_mse)
    clipped_psnr = psnr(clipped_mse)
    deltas = [
        clipped_value - raw_value
        for raw_value, clipped_value in zip(raw_psnr, clipped_psnr, strict=True)
        if raw_value is not None and clipped_value is not None
    ]
    below = int(np.count_nonzero(pred < 0.0))
    above = int(np.count_nonzero(pred > 1.0))
    total = int(pred.size)
    return {
        "image_count": int(pred.shape[0]),
        "pixel_count": total,
        "prediction_min": float(pred.min()),
        "prediction_max": float(pred.max()),
        "target_min": float(reference.min()),
        "target_max": float(reference.max()),
        "pixels_below_zero": below,
        "pixels_above_one": above,
        "fraction_outside_0_1": float((below + above) / total),
        "mean_raw_psnr_db": float(np.mean([x for x in raw_psnr if x is not None])) if any(x is not None for x in raw_psnr) else None,
        "mean_clipped_psnr_db": float(np.mean([x for x in clipped_psnr if x is not None])) if any(x is not None for x in clipped_psnr) else None,
        "mean_clipped_minus_raw_psnr_db": float(np.mean(deltas)) if deltas else None,
        "max_abs_clipping_psnr_delta_db": float(np.max(np.abs(deltas))) if deltas else None,
    }


def _coverage_key(manifest: dict[str, Any]) -> tuple[str, int, str]:
    fingerprint = manifest.get("input_fingerprint", {})
    condition = fingerprint.get("robustness_condition", {})
    robustness_name = str(condition.get("name", "")) if isinstance(condition, dict) else ""
    return str(fingerprint.get("method_id", "")), int(manifest["seed"]), robustness_name


def _expected_run_manifests() -> dict[tuple[str, int, str], Path]:
    protocol, _ = runner._load_protocol()
    selected_csd = json.loads(
        (runner.EXPERIMENT_ROOT / "initial_a_selection_decision.json").read_text(encoding="utf-8")
    )["selected_csd_model"]
    required = runner._required_checkpoint_keys(protocol, selected_csd)
    found: dict[tuple[str, int, str], Path] = {}
    for path in runner.RUNS_ROOT.rglob("manifest.json"):
        if "_interrupted" in path.parts:
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("status") != "complete":
            continue
        key = _coverage_key(manifest)
        if key not in required:
            continue
        if key in found:
            raise ValueError(f"Selection量程审计发现重复run：{key}")
        found[key] = path
    missing = sorted(required - set(found))
    if missing:
        raise ValueError(f"Selection量程审计缺少checkpoint：{missing}")
    return found


def run_audit(*, device: str, batch_size: int, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"拒绝覆盖既有Selection量程审计：{output_path}")
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("指定CUDA设备不可用")
    for name in ("screen_access_started.json", "screen_access_completed.json", "screen_analysis.json", "screen_analysis_completed.json"):
        if (runner.EXPERIMENT_ROOT / name).exists():
            raise FileExistsError(f"Selection量程审计要求Screen尚未启动：{name}")

    protocol, protocol_sha = runner._load_protocol()
    manifests = _expected_run_manifests()
    cache: dict[tuple[Any, ...], tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    records = []
    for (method_id, seed, robustness_name), manifest_path in sorted(manifests.items()):
        run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fingerprint = run_manifest["input_fingerprint"]
        if fingerprint.get("protocol_sha256") != protocol_sha:
            raise ValueError(f"run协议哈希不匹配：{manifest_path.parent}")
        checkpoint_path = manifest_path.parent / "best.pt"
        checkpoint_sha = sha256_file(checkpoint_path)
        if run_manifest.get("checkpoint_sha256", {}).get("best.pt") != checkpoint_sha:
            raise ValueError(f"best checkpoint哈希不匹配：{checkpoint_path}")
        if run_manifest.get("test_set_accessed") or run_manifest.get("test_set_used"):
            raise ValueError(f"run违反test隔离标记：{manifest_path.parent}")

        _, selection_mode, replicates, _ = runner._data_mode_for_method(method_id)
        condition = fingerprint.get("robustness_condition", {})
        condition = condition if isinstance(condition, dict) else {}
        selection_role = "selection" if selection_mode == "clean" else "noisy_validation"
        selection_rho = float(condition.get("rho", 0.0))
        selection_spatial = condition.get("noise_correlation_scale")
        arrays, selection_manifest, selection_manifest_sha = runner._materialize(
            selection_role,
            selection_mode,
            cache=cache,
            rho=selection_rho,
            noise_corr=selection_spatial,
            replicates=replicates,
        )
        if selection_manifest_sha != fingerprint.get("selection_manifest_sha256"):
            raise ValueError(f"Selection manifest哈希不匹配：{manifest_path.parent}")
        if len(arrays["inputs"]) != int(run_manifest.get("selection_sample_count", -1)):
            raise ValueError(f"Selection样本数不匹配：{manifest_path.parent}")

        targets = arrays["targets"][:, 0].copy()
        if condition:
            for index, group_id in enumerate(arrays["group_ids"]):
                targets[index] = runner._perturb_supervision_target(targets[index], int(group_id), condition)

        model = runner._factory(method_id)().to(device).eval()
        runner.load_model_checkpoint(checkpoint_path, model)
        predictions = []
        with torch.inference_mode():
            for start in range(0, len(arrays["inputs"]), batch_size):
                batch = torch.from_numpy(arrays["inputs"][start : start + batch_size]).to(device)
                output = model(batch)
                predictions.append(output.prediction.detach().float().cpu().numpy()[:, 0])
        summary = summarize_prediction_range(np.concatenate(predictions, axis=0), targets)
        records.append({
            "run_id": str(run_manifest["run_id"]),
            "method_id": method_id,
            "seed": seed,
            "robustness_condition": condition,
            "selection_role": selection_role,
            "selection_target_mode": selection_mode,
            "selection_manifest_sha256": selection_manifest_sha,
            "selection_array_sha256": selection_manifest["array_sha256"],
            "selection_group_count": len(arrays["group_ids"]),
            "run_manifest_sha256": sha256_file(manifest_path),
            "config_sha256": run_manifest["config_sha256"],
            "best_checkpoint_sha256": checkpoint_sha,
            "result": summary,
        })
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"已完成 {method_id} seed={seed} 的Selection输出量程核对。", flush=True)

    payload = {
        "audit_id": "phase-k-selection-output-range-v1",
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "device": device,
        "batch_size": batch_size,
        "python": sys.version,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "protocol_sha256": protocol_sha,
        "training_closure_path": "experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_final_training_closure_20261215.json",
        "training_closure_sha256": sha256_file(runner.EXPERIMENT_ROOT / "diagnostics/phase_k_final_training_closure_20261215.json"),
        "selection_roles_only": sorted({record["selection_role"] for record in records}),
        "screen_accessed": False,
        "test_set_accessed": False,
        "test_set_used": False,
        "checkpoint_count": len(records),
        "runs": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="只用冻结Selection cohort审计checkpoint输出量程与PSNR裁剪差")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--output",
        default="experiments/phase_k_synthetic_20261211_v5/diagnostics/phase_k_selection_output_range_audit_20261215.json",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size必须为正数")
    output = Path(args.output)
    if not output.is_absolute():
        output = runner.ROOT / output
    payload = run_audit(device=args.device, batch_size=args.batch_size, output_path=output)
    print(f"已完成{payload['checkpoint_count']}个checkpoint的Selection输出量程核对，结果见 {output.relative_to(runner.ROOT)}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
