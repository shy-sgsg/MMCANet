"""Phase L L2 多参考矩阵与 L3 RRNS 候选矩阵编排。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from scripts.phase_l_models import build_phase_l_model
from scripts.phase_l_runner import _dataset_role_manifest, _stage_training, array_sha256, build_phase_l_role_arrays
from scripts.phase_l_supervision import (
    combine_reference_targets,
    estimate_reference_change_mask,
    oracle_reliability_weights,
    reliability_reference_weights,
)
from scripts.phase_l_training import freeze_phase_l_checkpoint


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _prepare_root(output_dir: str | Path, *, protocol: str, config: Mapping[str, Any]) -> Path:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / "runs").mkdir()
    _write_json(root / "matrix_config.json", {"protocol": protocol, **dict(config)})
    return root


def _run_one(
    *,
    root: Path,
    run_id: str,
    architecture: str,
    train: Mapping[str, Any],
    development: Mapping[str, Any],
    reference_bank: np.ndarray,
    target_strategy: str,
    reference_count: int,
    target_role: str,
    selection_target_role: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    features: int,
    blocks: int,
    device: str,
    use_amp: bool,
    training_pixel_mask: np.ndarray | None = None,
    extra_fingerprint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = build_phase_l_model(architecture, features=features, blocks=blocks)
    mask_hash = array_sha256(training_pixel_mask) if training_pixel_mask is not None else None
    fingerprint = {
        "protocol": "Phase L multi-reference candidate v1",
        "architecture": architecture,
        "run_id": run_id,
        "development_role": development.get("role"),
        "train_group_ids_sha256": array_sha256(train["group_ids"]),
        "development_group_ids_sha256": array_sha256(development["group_ids"]),
        "train_condition_vectors_sha256": train["array_sha256"]["condition_vectors"],
        "development_condition_vectors_sha256": development["array_sha256"]["condition_vectors"],
        "train_input_sha256": train["array_sha256"]["input_lr"],
        "development_input_sha256": development["array_sha256"]["input_lr"],
        "clean_development_target_sha256": development["array_sha256"]["clean_hr"],
        "training_target_sha256": array_sha256(reference_bank),
        "training_pixel_mask_sha256": mask_hash,
        "test_set_accessed": False,
        "test_set_used": False,
        **dict(extra_fingerprint or {}),
    }
    result = _stage_training(
        stage_dir=root / "runs" / run_id,
        model=model,
        train_inputs=train["input_lr"],
        reference_bank=reference_bank,
        selection_inputs=development["input_lr"],
        selection_targets=development["clean_hr"],
        seed=seed,
        updates=updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        scale_factor=2,
        target_strategy=target_strategy,
        reference_count=reference_count,
        training_target_role=target_role,
        selection_target_role=selection_target_role,
        fingerprint=fingerprint,
        device=device,
        use_amp=use_amp,
        training_pixel_mask=training_pixel_mask,
    )
    freeze = freeze_phase_l_checkpoint(root / "runs" / run_id)
    return {"run_id": run_id, "target_strategy": target_strategy, "result": result, "checkpoint_freeze": freeze}


def run_phase_l_l2_reference_matrix(
    *,
    output_dir: str | Path,
    architecture: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    train_group_ids: Any | None = None,
    development_group_ids: Any | None = None,
    development_role: str = "development",
    training_conditions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """比較 M=1 单参考、M=2/4/8 固定均值与动态均值。"""
    train = build_phase_l_role_arrays(
        "train", reference_count=8, group_ids=train_group_ids, conditions=training_conditions
    )
    development = build_phase_l_role_arrays(development_role, reference_count=1, group_ids=development_group_ids)
    config = {
        "architecture": architecture,
        "development_role": development_role,
        "seed": seed,
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "training_conditions": dict(training_conditions or {}),
        "reference_counts": [1, 2, 4, 8],
        "includes_clean_reference_control": True,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    root = _prepare_root(output_dir, protocol="L2 reference count v1", config=config)
    _write_json(
        root / "dataset_manifest.json",
        {
            "roles": {"train": _dataset_role_manifest(train), development_role: _dataset_role_manifest(development)},
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    conditions = [("clean_reference", "single_reference", 1)]
    conditions += [
        (policy, policy, count)
        for count in (1, 2, 4, 8)
        for policy in (("single_reference",) if count == 1 else ("fixed_reference_mean", "dynamic_reference_mean"))
    ]
    results = []
    try:
        for condition_id, policy, count in conditions:
            is_clean = condition_id == "clean_reference"
            policy_label = "single" if policy == "single_reference" else (
                "fixed" if policy == "fixed_reference_mean" else "dynamic"
            )
            run_id = f"clean_m{count}_s{seed}" if is_clean else f"m{count}_{policy_label}_s{seed}"
            result = _run_one(
                root=root,
                run_id=run_id,
                architecture=architecture,
                train=train,
                development=development,
                reference_bank=train["clean_hr"] if is_clean else train["noisy_reference_hr"],
                target_strategy=policy,
                reference_count=count,
                target_role="clean_hr_target" if is_clean else f"independent_noisy_hr_{policy}_m{count}",
                selection_target_role=f"clean_{development_role}_hr",
                seed=seed,
                updates=updates,
                batch_size=batch_size,
                learning_rate=learning_rate,
                features=features,
                blocks=blocks,
                device=device,
                use_amp=use_amp,
                extra_fingerprint={"reference_count": count},
            )
            result["condition_id"] = condition_id
            results.append(result)
            _write_json(root / "matrix_status.json", {
                "status": "running", "completed_runs": [x["run_id"] for x in results],
                "test_set_accessed": False, "test_set_used": False,
            })
    except Exception as exc:
        _write_json(root / "matrix_status.json", {
            "status": "failed", "completed_runs": [x["run_id"] for x in results],
            "exception_type": type(exc).__name__, "exception": str(exc),
            "test_set_accessed": False, "test_set_used": False,
        })
        raise
    _write_json(root / "matrix_results.json", results)
    status = {"status": "complete", "completed_runs": [x["run_id"] for x in results],
              "test_set_accessed": False, "test_set_used": False}
    _write_json(root / "matrix_status.json", status)
    return status


def run_phase_l_l3_rrns_matrix(
    *,
    output_dir: str | Path,
    architecture: str,
    seed: int,
    updates: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    features: int = 32,
    blocks: int = 8,
    device: str = "cuda",
    use_amp: bool = True,
    train_group_ids: Any | None = None,
    development_group_ids: Any | None = None,
    development_role: str = "development",
    training_conditions: Mapping[str, Any] | None = None,
    looks: int = 4,
) -> dict[str, Any]:
    """比较单参考、等权、稳健、RRNS、RRNS+变化掩码与 oracle。"""
    train = build_phase_l_role_arrays(
        "train",
        reference_count=8,
        group_ids=train_group_ids,
        include_reference_scenes=True,
        conditions=training_conditions,
    )
    development = build_phase_l_role_arrays(development_role, reference_count=1, group_ids=development_group_ids)
    references = torch.from_numpy(train["noisy_reference_hr"])
    reference_clean = torch.from_numpy(train["reference_hr_clean"])
    clean_target = torch.from_numpy(train["clean_hr"])
    equal_target = references.mean(dim=1)
    robust_target = combine_reference_targets(references, method="median").numpy()
    reliability_weights = reliability_reference_weights(references)
    reliability_target = combine_reference_targets(references, method="reliability", weights=reliability_weights).numpy()
    change_mask = estimate_reference_change_mask(references).numpy()
    oracle_weights, oracle_loss_mask = oracle_reliability_weights(
        references,
        reference_clean,
        clean_target,
        looks=looks,
    )
    oracle_target = combine_reference_targets(references, method="oracle", weights=oracle_weights).numpy()
    configs = {
        "architecture": architecture,
        "development_role": development_role,
        "seed": seed,
        "updates": updates,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "features": features,
        "blocks": blocks,
        "device": device,
        "looks": looks,
        "training_conditions": dict(training_conditions or {}),
        "change_mask_threshold": "per-image median + 4 × 1.4826 × MAD of maximum relative reference deviation",
        "test_set_accessed": False,
        "test_set_used": False,
    }
    root = _prepare_root(output_dir, protocol="L3 RRNS candidate matrix v1", config=configs)
    _write_json(
        root / "dataset_manifest.json",
        {
            "roles": {"train": _dataset_role_manifest(train), development_role: _dataset_role_manifest(development)},
            "estimated_change_mask_fraction": float(change_mask.mean()),
            "oracle_valid_loss_fraction": float(oracle_loss_mask.float().mean().item()),
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    arms = [
        ("L3-A-single", references[:, :1].numpy(), None, "single_independent_noisy_reference"),
        ("L3-B-equal", equal_target.numpy(), None, "eight_reference_equal_mean"),
        ("L3-C-median", robust_target, None, "eight_reference_pixel_median"),
        ("L3-D-rrns", reliability_target, None, "eight_reference_reliability_weighted"),
        ("L3-E-rrns-mask", reliability_target, ~change_mask, "reliability_weighted_masked_changed_pixels"),
        ("L3-F-oracle", oracle_target, oracle_loss_mask, "oracle_reliability_diagnostic_only"),
    ]
    results = []
    try:
        for run_id, target_bank, pixel_mask, target_role in arms:
            result = _run_one(
                root=root,
                run_id=f"{run_id.lower().replace('-', '_')}_s{seed}",
                architecture=architecture,
                train=train,
                development=development,
                reference_bank=target_bank,
                target_strategy="single_reference" if run_id == "L3-A-single" else "fixed_reference_mean",
                reference_count=1,
                target_role=target_role,
                selection_target_role=f"clean_{development_role}_hr",
                seed=seed,
                updates=updates,
                batch_size=batch_size,
                learning_rate=learning_rate,
                features=features,
                blocks=blocks,
                device=device,
                use_amp=use_amp,
                training_pixel_mask=pixel_mask,
                extra_fingerprint={
                    "method_id": run_id,
                    "reference_count": 1 if run_id == "L3-A-single" else 8,
                    "training_conditions": dict(training_conditions or {}),
                },
            )
            results.append(result)
            _write_json(root / "matrix_status.json", {
                "status": "running", "completed_runs": [x["run_id"] for x in results],
                "test_set_accessed": False, "test_set_used": False,
            })
    except Exception as exc:
        _write_json(root / "matrix_status.json", {
            "status": "failed", "completed_runs": [x["run_id"] for x in results],
            "exception_type": type(exc).__name__, "exception": str(exc),
            "test_set_accessed": False, "test_set_used": False,
        })
        raise
    _write_json(root / "matrix_results.json", results)
    status = {"status": "complete", "completed_runs": [x["run_id"] for x in results],
              "test_set_accessed": False, "test_set_used": False}
    _write_json(root / "matrix_status.json", status)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description="运行 Phase L L2 多参考或 L3 RRNS 开发矩阵")
    parser.add_argument("--mode", choices=("l2", "l3"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--architecture", default="EDSR-Joint")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--development-role", default=None)
    parser.add_argument("--looks", type=int, default=4)
    args = parser.parse_args()
    common = {
        "output_dir": args.output_dir,
        "architecture": args.architecture,
        "seed": args.seed,
        "updates": args.updates,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "features": args.features,
        "blocks": args.blocks,
        "device": args.device,
        "use_amp": not args.no_amp,
        "development_role": args.development_role or f"development_{args.mode}",
    }
    if args.mode == "l2":
        status = run_phase_l_l2_reference_matrix(**common)
    else:
        status = run_phase_l_l3_rrns_matrix(**common, looks=args.looks)
    (Path(args.output_dir) / "command.txt").write_text(
        " ".join(sys.argv) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(status, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
