"""审计Phase L3各参考融合目标相对合成clean HR的偏差与方差。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_runner import array_sha256, build_phase_l_role_arrays
from scripts.phase_l_supervision import (
    combine_reference_targets,
    estimate_reference_change_mask,
    oracle_reliability_weights,
    reliability_reference_weights,
)

PROTOCOL_PATH = Path("protocols/phase_l/phase_l_l3_rrns_screen_v1.json")
METHOD_ORDER = (
    "L3-A-single",
    "L3-B-equal",
    "L3-C-median",
    "L3-D-rrns",
    "L3-E-rrns-mask",
    "L3-F-oracle",
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def build_l3_target_banks(
    train: Mapping[str, Any], *, looks: int = 4
) -> dict[str, dict[str, Any]]:
    """按L3 runner相同实现构造六种监督目标与loss mask。"""
    required = {"group_ids", "clean_hr", "noisy_reference_hr", "reference_hr_clean"}
    if not required.issubset(train):
        raise ValueError(f"train数组缺少字段：{sorted(required - set(train))}")
    references = torch.from_numpy(np.asarray(train["noisy_reference_hr"], dtype=np.float32))
    reference_clean = torch.from_numpy(np.asarray(train["reference_hr_clean"], dtype=np.float32))
    clean_target = torch.from_numpy(np.asarray(train["clean_hr"], dtype=np.float32))
    if references.ndim != 5 or references.shape[1:3] != (8, 1):
        raise ValueError("L3训练参考必须为[B,8,1,H,W]")
    if reference_clean.shape != references.shape:
        raise ValueError("reference_hr_clean形状必须与noisy_reference_hr相同")
    if clean_target.shape != (references.shape[0], 1, *references.shape[-2:]):
        raise ValueError("clean_hr形状必须与八参考HR尺寸匹配")
    for name, value in (
        ("noisy_reference_hr", references),
        ("reference_hr_clean", reference_clean),
        ("clean_hr", clean_target),
    ):
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name}含NaN或Inf")

    equal = references.mean(dim=1)
    median = combine_reference_targets(references, method="median")
    weights = reliability_reference_weights(references, temperature=1.0, epsilon=1e-4)
    reliability = combine_reference_targets(references, method="reliability", weights=weights)
    change_mask = estimate_reference_change_mask(
        references, robust_z=4.0, dilation_size=3, epsilon=0.02
    )
    oracle_weights, oracle_mask = oracle_reliability_weights(
        references,
        reference_clean,
        clean_target,
        looks=looks,
        change_tolerance=1e-6,
        epsilon=1e-6,
    )
    oracle = combine_reference_targets(references, method="oracle", weights=oracle_weights)
    targets: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray]] = {
        "L3-A-single": (references[:, :1].numpy(), None, references[:, 0].numpy()),
        "L3-B-equal": (equal.numpy(), None, equal.numpy()),
        "L3-C-median": (median.numpy(), None, median.numpy()),
        "L3-D-rrns": (reliability.numpy(), None, reliability.numpy()),
        "L3-E-rrns-mask": (reliability.numpy(), (~change_mask).numpy(), reliability.numpy()),
        "L3-F-oracle": (oracle.numpy(), oracle_mask.numpy(), oracle.numpy()),
    }
    output: dict[str, dict[str, Any]] = {}
    for method_id in METHOD_ORDER:
        bank, loss_mask, target = targets[method_id]
        output[method_id] = {
            "target_bank": np.ascontiguousarray(bank, dtype=np.float32),
            "target": np.ascontiguousarray(target, dtype=np.float32),
            "loss_mask": None if loss_mask is None else np.ascontiguousarray(loss_mask, dtype=bool),
            "target_sha256": array_sha256(bank),
            "loss_mask_sha256": None if loss_mask is None else array_sha256(loss_mask),
            "inference_available": method_id != "L3-F-oracle",
        }
    return output


def summarize_target_errors(
    group_ids: Any,
    clean_target: Any,
    target_banks: Mapping[str, Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ids = np.asarray(group_ids, dtype=np.int64)
    clean = np.asarray(clean_target, dtype=np.float64)
    if clean.ndim != 4 or clean.shape[1] != 1 or len(ids) != len(clean) or len(set(ids.tolist())) != len(ids):
        raise ValueError("group_ids与clean_target必须为非重复组及[B,1,H,W]")
    if not np.isfinite(clean).all():
        raise ValueError("clean_target含NaN或Inf")
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}
    for method_id in METHOD_ORDER:
        if method_id not in target_banks:
            raise ValueError(f"缺少目标方法：{method_id}")
        item = target_banks[method_id]
        target = np.asarray(item["target"], dtype=np.float64)
        mask_value = item["loss_mask"]
        if target.shape != clean.shape or not np.isfinite(target).all():
            raise ValueError(f"{method_id} target形状不符或含NaN/Inf")
        mask = np.ones(clean.shape, dtype=bool) if mask_value is None else np.asarray(mask_value, dtype=bool)
        if mask.shape != clean.shape or not mask.reshape(len(ids), -1).any(axis=1).all():
            raise ValueError(f"{method_id} loss mask形状不符或存在空样本")
        error = target - clean
        full_bias = error.mean(axis=(1, 2, 3))
        full_mse = np.square(error).mean(axis=(1, 2, 3))
        full_variance = error.var(axis=(1, 2, 3))
        valid_count = mask.reshape(len(ids), -1).sum(axis=1)
        mask_fraction = 1.0 - valid_count / float(np.prod(clean.shape[1:]))
        loss_bias = np.empty(len(ids), dtype=np.float64)
        loss_mse = np.empty(len(ids), dtype=np.float64)
        loss_variance = np.empty(len(ids), dtype=np.float64)
        for index in range(len(ids)):
            values = error[index][mask[index]]
            loss_bias[index] = values.mean()
            loss_mse[index] = np.square(values).mean()
            loss_variance[index] = values.var()
            rows.append({
                "method_id": method_id,
                "group_id": int(ids[index]),
                "target_sha256": item["target_sha256"],
                "loss_mask_sha256": item["loss_mask_sha256"],
                "inference_available": bool(item["inference_available"]),
                "all_pixel_signed_bias": float(full_bias[index]),
                "all_pixel_target_mse": float(full_mse[index]),
                "all_pixel_error_variance": float(full_variance[index]),
                "loss_pixel_signed_bias": float(loss_bias[index]),
                "loss_pixel_target_mse": float(loss_mse[index]),
                "loss_pixel_error_variance": float(loss_variance[index]),
                "loss_mask_fraction": float(mask_fraction[index]),
                "loss_valid_pixels": int(valid_count[index]),
            })
        pooled_mask = mask
        pooled_error = error[pooled_mask]
        summaries[method_id] = {
            "target_sha256": item["target_sha256"],
            "loss_mask_sha256": item["loss_mask_sha256"],
            "inference_available": bool(item["inference_available"]),
            "group_mean_all_pixel_signed_bias": float(full_bias.mean()),
            "group_sd_all_pixel_signed_bias": float(full_bias.std(ddof=0)),
            "pooled_all_pixel_signed_bias": float(error.mean()),
            "pooled_all_pixel_target_mse": float(np.square(error).mean()),
            "pooled_all_pixel_error_variance": float(error.var()),
            "group_mean_loss_pixel_signed_bias": float(loss_bias.mean()),
            "group_sd_loss_pixel_signed_bias": float(loss_bias.std(ddof=0)),
            "pooled_loss_pixel_signed_bias": float(pooled_error.mean()),
            "pooled_loss_pixel_target_mse": float(np.square(pooled_error).mean()),
            "pooled_loss_pixel_error_variance": float(pooled_error.var()),
            "mean_loss_mask_fraction": float(mask_fraction.mean()),
            "total_loss_valid_pixels": int(valid_count.sum()),
        }
    return rows, summaries


def run_l3_target_audit(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    if root.exists():
        raise FileExistsError(root)
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_L3_MODEL_RUNS":
        raise ValueError("L3 RRNS模型筛选协议必须已冻结")
    training_role = protocol["data"]["training_role"]
    group_ids = tuple(phase_l_group_ids(training_role))
    if list(protocol["data"]["training_group_id_interval"]) != [group_ids[0], group_ids[-1] + 1]:
        raise ValueError("协议train group范围与Phase L角色登记不匹配")
    root.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest_path = root / "target_audit_manifest.json"
    _write_json(manifest_path, {
        "status": "running",
        "protocol_id": protocol["protocol_id"],
        "started_utc": started,
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    })
    try:
        train = build_phase_l_role_arrays(
            training_role,
            reference_count=int(protocol["data"]["training_reference_bank_size"]),
            group_ids=group_ids,
            include_reference_scenes=True,
            conditions={},
        )
        if train["array_sha256"]["noisy_reference_hr"] != array_sha256(train["noisy_reference_hr"]):
            raise ValueError("生成的noisy reference bank hash不一致")
        targets = build_l3_target_banks(
            train,
            looks=int(protocol["data"]["base_degradation"]["reference_looks"]),
        )
        rows, summaries = summarize_target_errors(train["group_ids"], train["clean_hr"], targets)
        csv_path = root / "target_metrics_per_group.csv"
        fields = list(rows[0])
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary_path = root / "target_summary.json"
        _write_json(summary_path, {
            "status": "complete",
            "training_role": training_role,
            "group_count": len(group_ids),
            "methods": summaries,
            "test_set_accessed": False,
            "test_set_used": False,
        })
        input_manifest = {
            "role_manifest": {
                "role": train["role"],
                "group_ids_sha256": array_sha256(train["group_ids"]),
                "arrays_sha256": train["array_sha256"],
            },
            "protocol_sha256": _file_sha256(PROTOCOL_PATH),
        }
        source_paths = (
            Path(__file__),
            Path("scripts/phase_l_data.py"),
            Path("scripts/phase_l_supervision.py"),
            Path("scripts/phase_l_runner.py"),
        )
        output_hashes = {
            csv_path.name: _file_sha256(csv_path),
            summary_path.name: _file_sha256(summary_path),
        }
        command = shlex.join([sys.executable, "-m", "scripts.phase_l_l3_target_audit", "--output-dir", str(root)])
        final = {
            "status": "complete",
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": input_manifest["protocol_sha256"],
            "input_manifest": input_manifest,
            "input_manifest_sha256": hashlib.sha256(
                json.dumps(input_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "source_sha256": {str(path): _file_sha256(path) for path in source_paths},
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__, "device": "CPU"},
            "command": command,
            "started_utc": started,
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "group_count": len(group_ids),
            "output_rows": len(rows),
            "outputs_sha256": output_hashes,
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        }
        _write_json(manifest_path, final)
        return final
    except Exception as exc:
        _write_json(manifest_path, {
            "status": "failed",
            "protocol_id": protocol["protocol_id"],
            "started_utc": started,
            "failed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "exception_type": type(exc).__name__,
            "exception": str(exc),
            "test_set_accessed": False,
            "test_set_used": False,
            "evaluation_l4_accessed": False,
            "l6_evaluation_accessed": False,
            "stress_accessed": False,
        })
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="审计Phase L3参考监督目标偏差")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = run_l3_target_audit(args.output_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
