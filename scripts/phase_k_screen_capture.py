#!/usr/bin/env python3
"""Phase K 首次 Screen 评价的固定分层定性样本捕获器。"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts import run_phase_k as runner
from scripts.phase_k_data import SCENE_TYPES
from scripts.phase_k_screen_validation import validate_screen_rows

ROLE_NAMES = ("screen_a", "screen_b", "screen_c")
CAPTURE_PER_SCENE = 4
CAPTURE_ROOT = runner.EXPERIMENT_ROOT / "screen_qualitative_capture"
_STATE: dict[str, Any] = {"cohorts": {}, "expected_group_metadata": {}, "run_files": {}, "active": None}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _selection_indices(group_ids: np.ndarray, scene_types: list[str]) -> list[int]:
    chosen: list[int] = []
    for scene_type in SCENE_TYPES:
        candidates = sorted(
            (int(group_id), index)
            for index, (group_id, observed_type) in enumerate(zip(group_ids, scene_types, strict=True))
            if observed_type == scene_type
        )
        if len(candidates) < CAPTURE_PER_SCENE:
            raise ValueError(f"{scene_type} 屏幕场景不足 {CAPTURE_PER_SCENE} 个定性样本")
        chosen.extend(index for _, index in candidates[:CAPTURE_PER_SCENE])
    return sorted(chosen)


def _save_npz_atomic(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.npz")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _wrap_materialize() -> None:
    original = runner._materialize

    def materialize(role: str, target_mode: str, **kwargs: Any):
        arrays, manifest, manifest_sha = original(role, target_mode, **kwargs)
        if role in ROLE_NAMES and target_mode == "clean":
            scene_types = list(manifest["scene_types"])
            _STATE["expected_group_metadata"][role] = {
                int(group_id): {
                    "scene_type": scene_types[index],
                    "looks": int(arrays["looks"][index]),
                    "psf_sigma": float(arrays["psf_sigmas"][index]),
                    "noise_correlation_scale": float(arrays["noise_correlation_scales"][index]),
                }
                for index, group_id in enumerate(arrays["group_ids"])
            }
            indices = _selection_indices(arrays["group_ids"], scene_types)
            _STATE["cohorts"][role] = {
                "indices": indices,
                "group_ids": arrays["group_ids"][indices].astype(np.int64, copy=True),
                "scene_types": [scene_types[index] for index in indices],
                "looks": arrays["looks"][indices].astype(np.int16, copy=True),
                "psf_sigmas": arrays["psf_sigmas"][indices].astype(np.float32, copy=True),
                "noise_correlation_scales": arrays["noise_correlation_scales"][indices].astype(np.float32, copy=True),
                "references": arrays["references"][indices, 0].astype(np.float32, copy=True),
                "inputs": arrays["inputs"][indices, 0].astype(np.float32, copy=True),
            }
            cohort_path = CAPTURE_ROOT / "cohorts" / f"{role}.npz"
            cohort = _STATE["cohorts"][role]
            _save_npz_atomic(
                cohort_path,
                group_ids=cohort["group_ids"],
                scene_types=np.asarray(cohort["scene_types"], dtype="U32"),
                looks=cohort["looks"],
                psf_sigmas=cohort["psf_sigmas"],
                noise_correlation_scales=cohort["noise_correlation_scales"],
                references=cohort["references"],
                inputs=cohort["inputs"],
            )
            _STATE["cohort_meta"][role] = {
                "source_manifest_sha256": manifest_sha,
                "selection_rule": f"每类按 group_id 升序取前 {CAPTURE_PER_SCENE} 组",
                "cohort_indices": indices,
                "group_ids": cohort["group_ids"].tolist(),
                "scene_types": cohort["scene_types"],
                "looks": cohort["looks"].astype(int).tolist(),
                "psf_sigmas": cohort["psf_sigmas"].astype(float).tolist(),
                "noise_correlation_scales": cohort["noise_correlation_scales"].astype(float).tolist(),
                "cohort_indices": indices,
                "capture_file": str(cohort_path.relative_to(runner.ROOT)),
                "capture_file_sha256": _file_sha256(cohort_path),
            }
        return arrays, manifest, manifest_sha

    runner._materialize = materialize


def _wrap_screen_validator() -> None:
    # v5 cohort group IDs intentionally use separate namespaces; validate coverage within each cohort.
    def validate(rows, expected_runs, *, expected_groups_per_cohort, expected_group_metadata=None):
        cohort_metadata = expected_group_metadata or _STATE.get("expected_group_metadata", {})
        return validate_screen_rows(
            rows,
            expected_runs,
            expected_groups_per_cohort=expected_groups_per_cohort,
            expected_group_metadata=cohort_metadata,
        )

    runner._validate_screen_rows = validate
    original_source_hashes = runner._source_hashes

    def source_hashes(names: tuple[str, ...]) -> dict[str, str]:
        if "run_phase_k.py" in names and "phase_k_statistics.py" in names:
            names = tuple(dict.fromkeys((*names, "phase_k_screen_validation.py", "phase_k_screen_integrity.py")))
        return original_source_hashes(names)

    runner._source_hashes = source_hashes


def _wrap_checkpoint_loader() -> None:
    original = runner.load_model_checkpoint
    protocol, _ = runner._load_protocol()
    sizes = [int(protocol["data"]["roles"][role]["count"]) for role in ROLE_NAMES]
    if len(set(sizes)) != 1:
        raise ValueError("Screen-A/B/C 样本数不一致，捕获器不适用")
    cohort_size = sizes[0]

    def load_checkpoint(path: Path, model: torch.nn.Module):
        result = original(path, model)
        run_dir = Path(path).parent
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        fingerprint = manifest["input_fingerprint"]
        method_id = str(fingerprint["method_id"])
        robustness_name = runner._robustness_name(manifest)
        variant_id = runner._variant_id(method_id, robustness_name)
        seed = int(manifest["seed"])
        run_id = f"{_safe_name(variant_id)}_s{seed}"
        active = {
            "run_id": run_id,
            "method_id": method_id,
            "variant_id": variant_id,
            "seed": seed,
            "robustness_name": robustness_name,
            "sample_count": 0,
            "outputs": {role: {} for role in ROLE_NAMES},
        }
        _STATE["active"] = active
        original_forward = model.forward

        def forward_with_capture(inputs: torch.Tensor):
            start = active["sample_count"]
            output = original_forward(inputs)
            predictions = output.prediction.detach().float().cpu().numpy()[:, 0]
            coarse = None if output.coarse is None else output.coarse.detach().float().cpu().numpy()[:, 0]
            proportions = None if output.proportions is None else output.proportions.detach().float().cpu().numpy()
            batch_size = len(predictions)
            dirty_roles: set[str] = set()
            for offset in range(batch_size):
                absolute_index = start + offset
                cohort_index = absolute_index // cohort_size
                if cohort_index >= len(ROLE_NAMES):
                    raise ValueError(f"Screen 推理样本数超出冻结队列：{active['run_id']}")
                role = ROLE_NAMES[cohort_index]
                local_index = absolute_index % cohort_size
                cohort = _STATE["cohorts"].get(role)
                if cohort is None:
                    raise RuntimeError(f"Screen cohort 尚未按固定规则登记：{role}")
                if local_index in cohort["indices"]:
                    captured = {"prediction": predictions[offset].astype(np.float32, copy=True)}
                    if coarse is not None:
                        captured["coarse"] = coarse[offset].astype(np.float32, copy=True)
                    if proportions is not None:
                        captured["proportions"] = proportions[offset].astype(np.float32, copy=True)
                    active["outputs"][role][local_index] = captured
                    dirty_roles.add(role)
            active["sample_count"] += batch_size
            for role in sorted(dirty_roles):
                _flush_run_role(active, role)
            return output

        model.forward = forward_with_capture
        _STATE["run_files"][run_id] = {
            "method_id": method_id,
            "variant_id": variant_id,
            "seed": seed,
            "robustness_name": robustness_name,
            "run_dir": str(run_dir.relative_to(runner.ROOT)),
        }
        return result

    runner.load_model_checkpoint = load_checkpoint


def _flush_run_role(active: dict[str, Any], role: str) -> None:
    cohort = _STATE["cohorts"][role]
    outputs = active["outputs"][role]
    indices = sorted(outputs)
    path = CAPTURE_ROOT / "predictions" / active["run_id"] / f"{role}.npz"
    payload = dict(
        indices=np.asarray(indices, dtype=np.int16),
        group_ids=np.asarray([cohort["group_ids"][cohort["indices"].index(index)] for index in indices], dtype=np.int64),
        predictions=np.stack([outputs[index]["prediction"] for index in indices]).astype(np.float32),
    )
    for field in ("coarse", "proportions"):
        if indices and all(field in outputs[index] for index in indices):
            payload[field] = np.stack([outputs[index][field] for index in indices]).astype(np.float32)
    _save_npz_atomic(path, **payload)


def main() -> int:
    CAPTURE_ROOT.mkdir(parents=True, exist_ok=False)
    _STATE["cohort_meta"] = {}
    _STATE["expected_group_metadata"] = {}
    _wrap_materialize()
    _wrap_screen_validator()
    _wrap_checkpoint_loader()
    args = runner._build_parser().parse_args(["evaluate-screen", "--device", "cuda", "--eval-batch-size", "16"])
    runner.evaluate_screen(args)

    selected_indices_by_role = {
        role: _STATE["cohorts"][role]["indices"] for role in ROLE_NAMES
    }
    expected_ids = set(_STATE["run_files"])
    integrity = {}
    for run_id in sorted(expected_ids):
        run_ok = True
        for role in ROLE_NAMES:
            expected = selected_indices_by_role[role]
            observed = sorted(_STATE["active"]["outputs"][role]) if _STATE["active"]["run_id"] == run_id else None
            path = CAPTURE_ROOT / "predictions" / run_id / f"{role}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as archive:
                    observed = archive["indices"].astype(int).tolist()
            if observed != expected:
                run_ok = False
                raise ValueError(f"定性样本捕获不完整：{run_id}/{role}，得到 {observed}，预期 {expected}")
        integrity[run_id] = run_ok

    prediction_files = {}
    for run_id, run_record in sorted(_STATE["run_files"].items()):
        prediction_files[run_id] = {}
        for role in ROLE_NAMES:
            path = CAPTURE_ROOT / "predictions" / run_id / f"{role}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"缺少定性预测捕获：{run_id}/{role}")
            with np.load(path, allow_pickle=False) as archive:
                indices = archive["indices"].astype(int).tolist()
                group_ids = archive["group_ids"].astype(int).tolist()
            cohort = _STATE["cohorts"][role]
            if indices != cohort["indices"] or group_ids != cohort["group_ids"].astype(int).tolist():
                raise ValueError(f"定性预测捕获的固定样本身份不符：{run_id}/{role}")
            prediction_files[run_id][role] = {
                "path": str(path.relative_to(runner.ROOT)),
                "sha256": _file_sha256(path),
                "indices": indices,
                "group_ids": group_ids,
            }

    capture_manifest = {
        "capture_id": "phase-k-screen-qualitative-v1",
        "capture_rule": f"Screen-A/B/C 每种场景类型按 group_id 升序取前 {CAPTURE_PER_SCENE} 组；固定元数据选择，不使用模型指标",
        "qualitative_protocol": "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json",
        "qualitative_protocol_sha256": _file_sha256(runner.ROOT / "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json"),
        "qualitative_figure_rule": "误差图覆盖每个 cohort 的全部32个固定 group；Screen-A比较示例、分解与剖面按每类group_id最小值固定选择，不按指标筛选。",
        "screen_access_count": 1,
        "cohorts": _STATE["cohort_meta"],
        "runs": _STATE["run_files"],
        "prediction_files": prediction_files,
        "run_role_coverage": integrity,
        "script_sha256": _file_sha256(Path(__file__)),
        "screen_validator_source": "scripts/phase_k_screen_validation.py",
        "screen_validator_source_sha256": _file_sha256(runner.ROOT / "scripts/phase_k_screen_validation.py"),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_accessed": False,
        "historical_jr6_screen_accessed": False,
    }
    manifest_path = CAPTURE_ROOT / "capture_manifest.json"
    manifest_path.write_text(json.dumps(capture_manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    completion_path = runner.EXPERIMENT_ROOT / "screen_access_completed.json"
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    completion["qualitative_capture_manifest"] = str(manifest_path.relative_to(runner.ROOT))
    completion["qualitative_capture_manifest_sha256"] = _file_sha256(manifest_path)
    completion["qualitative_capture_script_sha256"] = capture_manifest["script_sha256"]
    completion["screen_validator_source_sha256"] = capture_manifest["screen_validator_source_sha256"]
    temporary = completion_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(completion, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, completion_path)
    print(f"一次性 Screen 定性样本捕获完成，记录见 {manifest_path.relative_to(runner.ROOT)}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
