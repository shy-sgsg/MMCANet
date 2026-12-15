"""Phase K Screen 结果与定性捕获的哈希及 cohort 完整性校验。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_file(root: Path, relative_path: str) -> Path:
    root = root.resolve()
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Screen manifest 路径越出项目根目录：{relative_path}") from error
    if not path.is_file():
        raise FileNotFoundError(f"Screen manifest 引用文件不存在：{relative_path}")
    return path


def expected_group_metadata(cohort_manifest_entries: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    """从正式 materialize manifest 构造 group_id 到冻结场景元数据的映射。"""
    result: dict[str, dict[int, dict[str, Any]]] = {}
    for role in ("screen_a", "screen_b", "screen_c"):
        entry = cohort_manifest_entries.get(role)
        if not isinstance(entry, dict) or not isinstance(entry.get("manifest"), dict):
            raise ValueError(f"Screen completion 缺少 {role} cohort manifest")
        manifest = entry["manifest"]
        start = int(manifest["group_id_start"])
        stop = int(manifest["group_id_stop_exclusive"])
        ids = list(range(start, stop))
        if int(manifest.get("count", -1)) != len(ids):
            raise ValueError(f"{role} cohort manifest count 与 group_id 范围不符")
        fields = ("scene_types", "looks", "psf_sigmas", "noise_correlation_scales")
        if any(len(manifest.get(field, [])) != len(ids) for field in fields):
            raise ValueError(f"{role} cohort manifest 元数据长度与 group_id 范围不符")
        result[role] = {
            group_id: {
                "scene_type": manifest["scene_types"][index],
                "looks": int(manifest["looks"][index]),
                "psf_sigma": float(manifest["psf_sigmas"][index]),
                "noise_correlation_scale": float(manifest["noise_correlation_scales"][index]),
            }
            for index, group_id in enumerate(ids)
        }
    return result


def verify_capture_chain(
    root: Path,
    completion: dict[str, Any],
    *,
    completion_path: Path | None = None,
) -> tuple[Path, dict[str, Any], dict[str, str]]:
    """校验 CSV、capture manifest、cohort NPZ 和每个 run×cohort prediction NPZ。"""
    if int(completion.get("screen_access_count", 0)) != 1:
        raise ValueError("Screen 完成标记不是单次访问")
    if completion.get("test_set_accessed") or completion.get("test_set_used"):
        raise ValueError("Screen 完成标记违反 test 隔离合同")
    csv_relative = completion.get("result_csv")
    csv_expected_sha = completion.get("result_csv_sha256")
    if not csv_relative or not csv_expected_sha:
        raise ValueError("Screen 完成标记缺少结果 CSV 路径或 SHA256")
    csv_path = _project_file(root, str(csv_relative))
    if sha256_file(csv_path) != csv_expected_sha:
        raise ValueError("Screen 逐组 CSV 与一次性完成标记中的 SHA256 不符")
    verified = {str(csv_relative): str(csv_expected_sha)}

    capture_relative = completion.get("qualitative_capture_manifest")
    capture_expected_sha = completion.get("qualitative_capture_manifest_sha256")
    if capture_relative is None:
        if completion_path is not None:
            candidate = completion_path.parent / "screen_qualitative_capture/capture_manifest.json"
            if candidate.is_file():
                raise ValueError("存在定性捕获 manifest，但 Screen 完成标记未绑定其 SHA256")
        return csv_path, {}, verified
    if not capture_expected_sha:
        raise ValueError("Screen 完成标记缺少定性捕获 manifest SHA256")
    capture_path = _project_file(root, str(capture_relative))
    if sha256_file(capture_path) != capture_expected_sha:
        raise ValueError("定性捕获 manifest 与 Screen 完成标记中的 SHA256 不符")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if int(capture.get("screen_access_count", 0)) != 1:
        raise ValueError("定性捕获 manifest 不是单次 Screen 捕获")
    if capture.get("test_set_accessed") or capture.get("test_set_used"):
        raise ValueError("定性捕获 manifest 违反 test 隔离合同")
    verified[str(capture_relative)] = str(capture_expected_sha)

    capture_script_relative = "scripts/phase_k_screen_capture.py"
    capture_script_sha = capture.get("script_sha256")
    if (
        not capture_script_sha
        or capture_script_sha != completion.get("qualitative_capture_script_sha256")
        or sha256_file(_project_file(root, capture_script_relative)) != capture_script_sha
    ):
        raise ValueError("定性捕获脚本 SHA256 与 capture manifest/Screen completion 不符")
    verified[capture_script_relative] = str(capture_script_sha)

    validator_relative = "scripts/phase_k_screen_validation.py"
    validator_sha = capture.get("screen_validator_source_sha256")
    if (
        capture.get("screen_validator_source") != validator_relative
        or not validator_sha
        or validator_sha != completion.get("screen_validator_source_sha256")
        or sha256_file(_project_file(root, validator_relative)) != validator_sha
    ):
        raise ValueError("Screen 行校验源码路径或 SHA256 与 capture manifest/Screen completion 不符")
    verified[validator_relative] = str(validator_sha)

    protocol_relative = "protocols/phase_k/phase_k_qualitative_sample_protocol_v2.json"
    protocol_sha = capture.get("qualitative_protocol_sha256")
    if (
        capture.get("qualitative_protocol") != protocol_relative
        or not protocol_sha
        or sha256_file(_project_file(root, protocol_relative)) != protocol_sha
    ):
        raise ValueError("定性样本协议路径或 SHA256 与 capture manifest 不符")
    verified[protocol_relative] = str(protocol_sha)

    cohorts = capture.get("cohorts", {})
    for role in ("screen_a", "screen_b", "screen_c"):
        record = cohorts.get(role)
        if not isinstance(record, dict):
            raise ValueError(f"定性捕获 manifest 缺少 cohort：{role}")
        relative = str(record["capture_file"])
        expected_sha = str(record["capture_file_sha256"])
        path = _project_file(root, relative)
        if sha256_file(path) != expected_sha:
            raise ValueError(f"{role} cohort NPZ 与捕获 manifest 中的 SHA256 不符")
        verified[relative] = expected_sha
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        expected_ids = [int(value) for value in record["group_ids"]]
        if arrays["group_ids"].astype(int).tolist() != expected_ids:
            raise ValueError(f"{role} cohort NPZ group_id 与捕获 manifest 不符")
        for field in ("scene_types", "looks", "psf_sigmas", "noise_correlation_scales"):
            if field not in arrays or arrays[field].tolist() != record[field]:
                # Float32 capture arrays can differ from JSON decimal round trips by a few ulps.
                if field not in arrays or len(arrays[field]) != len(record[field]):
                    raise ValueError(f"{role} cohort NPZ 的 {field} 与捕获 manifest 不符")
                actual = np.asarray(arrays[field])
                expected = np.asarray(record[field])
                if field in {"psf_sigmas", "noise_correlation_scales"}:
                    equal = np.allclose(actual.astype(float), expected.astype(float), atol=1e-6, rtol=0)
                else:
                    equal = np.array_equal(actual.astype(str), expected.astype(str))
                if not equal:
                    raise ValueError(f"{role} cohort NPZ 的 {field} 与捕获 manifest 不符")

        frozen_entry = completion.get("cohort_manifests", {}).get(role)
        if not isinstance(frozen_entry, dict) or not isinstance(frozen_entry.get("manifest"), dict):
            raise ValueError(f"Screen 完成标记缺少冻结 cohort manifest：{role}")
        frozen = frozen_entry["manifest"]
        manifest_relative = frozen_entry.get("path")
        manifest_expected_sha = frozen_entry.get("sha256")
        if not manifest_relative or not manifest_expected_sha:
            raise ValueError(f"Screen 完成标记缺少 {role} cohort manifest 文件路径/SHA256")
        manifest_path = _project_file(root, str(manifest_relative))
        if sha256_file(manifest_path) != manifest_expected_sha:
            raise ValueError(f"{role} Screen cohort manifest 文件 SHA256 不符")
        verified[str(manifest_relative)] = str(manifest_expected_sha)
        if manifest_expected_sha != record.get("source_manifest_sha256"):
            raise ValueError(f"{role} capture 未绑定 Screen completion 中的 cohort manifest SHA256")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != frozen:
            raise ValueError(f"{role} cohort manifest 文件内容与 Screen completion 不符")
        indices = [int(value) for value in record["cohort_indices"]]
        if any(index < 0 or index >= int(frozen["count"]) for index in indices):
            raise ValueError(f"{role} 定性样本索引超出冻结 cohort")
        expected_ids = [int(frozen["group_id_start"]) + index for index in indices]
        if expected_ids != [int(value) for value in record["group_ids"]]:
            raise ValueError(f"{role} 定性样本 group_id 与 Screen 冻结 cohort 不符")
        frozen_fields = {
            "scene_types": "scene_type",
            "looks": "looks",
            "psf_sigmas": "psf_sigma",
            "noise_correlation_scales": "noise_correlation_scale",
        }
        for source_field, capture_field in frozen_fields.items():
            expected_values = [frozen[source_field][index] for index in indices]
            actual_values = record[source_field]
            if source_field in {"psf_sigmas", "noise_correlation_scales"}:
                equal = np.allclose(np.asarray(expected_values, dtype=float), np.asarray(actual_values, dtype=float), atol=1e-6, rtol=0)
            else:
                equal = np.asarray(expected_values).astype(str).tolist() == np.asarray(actual_values).astype(str).tolist()
            if not equal:
                raise ValueError(f"{role} 捕获的 {capture_field} 与 Screen 冻结 cohort 不符")

    predictions = capture.get("prediction_files", {})
    runs = capture.get("runs", {})
    if set(predictions) != set(runs):
        raise ValueError("定性预测文件清单与捕获 run 清单不一致")
    for run_id, role_files in predictions.items():
        if set(role_files) != {"screen_a", "screen_b", "screen_c"}:
            raise ValueError(f"{run_id} prediction cohort 文件不完整")
        for role, record in role_files.items():
            relative = str(record["path"])
            expected_sha = str(record["sha256"])
            path = _project_file(root, relative)
            if sha256_file(path) != expected_sha:
                raise ValueError(f"定性预测 NPZ 与捕获 manifest 中的 SHA256 不符：{run_id}/{role}")
            verified[relative] = expected_sha
            with np.load(path, allow_pickle=False) as archive:
                indices = archive["indices"].astype(int).tolist()
                group_ids = archive["group_ids"].astype(int).tolist()
            cohort = cohorts[role]
            if indices != [int(value) for value in cohort["cohort_indices"]]:
                raise ValueError(f"定性预测 NPZ 固定样本索引与 cohort 清单不符：{run_id}/{role}")
            if group_ids != [int(value) for value in cohort["group_ids"]]:
                raise ValueError(f"定性预测 NPZ group_id 与 cohort 清单不符：{run_id}/{role}")
            if indices != [int(value) for value in record["indices"]] or group_ids != [int(value) for value in record["group_ids"]]:
                raise ValueError(f"定性预测 NPZ 元数据与 capture manifest 不符：{run_id}/{role}")
    return csv_path, capture, verified
