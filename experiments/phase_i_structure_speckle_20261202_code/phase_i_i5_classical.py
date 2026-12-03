"""Phase I 的 Bicubic 与已知 look Lee+Bicubic 参考基线。"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import LOOKS_LEVELS, PHASE_I_GROUP_RANGES, group_role
from experiments.phase_i_structure_speckle_20261202_code.phase_i_evaluation import aggregate_group_metrics, evaluate_fixed_noise
from experiments.phase_i_structure_speckle_20261202_code.phase_i_governance import environment_record, git_record, sha256_file, verify_frozen_protocol

REPO = Path(__file__).resolve().parents[2]
SOURCE_PATHS = (
    Path(__file__),
    Path(__file__).with_name("phase_i_data.py"),
    Path(__file__).with_name("phase_i_evaluation.py"),
    Path(__file__).with_name("phase_i_governance.py"),
    Path(__file__).with_name("phase_i_metrics.py"),
)
ACCESS_FLAGS = (
    "test_set_accessed", "test_set_used",
    "historical_confirmation_payload_accessed", "historical_confirmation_payload_used",
    "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used",
)
SCREEN_GROUP_IDS = tuple(range(*PHASE_I_GROUP_RANGES["i1_screen_v2"]))


def validate_screen_group_ids(group_ids: list[int]) -> list[int]:
    normalized = [int(value) for value in group_ids]
    if normalized != list(SCREEN_GROUP_IDS) or any(group_role(value) != "i1_screen_v2" for value in normalized):
        raise ValueError("classical baseline requires the exact registered Screen group IDs")
    return normalized


def failure_record(error: Exception) -> dict[str, Any]:
    record = {"status": "FAILED", "exception_type": type(error).__name__, "exception_message": str(error)}
    record.update({flag: False for flag in ACCESS_FLAGS})
    return record


def _validate_image(image: torch.Tensor) -> None:
    if image.ndim != 4 or image.shape[1] != 1 or not image.is_floating_point() or not torch.isfinite(image).all():
        raise ValueError("baseline input must be a finite floating tensor [B,1,H,W]")
    if min(image.shape[-2:]) < 4:
        raise ValueError("baseline input spatial dimensions must be at least 4")


class BicubicX2(nn.Module):
    """固定 bicubic ×2 插值，无额外拉伸或裁剪。"""

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _validate_image(image)
        return F.interpolate(image, scale_factor=2.0, mode="bicubic", align_corners=False)


class LeeBicubicX2(nn.Module):
    """7×7 局部均值 Lee 强度滤波，再做 bicubic ×2。"""

    def __init__(self, look: int, window: int = 7):
        super().__init__()
        if isinstance(look, bool) or not isinstance(look, int) or look < 1:
            raise ValueError("Lee baseline requires a positive look value")
        if isinstance(window, bool) or not isinstance(window, int) or window != 7:
            raise ValueError("Lee baseline freezes a 7x7 window")
        self.look = look
        self.window = window

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _validate_image(image)
        if min(image.shape[-2:]) <= self.window // 2:
            raise ValueError("Lee reflection padding requires image dimensions greater than 3")
        padded = F.pad(image, (3, 3, 3, 3), mode="reflect")
        local_mean = F.avg_pool2d(padded, kernel_size=self.window, stride=1)
        local_second = F.avg_pool2d(F.pad(image.square(), (3, 3, 3, 3), mode="reflect"), kernel_size=self.window, stride=1)
        local_variance = torch.clamp(local_second - local_mean.square(), min=0.0)
        noise_variance = local_mean.square() / float(self.look)
        signal_variance = torch.clamp(local_variance - noise_variance, min=0.0)
        weight = signal_variance / torch.clamp(signal_variance + noise_variance, min=1e-12)
        filtered = local_mean + weight * (image - local_mean)
        return F.interpolate(filtered, scale_factor=2.0, mode="bicubic", align_corners=False)


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def writable_float32(values: Any) -> np.ndarray:
    """将只读映射输入复制为可写 float32，避免 torch.from_numpy 未定义行为警告。"""
    return np.array(values, dtype=np.float32, copy=True)


def cli_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "输出目录": result["output_root"],
        "记录数": result["rows"],
        "耗时秒": result["elapsed_s"],
        "协议SHA256": result["protocol_sha256"],
    }


def evaluate_protocol(protocol_path: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    protocol = verify_frozen_protocol(protocol_file)
    if protocol.get("phase") != "I5-CLASSICAL-SCREEN-ADDENDUM" or protocol.get("selection_or_model_choice") is not True:
        raise ValueError("classical baseline protocol must declare a consumed Screen addendum")
    for flag in ("test_set_accessed", "test_set_used", "historical_confirmation_payload_accessed", "historical_confirmation_payload_used", "historical_phase_g_or_h_evaluation_payload_accessed", "historical_phase_g_or_h_evaluation_payload_used"):
        if protocol.get(flag) is not False:
            raise ValueError(f"protocol must set {flag}=false")
    actual_sources = {path.name: sha256_file(path) for path in SOURCE_PATHS}
    if actual_sources != protocol.get("source_sha256"):
        raise ValueError("classical baseline source hash differs from frozen protocol")
    dataset = protocol.get("dataset", {})
    if dataset.get("role") != "i1_screen_v2":
        raise ValueError("classical baseline only accepts the registered I1 Screen role")
    paths = {name: _resolve(dataset[name]) for name in ("scene_bank", "scene_manifest", "noise_bank", "noise_manifest")}
    hash_keys = {"scene_bank": "scene_bank_sha256", "scene_manifest": "scene_manifest_sha256", "noise_bank": "noise_bank_sha256", "noise_manifest": "noise_manifest_sha256"}
    for name, path in paths.items():
        if sha256_file(path) != dataset.get(hash_keys[name]):
            raise ValueError(f"{name} hash does not match the frozen protocol")
    scene_manifest = _read_json(paths["scene_manifest"])
    noise_manifest = _read_json(paths["noise_manifest"])
    if scene_manifest.get("bank_sha256") != dataset["scene_bank_sha256"] or noise_manifest.get("bank_sha256") != dataset["noise_bank_sha256"]:
        raise ValueError("data manifest bank hash mismatch")
    expected_replicate = int(protocol["screen_noise_replicate"])
    if noise_manifest.get("role") != "i1_screen_v2" or noise_manifest.get("replicate") != expected_replicate:
        raise ValueError("noise manifest role/replicate does not match the registered Screen protocol")
    group_ids = validate_screen_group_ids(dataset["group_ids"])
    looks = [int(value) for value in dataset["looks"]]
    if len(group_ids) != 512 or len(set(group_ids)) != 512 or looks != [1, 2, 3, 4, 6, 8]:
        raise ValueError("Screen matrix must contain 512 groups and looks [1,2,3,4,6,8]")
    scene_records = scene_manifest.get("records", [])
    if [int(record["group_id"]) for record in scene_records] != group_ids:
        raise ValueError("scene manifest group order mismatch")
    if [int(value) for value in noise_manifest.get("group_ids", [])] != group_ids or noise_manifest.get("looks_levels") != looks:
        raise ValueError("noise manifest group/look order mismatch")
    for manifest in (scene_manifest, noise_manifest):
        if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
            raise ValueError("data manifests must record test flags as false")
    output_root = _resolve(protocol["output_root"])
    if output_root.exists():
        raise FileExistsError(output_root)
    if protocol.get("device", "cuda") == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("frozen baseline protocol requires CUDA")
    device = torch.device(protocol.get("device", "cuda"))
    scenes = writable_float32(np.load(paths["scene_bank"], mmap_mode="r"))
    noise = writable_float32(np.load(paths["noise_bank"], mmap_mode="r"))
    if scenes.shape[0] != 512 or scenes.ndim != 4 or scenes.shape[1] != 1 or noise.shape[:2] != (512, len(looks)):
        raise ValueError("scene/noise bank shapes do not match the frozen Screen protocol")
    metadata = {int(record["group_id"]): record for record in scene_records}
    noise_by_look = {look: np.asarray(noise[:, index], dtype=np.float32) for index, look in enumerate(looks)}
    started = time.perf_counter()
    output_root.mkdir(parents=True, exist_ok=False)
    try:
        rows = evaluate_fixed_noise(BicubicX2(), scenes, noise_by_look, group_ids, model_id="Bicubic_X2", seed=-1, metadata_by_group=metadata, device=device, batch_size=8)
        for look in looks:
            rows.extend(evaluate_fixed_noise(LeeBicubicX2(look), scenes, {look: noise_by_look[look]}, group_ids, model_id="Lee_Bicubic_X2", seed=-1, metadata_by_group=metadata, device=device, batch_size=8))
        summaries = aggregate_group_metrics(rows)
        _write_csv(output_root / "per_group_metrics.csv", rows)
        _write_csv(output_root / "summary_by_model_look.csv", summaries)
        result = {
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "protocol_path": str(protocol_file), "output_root": str(output_root),
            "protocol_sha256": protocol["protocol_sha256"], "dataset_role": dataset["role"],
            "group_ids": group_ids, "looks": looks,
            "data_sha256": {name: sha256_file(path) for name, path in paths.items()},
            "source_sha256": actual_sources, "environment": environment_record(), "git": git_record(),
            "methods": ["Bicubic_X2", "Lee_Bicubic_X2"], "lee_window": 7,
            "lee_noise_variance": "local_mean^2/look for controlled Gamma intensity noise",
            "rows": len(rows), "summary_rows": len(summaries), "elapsed_s": time.perf_counter() - started,
            "result_sha256": {name: sha256_file(output_root / name) for name in ("per_group_metrics.csv", "summary_by_model_look.csv")},
            "selection_or_model_choice": True, "independent_validation": False,
            "test_set_accessed": False, "test_set_used": False,
            "historical_confirmation_payload_accessed": False, "historical_confirmation_payload_used": False,
            "historical_phase_g_or_h_evaluation_payload_accessed": False, "historical_phase_g_or_h_evaluation_payload_used": False,
            "session_access_disclosure": protocol["session_access_disclosure"],
        }
        (output_root / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return result
    except Exception as error:
        (output_root / "failure.json").write_text(json.dumps(failure_record(error), ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 I5 的 Bicubic 与 Lee+Bicubic 固定 Screen 基线")
    parser.add_argument("--protocol", required=True)
    args = parser.parse_args()
    result = evaluate_protocol(args.protocol)
    print(json.dumps(cli_summary(result), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
