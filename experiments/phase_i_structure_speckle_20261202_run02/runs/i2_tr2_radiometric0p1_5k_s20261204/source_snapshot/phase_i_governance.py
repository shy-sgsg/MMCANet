"""Phase I create-once protocols, manifests, and environment fingerprints."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import torch


def canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(paths: list[str | Path]) -> dict[str, str]:
    return {str(Path(path)): sha256_file(path) for path in paths}


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def environment_record() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_available": cuda,
        "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
        "gpu_memory_total_bytes": torch.cuda.get_device_properties(0).total_memory if cuda else None,
    }


def git_record() -> dict[str, Any]:
    return {
        "branch": _git("branch", "--show-current"),
        "head": _git("rev-parse", "HEAD"),
        "status_porcelain": _git("status", "--short", "--untracked-files=all"),
    }


def write_frozen_protocol(path: str | Path, protocol: Mapping[str, Any]) -> str:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    value = dict(protocol)
    value.setdefault("schema_version", 1)
    value["protocol_sha256"] = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    with destination.open("xb") as stream:
        stream.write(payload)
    return value["protocol_sha256"]


def verify_frozen_protocol(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = value.pop("protocol_sha256", None)
    if not isinstance(expected, str) or len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise ValueError("protocol must contain a lowercase 64-character SHA-256")
    actual = hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    if actual != expected:
        raise ValueError("frozen protocol SHA-256 mismatch")
    value["protocol_sha256"] = expected
    return value


def create_run_manifest(
    path: str | Path,
    *,
    protocol_path: str | Path,
    code_paths: list[str | Path],
    input_files: Mapping[str, str | Path],
    role: str,
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(destination)
    protocol = verify_frozen_protocol(protocol_path)
    inputs = {name: {"path": str(file_path), "sha256": sha256_file(file_path)} for name, file_path in input_files.items()}
    manifest = {
        "schema_version": 1,
        "phase": "I",
        "role": role,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol["protocol_sha256"],
        "code_sha256": source_hashes(code_paths),
        "input_files": inputs,
        "configuration": dict(configuration),
        "configuration_sha256": hashlib.sha256(canonical_json_bytes(configuration)).hexdigest(),
        "environment": environment_record(),
        "git": git_record(),
        "test_set_accessed": False,
        "test_set_used": False,
        "historical_confirmation_payload_accessed": False,
        "historical_confirmation_payload_used": False,
        "historical_phase_g_or_h_evaluation_payload_accessed": False,
        "historical_phase_g_or_h_evaluation_payload_used": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        stream.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8"))
    return manifest
