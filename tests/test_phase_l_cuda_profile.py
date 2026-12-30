from __future__ import annotations

import pytest
import torch

import scripts.phase_l_cuda_profile as cuda_profile


@pytest.mark.parametrize(
    ("name", "expected_shape"),
    [
        ("Direct-HR", (1, 1, 128, 128)),
        ("EDSR-Joint", (1, 1, 128, 128)),
        ("DN→SR-stage1", (1, 1, 64, 64)),
        ("DN→SR-stage2", (1, 1, 128, 128)),
    ],
)
def test_cuda_profile_models_match_real_training_stage_shapes(name, expected_shape):
    model = cuda_profile._model_for_trial(name, features=4, blocks=1).eval()
    inputs = torch.rand((1, 1, 64, 64))
    with torch.inference_mode():
        prediction = cuda_profile._prediction(model, inputs)
    assert tuple(prediction.shape) == expected_shape


def test_cuda_profile_trial_shapes_match_l1_models():
    trials = {name: (inputs, targets) for name, _, inputs, targets in cuda_profile._TRIALS}
    assert trials == {
        "Direct-HR": ((1, 64, 64), (1, 128, 128)),
        "EDSR-Joint": ((1, 64, 64), (1, 128, 128)),
        "DN→SR-stage1": ((1, 64, 64), (1, 64, 64)),
        "DN→SR-stage2": ((1, 64, 64), (1, 128, 128)),
    }


def test_cuda_profile_ignores_only_recognized_desktop_graphics_processes():
    rows = [
        "47184, /usr/bin/nautilus, 47",
        "516889, /usr/bin/resources, 30",
        "2048318, /home/shy/anaconda3/envs/AISAR/bin/python, 1366",
    ]

    result = cuda_profile._classify_compute_process_rows(rows, current_pid=99999)

    assert result["desktop_graphics_process_rows"] == rows[:2]
    assert result["foreign_compute_process_rows"] == rows[2:]


def test_cuda_profile_keeps_unknown_processes_blocking_and_ignores_self():
    rows = [
        "123, /usr/bin/phase_l_runner, 800",
        "99999, /usr/bin/python, 64",
    ]

    result = cuda_profile._classify_compute_process_rows(rows, current_pid=99999)

    assert result["desktop_graphics_process_rows"] == []
    assert result["foreign_compute_process_rows"] == rows[:1]


def test_cuda_profile_rejects_malformed_compute_process_rows():
    with pytest.raises(RuntimeError, match="无法识别"):
        cuda_profile._classify_compute_process_rows(["unknown row"], current_pid=1)


def test_cuda_preflight_reports_desktop_graphics_processes_without_blocking(monkeypatch):
    def fake_nvidia_smi_rows(query):
        if query.startswith("--query-compute-apps="):
            return [
                "47184, /usr/bin/nautilus, 47",
                "516889, /usr/bin/resources, 30",
            ]
        if query.startswith("--query-gpu="):
            return ["NVIDIA GeForce RTX 3050 Laptop GPU, 32, 4096, 2048, 2048"]
        raise AssertionError(f"意外 nvidia-smi 查询：{query}")

    monkeypatch.setattr(cuda_profile, "_nvidia_smi_rows", fake_nvidia_smi_rows)
    monkeypatch.setattr(cuda_profile.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_profile.torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(cuda_profile.torch.cuda, "mem_get_info", lambda index: (2048, 4096))
    monkeypatch.setattr(cuda_profile.torch.cuda, "get_device_name", lambda index: "RTX 3050")

    result = cuda_profile._preflight_gpu()

    assert result["foreign_compute_process_count"] == 0
    assert result["desktop_graphics_process_rows_ignored"] == [
        "47184, /usr/bin/nautilus, 47",
        "516889, /usr/bin/resources, 30",
    ]
    assert result["torch_device_free_memory_bytes_before"] == 2048
    assert result["contention_detected"] is False


def _patch_cuda_preflight(monkeypatch, process_rows):
    def fake_nvidia_smi_rows(query):
        if query.startswith("--query-compute-apps="):
            return process_rows
        if query.startswith("--query-gpu="):
            return ["NVIDIA GeForce RTX 3050 Laptop GPU, 80, 4096, 3295, 801"]
        raise AssertionError(f"意外 nvidia-smi 查询：{query}")

    monkeypatch.setattr(cuda_profile, "_nvidia_smi_rows", fake_nvidia_smi_rows)
    monkeypatch.setattr(cuda_profile.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cuda_profile.torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr(cuda_profile.torch.cuda, "mem_get_info", lambda index: (3295, 4096))
    monkeypatch.setattr(cuda_profile.torch.cuda, "get_device_name", lambda index: "RTX 3050")


def test_cuda_preflight_rejects_foreign_compute_by_default(monkeypatch):
    _patch_cuda_preflight(
        monkeypatch,
        ["26469, /home/shy/anaconda3/envs/AISAR/bin/python, 232"],
    )

    with pytest.raises(RuntimeError, match="未授权计算进程"):
        cuda_profile._preflight_gpu()


def test_cuda_preflight_allows_only_explicit_verified_process(monkeypatch):
    row = "26469, /home/shy/anaconda3/envs/AISAR/bin/python, 232"
    _patch_cuda_preflight(monkeypatch, [row])
    monkeypatch.setattr(
        cuda_profile,
        "_process_command",
        lambda pid: "/home/shy/anaconda3/envs/AISAR/bin/python -u scripts/score_d2a_r10.py",
    )

    result = cuda_profile._preflight_gpu(allow_foreign_pids=(26469,))

    assert result["foreign_compute_process_count"] == 1
    assert result["contention_detected"] is True
    assert result["allowed_foreign_compute_processes"] == [
        {"nvidia_smi_row": row, "command": "/home/shy/anaconda3/envs/AISAR/bin/python -u scripts/score_d2a_r10.py"}
    ]


def test_cuda_preflight_does_not_allow_pid_reuse_for_another_command(monkeypatch):
    _patch_cuda_preflight(
        monkeypatch,
        ["26469, /home/shy/anaconda3/envs/AISAR/bin/python, 232"],
    )
    monkeypatch.setattr(cuda_profile, "_process_command", lambda pid: "python unrelated.py")

    with pytest.raises(RuntimeError, match="未授权计算进程"):
        cuda_profile._preflight_gpu(allow_foreign_pids=(26469,))


def test_cuda_profile_rejects_existing_output_before_gpu_preflight(tmp_path, monkeypatch):
    output = tmp_path / "existing"
    output.mkdir()

    def should_not_preflight():
        raise AssertionError("目录冲突必须先于 CUDA 预检")

    monkeypatch.setattr(cuda_profile, "_preflight_gpu", should_not_preflight)
    with pytest.raises(FileExistsError):
        cuda_profile.run_cuda_profile(output_dir=output)
