import torch
import sys
import types


def test_vendored_adapter_isolates_an_existing_basicsr_namespace(monkeypatch):
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_edsr

    namespace = types.ModuleType("basicsr")
    namespace.__path__ = ["/other/basicrs"]
    monkeypatch.setitem(sys.modules, "basicsr", namespace)
    model = build_edsr(scale=1, num_feat=8, num_blocks=1)
    assert model(torch.rand(1, 1, 8, 8)).shape == (1, 1, 8, 8)


def test_vendored_edsr_adapters_support_single_channel_x2_and_denoising():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_edsr

    x = torch.rand(2, 1, 32, 32)
    sr = build_edsr(scale=2, num_feat=8, num_blocks=2)
    denoiser = build_edsr(scale=1, num_feat=8, num_blocks=2)

    assert sr(x).shape == (2, 1, 64, 64)
    assert denoiser(x).shape == x.shape
    assert torch.isfinite(sr(x)).all()


def test_vendored_swinir_adapter_supports_single_channel_x2():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_swinir

    x = torch.rand(1, 1, 32, 32)
    model = build_swinir(
        scale=2,
        img_size=32,
        embed_dim=8,
        depths=(1,),
        num_heads=(2,),
        window_size=4,
    )
    output = model(x)

    assert output.shape == (1, 1, 64, 64)
    assert torch.isfinite(output).all()


def test_cascade_contracts_apply_denoise_and_sr_in_declared_order():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
        DenoiseThenSR,
        SRThenDenoise,
        build_edsr,
    )

    x = torch.rand(1, 1, 32, 32)
    denoise_then_sr = DenoiseThenSR(
        build_edsr(scale=1, num_feat=8, num_blocks=1),
        build_edsr(scale=2, num_feat=8, num_blocks=1),
    )
    sr_then_denoise = SRThenDenoise(
        build_edsr(scale=2, num_feat=8, num_blocks=1),
        build_edsr(scale=1, num_feat=8, num_blocks=1),
    )

    assert denoise_then_sr(x).shape == (1, 1, 64, 64)
    assert sr_then_denoise(x).shape == (1, 1, 64, 64)


def test_parameter_count_and_gradient_are_reportable():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import (
        build_edsr,
        parameter_counts,
    )

    model = build_edsr(scale=2, num_feat=8, num_blocks=1)
    total, trainable = parameter_counts(model)
    x = torch.rand(2, 1, 32, 32)
    model(x).mean().backward()

    assert total > 0
    assert trainable == total
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
