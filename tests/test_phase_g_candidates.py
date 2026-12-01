import torch


def test_m2_m3_have_matching_capacity_x2_contract_and_finite_gradients():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_m2_single_path, build_m3_multiscale
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import parameter_counts

    m2 = build_m2_single_path(num_feat=24, num_blocks=8)
    m3 = build_m3_multiscale(num_feat=24, num_blocks=7)
    m2_params, m2_trainable = parameter_counts(m2)
    m3_params, m3_trainable = parameter_counts(m3)
    image = torch.rand(2, 1, 32, 32)
    m2_output = m2(image)
    m3_output = m3(image)
    (m2_output.mean() + m3_output.mean()).backward()

    assert m2_params == m2_trainable
    assert m3_params == m3_trainable
    assert abs(m2_params - m3_params) / max(m2_params, m3_params) < 0.01
    assert m2_output.shape == m3_output.shape == (2, 1, 64, 64)
    assert torch.isfinite(m2_output).all() and torch.isfinite(m3_output).all()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in m2.parameters())
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in m3.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in m2.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in m3.parameters())


def test_multiscale_model_supports_dynamic_even_spatial_dimensions():
    from experiments.phase_g_sar_jdsr_20261201.task_a_models import build_m3_multiscale

    model = build_m3_multiscale(num_feat=8, num_blocks=1)
    image = torch.rand(1, 1, 18, 22)
    assert model(image).shape == (1, 1, 36, 44)


def test_candidate_runner_imports():
    from experiments.phase_g_sar_jdsr_20261201 import run_candidates

    assert callable(run_candidates.run)
