import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import count_parameters
from experiments.phase_i_structure_speckle_20261202_code.phase_i_training import make_model


def test_i4_capacity_matched_models_preserve_scale_two_output_contract():
    specifications = (
        ("edsr", 32, False, False, False),
        ("ssdc", 35, True, False, False),
        ("ssdc", 33, False, True, False),
        ("ssdc", 33, False, True, True),
    )
    outputs = []
    parameter_counts = []
    source = torch.full((1, 1, 64, 64), 0.25)
    with torch.inference_mode():
        for name, channels, multiscale, dual_branch, conditioned in specifications:
            model = make_model(
                name,
                conditioned=conditioned,
                channels=channels,
                blocks=8,
                multiscale=multiscale,
                dual_branch=dual_branch,
            ).eval()
            looks = torch.tensor([4.0]) if conditioned else None
            output = model(source, looks) if name == "ssdc" and conditioned else model(source)
            outputs.append(output)
            parameter_counts.append(count_parameters(model)["total"])
    reference_count = parameter_counts[0]
    assert all(abs(count - reference_count) / reference_count < 0.02 for count in parameter_counts)
    assert all(output.shape == (1, 1, 128, 128) and torch.isfinite(output).all() for output in outputs)


def test_i4_conditioned_ssdc_requires_observation_look_input():
    model = make_model("ssdc", conditioned=True, channels=33, blocks=8, multiscale=False, dual_branch=True).eval()
    with torch.inference_mode():
        try:
            model(torch.zeros(1, 1, 64, 64))
        except ValueError as error:
            assert "requires looks" in str(error)
        else:
            raise AssertionError("conditioned SSDC must reject missing looks")
