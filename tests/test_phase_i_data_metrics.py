from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.phase_i_structure_speckle_20261202_code.phase_i_data import (
    PHASE_I_GROUP_RANGES,
    group_role,
    make_phase_i_sample,
    make_phase_i_scene,
    sample_gamma_noise,
)
from experiments.phase_i_structure_speckle_20261202_code.phase_i_metrics import _edge_diagnostics, evaluate_recovery
from experiments.phase_i_structure_speckle_20261202_code.phase_i_models import torch_forward_operator


def test_phase_i_roles_are_disjoint_and_complete():
    flattened = []
    for role, (start, stop) in PHASE_I_GROUP_RANGES.items():
        assert stop > start
        flattened.extend(range(start, stop))
        assert group_role(start) == role
        assert group_role(stop - 1) == role
    assert len(flattened) == len(set(flattened))
    assert group_role(9_999_999) is None


def test_new_scene_generation_is_reproducible_and_uses_fixed_domain():
    first = make_phase_i_scene(10_000_017, generator_mode="independent", size=128)
    second = make_phase_i_scene(10_000_017, generator_mode="independent", size=128)
    other = make_phase_i_scene(10_000_018, generator_mode="independent", size=128)
    assert np.array_equal(first["reference"], second["reference"])
    assert not np.array_equal(first["reference"], other["reference"])
    assert first["reference"].shape == (128, 128)
    assert np.isfinite(first["reference"]).all()
    assert float(first["reference"].min()) >= 0.0
    assert float(first["reference"].max()) <= 1.0
    assert first["scene_type"] != ""
    assert isinstance(first["bright_regions"], list)


def test_phase_i_sample_keeps_noise_on_lr_observation():
    sample = make_phase_i_sample(10_000_006, looks=4, noise_seed=123)
    assert sample["reference"].shape == (128, 128)
    assert sample["clean_lr"].shape == (64, 64)
    assert sample["speckle"].shape == (64, 64)
    assert np.allclose(sample["observation"], sample["clean_lr"] * sample["speckle"])
    assert np.isfinite(sample["observation"]).all()
    assert sample["reference_role"] == "train"


@pytest.mark.parametrize("looks", [1, 2, 4, 8])
def test_gamma_speckle_has_frozen_unit_mean_variance(looks: int):
    noise = sample_gamma_noise((200_000,), looks=looks, seed=987 + looks)
    assert abs(float(noise.mean()) - 1.0) < 0.012
    assert abs(float(noise.var()) - 1.0 / looks) < 0.012


def test_torch_forward_operator_matches_frozen_numpy_operator():
    from experiments.phase_g_sar_jdsr_20261201 import task_a_data

    rng = np.random.default_rng(19)
    source = rng.uniform(0.0, 1.0, size=(128, 128)).astype(np.float32)
    expected = task_a_data.area_downsample2(task_a_data.blur_reflect(source, task_a_data.gaussian_psf()))
    actual = torch_forward_operator(torch.from_numpy(source)[None, None])[0, 0].numpy()
    assert actual.shape == (64, 64)
    assert np.allclose(actual, expected, atol=2e-6, rtol=1e-6)


def test_recovery_metrics_include_structural_and_bright_diagnostics():
    yy, xx = np.mgrid[0:64, 0:64]
    reference = (0.2 + 0.2 * (xx > 32)).astype(np.float32)
    reference[20:24, 20:24] = 0.9
    metrics = evaluate_recovery(reference.copy(), reference, bright_regions=[{"x": 21.5, "y": 21.5, "sigma": 1.5, "amplitude": 0.7}])
    assert np.isinf(metrics["psnr_db"])
    assert metrics["rmse"] == pytest.approx(0.0)
    assert metrics["edge_position_error_px"] == pytest.approx(0.0)
    assert metrics["edge_width_abs_error_px"] == pytest.approx(0.0)
    assert metrics["bright_peak_abs_error"] == pytest.approx(0.0)
    assert metrics["high_frequency_structure_correlation"] == pytest.approx(1.0)
    assert metrics["residual_high_frequency_energy"] == pytest.approx(0.0, abs=1e-12)


def test_edge_position_metric_separates_location_from_edge_amplitude():
    yy, xx = np.mgrid[0:64, 0:64]
    reference = (0.1 + 0.8 * (xx >= 32)).astype(np.float32)
    same_edge_weaker = (0.2 + 0.2 * (xx >= 32)).astype(np.float32)
    shifted_edge_weaker = (0.2 + 0.2 * (xx >= 35)).astype(np.float32)

    same = _edge_diagnostics(same_edge_weaker, reference)
    shifted = _edge_diagnostics(shifted_edge_weaker, reference)

    assert same["edge_position_error_px"] == pytest.approx(0.0, abs=0.1)
    # The sampled Scharr edge support is two pixels wide, so a 3-pixel step
    # displacement produces a 2.5-pixel symmetric Chamfer distance.
    assert shifted["edge_position_error_px"] == pytest.approx(2.5, abs=0.2)
    assert same["edge_amplitude_mae"] > 0.0
