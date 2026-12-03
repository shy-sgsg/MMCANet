from __future__ import annotations

import importlib

import numpy as np
import pytest


try:
    qualification = importlib.import_module("scripts.phase_i6r_reference_qualification")
except ModuleNotFoundError:
    qualification = None


def test_statistical_references_are_arithmetic_means_in_linear_intensity():
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    values = np.arange(12, dtype=np.float32)[:, None, None] + 1
    valid = np.ones_like(values, dtype=bool)

    ref_a, ref_b, common = qualification.construct_references(
        values, valid, reference_a_indices=[1, 3, 5, 7, 9], reference_b_indices=[2, 4, 6, 8, 10]
    )

    assert ref_a.item() == 6.0
    assert ref_b.item() == 7.0
    assert common.item()


def test_statistical_references_require_common_valid_pixels():
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    values = np.ones((12, 2, 2), dtype=np.float32)
    valid = np.ones_like(values, dtype=bool)
    valid[4, 0, 0] = False
    valid[8, 1, 1] = False

    ref_a, ref_b, common = qualification.construct_references(
        values, valid, reference_a_indices=[1, 3, 5, 7, 9], reference_b_indices=[2, 4, 6, 8, 10]
    )

    assert not common[0, 0] and not common[1, 1]
    assert np.isnan(ref_a[0, 0]) and np.isnan(ref_b[0, 0])
    assert ref_a[0, 1] == ref_b[0, 1] == 1.0


def test_qualification_gate_reports_trend_failure_and_blocks_cpu_pilot():
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    base = np.linspace(0.05, 1.0, 64, dtype=np.float32).reshape(8, 8)
    values = np.stack([base * (1.0 + 0.1 * index) for index in range(12)])
    valid = np.ones_like(values, dtype=bool)
    dates = [f"2023-{index + 1:02d}-01T00:00:00Z" for index in range(12)]
    roles = ["input", "reference_A", "reference_B", "reference_A", "reference_B", "reference_A", "reference_B", "reference_A", "reference_B", "reference_A", "reference_B", "input"]

    result, *_ = qualification.qualify(values, valid, dates, roles)

    assert result["gates"]["temporal_trend"] is False
    assert result["gates"]["reference_ENL"] == "UNMEASURED_NO_INDEPENDENT_HOMOGENEOUS_ROI"
    assert result["cpu_pilot_allowed"] is False
    assert result["status"] == "NOT_QUALIFIED_FOR_CPU_PILOT"
    assert "spatial_speckle_residual_correlation" in result["unmeasured_diagnostics"]
    assert "bright_structure_peak_and_local_integral_error" in result["unmeasured_diagnostics"]


def test_reference_writer_hashes_outputs_and_refuses_overwrite(tmp_path):
    assert qualification is not None, "Phase I6-R qualification helper is missing"
    values = np.ones((4, 4), dtype=np.float32)
    common = np.ones((4, 4), dtype=bool)
    common[0, 0] = False
    stable = common.copy()
    profile = {
        "driver": "GTiff",
        "width": 4,
        "height": 4,
        "count": 1,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": qualification.Affine(0.0002, 0, 24, 0, -0.0002, -26),
        "nodata": float("nan"),
    }

    report = qualification.write_reference_artifacts(tmp_path, {"status": "TEST"}, values, values, common, stable, profile)

    assert report["generated_outputs"]["reference_A"]["sha256"]
    assert report["generated_outputs"]["reference_B"]["sha256"]
    assert report["generated_outputs"]["stable_mask"]["nodata"] == 255
    assert (tmp_path / "reference_qualification.json").is_file()
    import rasterio

    with rasterio.open(tmp_path / "stable_mask_A_B.tif") as dataset:
        assert dataset.read(1)[0, 0] == 255
    with pytest.raises(FileExistsError):
        qualification.write_reference_artifacts(tmp_path, {"status": "TEST"}, values, values, common, stable, profile)
