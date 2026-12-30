from __future__ import annotations

import csv
import json

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_l4_analysis_v3 import analyze_phase_l_l4_v3
from scripts.phase_l_l4_screen_v3 import FACTOR_LEVELS, INPUT_FACTORS, REFERENCE_FACTORS


def _write_rows(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_l4_v3_analysis_selects_paired_input_and_target_factors(tmp_path):
    matrix = tmp_path / "matrix"
    data_dir = matrix / "development_factor_screen"
    data_dir.mkdir(parents=True)
    group_ids = phase_l_group_ids("development_l4")[:2]
    metric_fields = [
        "mode", "factor", "factor_level", "group_id", "psnr_db", "ssim", "radiometric_bias",
        "bright_integral_relative_error", "edge_amplitude_mae", "rmse", "mae",
        "homogeneous_residual_std",
    ]
    metric_rows = []
    for factor, levels in FACTOR_LEVELS.items():
        factor_levels = levels if factor in INPUT_FACTORS else ("training_range",)
        for level in factor_levels:
            for mode in ("fixed", "random", "conditioned", "rrns"):
                for group_id in group_ids:
                    psnr = 30.0 + (0.02 if mode == "rrns" else 0.0)
                    if factor == "looks" and float(level) == 1.0 and mode == "fixed":
                        psnr -= 0.75
                    if factor == "shift_px" and mode == "random":
                        psnr -= 1.0
                    metric_rows.append({
                        "mode": mode,
                        "factor": factor,
                        "factor_level": level,
                        "group_id": group_id,
                        "psnr_db": psnr,
                        "ssim": 0.9 - max(0.0, 30.0 - psnr) * 0.02,
                        "radiometric_bias": 0.0 if mode == "fixed" else 0.001,
                        "bright_integral_relative_error": 0.01,
                        "edge_amplitude_mae": 0.01,
                        "rmse": 0.03,
                        "mae": 0.02,
                        "homogeneous_residual_std": 0.01,
                    })
    metric_path = data_dir / "per_group_metrics.csv"
    _write_rows(metric_path, metric_fields, metric_rows)

    target_fields = [
        "factor", "factor_level", "group_id", "equal_mean_bias", "equal_mean_mae", "equal_mean_rmse",
        "between_reference_variance", "rrns_target_bias", "rrns_target_mae", "rrns_target_rmse",
        "rrns_masked_fraction", "test_set_accessed", "test_set_used",
    ]
    target_rows = []
    for factor in REFERENCE_FACTORS:
        for level in FACTOR_LEVELS[factor]:
            for group_id in group_ids:
                target_rows.append({
                    "factor": factor,
                    "factor_level": level,
                    "group_id": group_id,
                    "equal_mean_bias": float(level) * 0.01,
                    "equal_mean_mae": 0.1 + float(level) * 0.1,
                    "equal_mean_rmse": 0.1 + float(level) * 0.1,
                    "between_reference_variance": 0.02 + float(level) * 0.01,
                    "rrns_target_bias": float(level) * 0.02,
                    "rrns_target_mae": 0.12 + float(level) * 0.08,
                    "rrns_target_rmse": 0.12 + float(level) * 0.08,
                    "rrns_masked_fraction": 0.05,
                    "test_set_accessed": False,
                    "test_set_used": False,
                })
    target_path = data_dir / "reference_target_diagnostics.csv"
    _write_rows(target_path, target_fields, target_rows)

    from scripts.phase_l_l4_analysis_v3 import _sha256
    from pathlib import Path

    protocol_path = Path(__file__).resolve().parents[1] / "protocols/phase_l/phase_l_l4_screen_v3.json"
    status = {
        "status": "development_screen_complete_combination_unselected",
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    results = {
        "protocol_sha256": _sha256(protocol_path),
        "development_per_group_metrics_sha256": _sha256(metric_path),
        "reference_target_diagnostics_sha256": _sha256(target_path),
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    dataset = {
        "selection_development_l4_nominal": {"group_ids": list(group_ids)},
        "test_set_accessed": False,
        "test_set_used": False,
        "evaluation_l4_accessed": False,
        "l6_evaluation_accessed": False,
        "stress_accessed": False,
    }
    (matrix / "matrix_status.json").write_text(json.dumps(status), encoding="utf-8")
    (matrix / "matrix_results.json").write_text(json.dumps(results), encoding="utf-8")
    (matrix / "dataset_manifest.json").write_text(json.dumps(dataset), encoding="utf-8")

    output = tmp_path / "analysis"
    decision = analyze_phase_l_l4_v3(matrix_dir=matrix, output_dir=output)
    assert [item["factor"] for item in decision["selected_factors"]] == ["shift_px", "looks"]
    assert decision["selected_factors"][0]["level"] == 1.0
    assert decision["selected_factors"][1]["level"] == 1
    assert decision["test_set_accessed"] is False
    assert decision["evaluation_l4_accessed"] is False
    assert (output / "l4_input_degradation_response.png").is_file()
    assert (output / "l4_reference_target_contamination.pdf").is_file()
