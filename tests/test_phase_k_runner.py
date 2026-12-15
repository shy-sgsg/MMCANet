from __future__ import annotations

import csv
import io
import json

import pytest
from types import SimpleNamespace

import scripts.run_phase_k as phase_k_runner


def test_route_a_transformer_and_cascade_are_mapped_to_clean_joint_training():
    for method in ("K-A4", "K-A5"):
        assert phase_k_runner._data_mode_for_method(method) == ("clean", "clean", 1, 0.0)
        assert phase_k_runner._model_spec(method)[0] in {"swinir_joint", "dn_sr_cascade"}


def test_screen_csv_schema_accepts_base_and_csd_metric_rows():
    fields = phase_k_runner._screen_csv_fieldnames()
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    base_row = {name: 0 for name in fields}
    base_row["method_id"] = "K-A0"
    writer.writerow(base_row)
    csd_row = dict(base_row)
    csd_row.update({
        "method_id": "K-A2",
        "coarse_mae": 0.1,
        "coarse_rmse": 0.1,
        "proportion_mae": 0.1,
        "proportion_cross_entropy": 0.1,
        "valid_proportion_fraction": 0.9,
        "prediction_psnr_db": 20.0,
        "true_coarse_predicted_proportion_psnr_db": 21.0,
        "predicted_coarse_true_proportion_psnr_db": 19.0,
    })
    writer.writerow(csd_row)

    assert "coarse_mae" in fields
    assert "predicted_coarse_true_proportion_psnr_db" in fields
    assert len(list(csv.DictReader(io.StringIO(buffer.getvalue())))) == 2


def test_formal_a_uses_new_paired_seeds_distinct_from_initial_selection(monkeypatch, tmp_path):
    experiment_root = tmp_path / "experiment"
    runs_root = experiment_root / "runs"
    runs_root.mkdir(parents=True)
    decision_path = experiment_root / "initial_a_selection_decision.json"
    decision_path.write_text(json.dumps({"selected_csd_model": "K-A2"}), encoding="utf-8")
    monkeypatch.setattr(phase_k_runner, "EXPERIMENT_ROOT", experiment_root)
    monkeypatch.setattr(phase_k_runner, "RUNS_ROOT", runs_root)
    captured = []

    def capture_training_case(**kwargs):
        captured.append(kwargs)
        return {"status": "complete", "updates": kwargs["updates"]}

    monkeypatch.setattr(phase_k_runner, "_run_training_case", capture_training_case)
    phase_k_runner.train_formal_a(SimpleNamespace(resume=False))

    assert set(phase_k_runner.FORMAL_SEEDS).isdisjoint({phase_k_runner.INITIAL_SEED})
    assert {case["seed"] for case in captured} == set(phase_k_runner.FORMAL_SEEDS)
    assert len(captured) == 5 * len(phase_k_runner.FORMAL_SEEDS)
    assert all(case["resume"] is False for case in captured)


def test_initial_a_resume_only_targets_existing_runs(monkeypatch, tmp_path):
    experiment_root = tmp_path / "experiment"
    runs_root = experiment_root / "runs"
    runs_root.mkdir(parents=True)
    existing_run = runs_root / f"k_a0_s{phase_k_runner.INITIAL_SEED}"
    existing_run.mkdir()
    monkeypatch.setattr(phase_k_runner, "EXPERIMENT_ROOT", experiment_root)
    monkeypatch.setattr(phase_k_runner, "RUNS_ROOT", runs_root)
    captured = []

    def capture_training_case(**kwargs):
        captured.append(kwargs)
        return {"status": "paused", "step": 10000}

    monkeypatch.setattr(phase_k_runner, "_run_training_case", capture_training_case)
    phase_k_runner.train_initial_a(SimpleNamespace(resume=True))

    assert len(captured) == len(phase_k_runner.INITIAL_A_METHODS)
    assert captured[0]["method_id"] == "K-A0"
    assert captured[0]["resume"] is True
    assert all(case["resume"] is False for case in captured[1:])


def test_checkpoint_freeze_coverage_rejects_missing_and_duplicate_runs():
    required = {
        ("K-A1", 11, ""),
        ("K-B3", 11, ""),
        ("K-B3", 1, "rho_0p3"),
    }
    complete = [
        {"method_id": method, "seed": seed, "robustness_name": condition}
        for method, seed, condition in required
    ]
    phase_k_runner._validate_checkpoint_coverage(complete, required)

    try:
        phase_k_runner._validate_checkpoint_coverage(complete[:-1], required)
    except ValueError as exc:
        assert "缺少" in str(exc)
    else:
        raise AssertionError("freeze must reject incomplete model/seed/condition coverage")

    try:
        phase_k_runner._validate_checkpoint_coverage(complete + [complete[0]], required)
    except ValueError as exc:
        assert "重复" in str(exc)
    else:
        raise AssertionError("freeze must reject duplicate method/seed/condition entries")


def test_screen_rows_require_complete_group_sets_within_each_frozen_cohort():
    from scripts.phase_k_screen_validation import validate_screen_rows

    rows = []
    starts = {"screen_a": 720_000_000, "screen_b": 730_000_000, "screen_c": 740_000_000}
    for method in ("K-A1", "K-A2"):
        for cohort, start in starts.items():
            for offset in (0, 1):
                rows.append({
                    "method_id": method,
                    "seed": "11",
                    "cohort": cohort,
                    "group_id": str(start + offset),
                })
    expected = {("K-A1", 11), ("K-A2", 11)}
    validate_screen_rows(rows, expected, expected_groups_per_cohort=2)

    try:
        validate_screen_rows(rows[:-1], expected, expected_groups_per_cohort=2)
    except ValueError as exc:
        assert "样本数" in str(exc) or "样本集合" in str(exc)
    else:
        raise AssertionError("Screen must reject missing method/cohort samples")


def test_v5_training_and_guardrail_contract_is_frozen_before_training():
    protocol, digest = phase_k_runner._load_protocol()
    assert digest == phase_k_runner._file_hash(phase_k_runner.PROTOCOL_PATH)
    assert protocol["protocol_id"] == "phase-k-joint-restoration-v5"
    assert set(protocol["route_a"]["formal_seeds"]).isdisjoint(
        set(protocol["route_a"]["initial_screen"]["seeds"])
    )
    assert len(protocol["statistics"]["route_a_guardrails"]["comparisons"]) == 13
    assert protocol["statistics"]["route_a_guardrails"]["minimum_valid_groups"] == 50
    assert protocol["route_b"]["primary_methods"] == ["K-B1", "K-B3"]
    assert protocol["screen_access"]["test_set_accessed"] is False
    assert protocol["version_change_before_training"]["training_started"] is False
    assert protocol["resources"]["amp_scaler"]["init_scale"] == 4096.0
    assert protocol["resources"]["amp_scaler"]["growth_interval"] == 1_000_000
    assert protocol["resources"]["output_root"] == "experiments/phase_k_synthetic_20261211_v5"


def test_paired_metric_delta_matrix_requires_exact_pairing_and_uses_reference_denominator():
    rows = []
    for seed in (11, 12):
        for group in (100, 101):
            rows.append({
                "method_id": "K-A1", "seed": str(seed), "group_id": str(group),
                "cohort": "screen_a", "edge_amplitude_mae": "2.0",
            })
            rows.append({
                "method_id": "K-A2", "seed": str(seed), "group_id": str(group),
                "cohort": "screen_a", "edge_amplitude_mae": "1.5",
            })
    result = phase_k_runner._paired_metric_delta_matrix(
        rows, cohort="screen_a", baseline_method="K-A1", candidate_method="K-A2",
        metric="edge_amplitude_mae", transform="relative_reduction",
    )
    assert result.shape == (2, 2)
    assert (result == 0.25).all()

    try:
        phase_k_runner._paired_metric_delta_matrix(
            rows[:-1], cohort="screen_a", baseline_method="K-A1", candidate_method="K-A2",
            metric="edge_amplitude_mae", transform="relative_reduction",
        )
    except ValueError as exc:
        assert "配对样本缺失" in str(exc)
    else:
        raise AssertionError("screen analysis must reject a missing pair")


def test_runner_guardrails_execute_all_frozen_metrics():
    protocol, _ = phase_k_runner._load_protocol()
    policy = dict(protocol["statistics"]["route_a_guardrails"])
    policy["bootstrap_replicates"] = 200
    policy["minimum_valid_groups"] = 4
    policy["minimum_valid_fraction"] = 0.5
    rows = []
    metric_values = {
        "psnr_db": 20.0,
        "ssim": 0.8,
        "rmse": 0.1,
        "mae": 0.08,
        "mean_intensity_bias": 0.01,
        "flat_residual_noise_variance": 0.02,
        "flat_region_output_enl": 10.0,
        "edge_amplitude_mae": 0.2,
        "bright_pixel_mae": 0.12,
        "bright_peak_abs_error": 0.2,
        "bright_local_integral_signed_relative_error": -0.01,
        "false_bright_structure_rate": 0.03,
        "residual_high_frequency_energy": 0.001,
    }
    for seed in (11, 12, 13):
        for group in range(8):
            for method in ("K-A1", "K-A2"):
                rows.append({
                    "method_id": method,
                    "seed": str(seed),
                    "cohort": "screen_a",
                    "group_id": str(group),
                    **metric_values,
                })
    result = phase_k_runner._run_guardrail_suite(
        rows, cohort="screen_a", baseline_method="K-A1", candidate_method="K-A2",
        policy=policy, seed=500,
    )
    assert result["passes_all"] is True
    assert result["guardrail_count"] == 13


def test_training_writer_lock_rejects_a_second_writer(tmp_path):
    lock_path = tmp_path / "phase-k-training.lock"
    with phase_k_runner._single_training_writer_lock(lock_path):
        with pytest.raises(RuntimeError, match="另一个 Phase K 训练写入进程"):
            with phase_k_runner._single_training_writer_lock(lock_path):
                pass


def test_exploratory_queue_skips_only_a_recorded_failed_method(monkeypatch, tmp_path):
    experiment_root = tmp_path / "experiment"
    runs_root = experiment_root / "runs"
    failed_run = runs_root / f"k_b4_s{phase_k_runner.INITIAL_SEED}"
    failed_run.mkdir(parents=True)
    (failed_run / "failure.json").write_text(
        json.dumps({"status": "failed", "test_set_used": False, "screen_accessed": False}),
        encoding="utf-8",
    )
    monkeypatch.setattr(phase_k_runner, "EXPERIMENT_ROOT", experiment_root)
    monkeypatch.setattr(phase_k_runner, "RUNS_ROOT", runs_root)
    captured = []

    def capture_training_case(**kwargs):
        captured.append(kwargs["method_id"])
        return {"status": "complete", "updates": kwargs["updates"]}

    monkeypatch.setattr(phase_k_runner, "_run_training_case", capture_training_case)
    phase_k_runner.train_route_b_exploratory(
        SimpleNamespace(resume=True, skip_method=["K-B4"])
    )

    assert captured == ["K-B2", "K-B5"]
    summary = json.loads((experiment_root / "route_b_exploratory_runs.json").read_text())
    assert summary["K-B4"]["status"] == "failed"
    assert summary["K-B4"]["skipped_from_retry"] is True
