from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _screen_module():
    spec = importlib.util.spec_from_file_location("phase_jr6_screen_under_test", ROOT / "scripts/phase_jr6_screen.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _paired_rows():
    rows = []
    values = {
        101: {"M0": {11: 2.0, 12: 2.2, 13: 2.1}, "M1": {11: 1.0, 12: 1.1, 13: 1.2}},
        102: {"M0": {11: 4.0, 12: 4.1, 13: 3.9}, "M1": {11: 2.0, 12: 2.0, 13: 2.0}},
    }
    for group_id, variants in values.items():
        for variant, seeds in variants.items():
            for seed, value in seeds.items():
                rows.append({
                    "screen_role": "screen_same_generator",
                    "noise_condition": "independent",
                    "look": 4,
                    "group_id": group_id,
                    "model_id": variant,
                    "seed": seed,
                    "value": value,
                })
    return rows


def test_holm_bonferroni_preserves_input_order_and_monotonic_adjustment():
    assert _screen_module().holm_bonferroni([0.04, 0.001, 0.02]) == pytest.approx([0.04, 0.003, 0.04])


def test_paired_metric_summary_bootstraps_scene_groups_and_averages_seeds():
    summary = _screen_module().paired_metric_summary(
        _paired_rows(), metric_name="value", lower_is_better=True,
        bootstrap_replicates=200, bootstrap_seed=17,
    )

    assert summary["n_groups"] == 2
    assert summary["n_applicable_groups"] == 2
    assert summary["mean_m0"] == pytest.approx(3.05)
    assert summary["mean_m1"] == pytest.approx(1.55)
    assert summary["mean_delta_m1_minus_m0"] == pytest.approx(-1.5)
    assert summary["relative_improvement_percent"] == pytest.approx(100 * 1.5 / 3.05)
    assert summary["seed_mean_delta_m1_minus_m0"] == {"11": pytest.approx(-1.5), "12": pytest.approx(-1.6), "13": pytest.approx(-1.4)}
    assert summary["bootstrap_95_ci_delta_m1_minus_m0"][0] <= -1.5
    assert summary["bootstrap_95_ci_delta_m1_minus_m0"][1] >= -1.5


def test_paired_metric_summary_allows_only_jointly_inapplicable_bright_metrics():
    rows = _paired_rows()
    for row in rows:
        if row["group_id"] == 102:
            row["bright_region_count"] = 0
            row["bright_peak_abs_error"] = None
        else:
            row["bright_region_count"] = 1
            row["bright_peak_abs_error"] = row["value"]

    summarize = _screen_module().paired_metric_summary
    summary = summarize(
        rows, metric_name="bright_peak_abs_error", lower_is_better=True,
        bootstrap_replicates=100, bootstrap_seed=23,
    )
    assert summary["n_groups"] == 2
    assert summary["n_applicable_groups"] == 1
    assert summary["n_inapplicable_groups"] == 1

    mismatched = [dict(row) for row in rows]
    next(row for row in mismatched if row["group_id"] == 102 and row["model_id"] == "M1")["bright_peak_abs_error"] = 2.0
    with pytest.raises(ValueError, match="empty bright regions"):
        summarize(
            mismatched, metric_name="bright_peak_abs_error", lower_is_better=True,
            bootstrap_replicates=100, bootstrap_seed=23,
        )


def test_aggregate_bootstrap_stratifies_by_generator_role():
    module = _screen_module()
    rows = []
    for role, delta in (("screen_same_generator", 1.0), ("screen_second_generator", 9.0)):
        for group_id in range(8):
            for model_id, value in (("M0", 100.0), ("M1", 100.0 + delta)):
                rows.append({"screen_role": role, "noise_condition": "independent", "look": 4,
                             "group_id": group_id, "seed": 11, "model_id": model_id, "value": value})
    summary = module.paired_metric_summary(rows, metric_name="value", lower_is_better=False,
                                           bootstrap_replicates=200, bootstrap_seed=7)
    assert summary["bootstrap_strata"] == {"screen_same_generator": 8, "screen_second_generator": 8}
    assert summary["bootstrap_95_ci_delta_m1_minus_m0"] == pytest.approx([5.0, 5.0])


def test_primary_metric_cannot_be_missing_but_empty_bright_regions_may_be_inapplicable():
    module = _screen_module()
    rows = _paired_rows()
    for row in rows:
        row["edge_amplitude_mae"] = None
    with pytest.raises(ValueError, match="must be finite"):
        module.paired_metric_summary(rows, metric_name="edge_amplitude_mae", lower_is_better=True,
                                     bootstrap_replicates=100)

    for row in rows:
        if row["group_id"] == 101:
            row["bright_region_count"] = 1
            row["bright_peak_abs_error"] = row["value"]
        else:
            row["bright_region_count"] = 0
            row["bright_peak_abs_error"] = None
    summary = module.paired_metric_summary(rows, metric_name="bright_peak_abs_error", lower_is_better=True,
                                           bootstrap_replicates=100)
    assert summary["n_applicable_groups"] == 1
    assert summary["n_inapplicable_groups"] == 1


def test_evaluate_screen_resolves_relative_output_root_before_checkpoint_manifest(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    screen = _screen_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(screen, "ROOT", tmp_path)
    monkeypatch.setattr(screen, "__file__", str(tmp_path / "scripts/phase_jr6_screen.py"))
    monkeypatch.setattr(screen, "SCREEN_PROTOCOL_PATH", tmp_path / "protocols/screen.json")
    monkeypatch.setattr(screen, "SCREEN_AMENDMENT_PATH", tmp_path / "protocols/amendment.json")
    monkeypatch.setattr(screen, "TRAIN_PROTOCOL_PATH", tmp_path / "protocols/train.json")
    monkeypatch.setattr(screen, "_sha256_file", lambda path: "a" * 64)
    monkeypatch.setattr(screen, "_load_screen_protocol", lambda: (
        {"protocol_id": "test-screen",
         "outputs": {"directory": "screen_evaluation_v1"},
         "data_access": {"screen_roles": ["screen_same_generator", "screen_second_generator"]}},
        {"protocol_id": "test-amendment", "amendment": {"evaluation_batch_size": 32}},
    ))
    monkeypatch.setattr(screen, "load_jr6_protocol", lambda: {"protocol_id": "test-training", "training": {}})

    def complete_matrix(output_root, protocol):
        matrix = {}
        for variant in ("M0", "M1"):
            for seed in (11, 12, 13):
                path = Path(output_root) / "runs_v1r2" / f"{variant}_{seed}" / "best.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"checkpoint")
                matrix[(variant, seed)] = path
        return matrix

    class StopAfterPreflight(RuntimeError):
        pass

    def stop_before_payload(*args, **kwargs):
        raise StopAfterPreflight("已通过 checkpoint 清单，停止于 payload 前")

    monkeypatch.setattr(screen, "require_complete_training_matrix", complete_matrix)
    monkeypatch.setattr(screen, "verify_data_manifest", stop_before_payload)

    with pytest.raises(StopAfterPreflight, match="已通过 checkpoint 清单"):
        screen.evaluate_screen(output_root=Path("output"), device="cpu")

    manifest = json.loads((tmp_path / "output/screen_evaluation_v1/jr6_screen_manifest.json").read_text())
    assert manifest["status"] == "FAILED"
    assert all(Path(row["path"]).is_absolute() is False for row in manifest["checkpoints"])
