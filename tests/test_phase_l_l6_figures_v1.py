import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.phase_l_l6_figures_v1 import FORMAL_METHODS, SEEDS, generate_l6_figures


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _legacy_run_name(method: str, seed: int) -> str:
    prefix = {"edsr_clean_m1": "l1_c", "edsr_noisy_m1": "l1_d",
              "dnsr_clean_m1": "l1_e", "dnsr_noisy_m1": "l1_f"}.get(method, method)
    return f"{prefix}_s{seed}"


def _fixture_run(root: Path) -> Path:
    run = root / "l6_run"
    evaluation = run / "evaluation_l6_once"
    evaluation.mkdir(parents=True)
    per_group = []
    baseline = []
    costs = []
    strata = [f"stratum_{i:02d}" for i in range(18)]
    for method_index, method in enumerate(FORMAL_METHODS):
        for seed in SEEDS:
            per_group.append({"method_id": method, "seed": seed, "cohort": "evaluation",
                              "group_id": 1, "stratum_id": "nominal",
                              "psnr_db": 25 + method_index / 10, "ssim": 0.7})
            for index, stratum in enumerate(strata):
                per_group.append({"method_id": method, "seed": seed, "cohort": "stress",
                                  "group_id": 100 + index, "stratum_id": stratum,
                                  "psnr_db": 24 + method_index / 10 - index / 100, "ssim": 0.6})
        costs.append({"method_id": method, "seed": SEEDS[0], "cohort": "evaluation",
                      "inference_latency_ms_per_group": 2 + method_index})
    for method in ("bicubic", "lee_bicubic"):
        for cohort in ("evaluation", "stress"):
            baseline.append({"method_id": method, "seed": 0, "cohort": cohort,
                             "group_id": 1, "stratum_id": "nominal", "psnr_db": 24.0, "ssim": 0.5})
        costs.append({"method_id": method, "seed": 0, "cohort": "evaluation",
                      "inference_latency_ms_per_group": 1.0})
    _write_csv(evaluation / "per_group_metrics.csv", per_group)
    _write_csv(evaluation / "baseline_per_group_metrics.csv", baseline)
    _write_csv(evaluation / "runtime_and_cost.csv", costs)

    scene_types = np.asarray([
        "uniform_background", "continuous_texture", "multilevel_steps", "thin_lines",
        "geometric_shapes", "sparse_bright_points", "texture_bright_mixture",
        "multiscale_nonstationary",
    ])
    clean = np.full((8, 1, 128, 128), 0.3, dtype=np.float32)
    clean[5, 0, 64, 64] = 0.9
    clean[2, 0, :, 64:] = 0.7
    arrays = {
        "group_ids": np.arange(8, dtype=np.int64),
        "scene_types": scene_types,
        "input_lr": np.full((8, 1, 64, 64), 0.3, dtype=np.float32),
        "clean_hr": clean,
    }
    for method_index, method in enumerate(FORMAL_METHODS):
        for seed in SEEDS:
            arrays[f"{method}_s{seed}"] = clean.copy() + np.float32(method_index / 100)
    qual_path = evaluation / "qualitative_predictions.npz"
    np.savez_compressed(qual_path, **arrays)
    _write_json(evaluation / "qualitative_manifest.json", {
        "npz_sha256": _sha(qual_path), "test_set_accessed": False, "test_set_used": False,
    })
    _write_json(evaluation / "evaluation_summary.json", {
        "status": "evaluation_complete", "test_set_accessed": False, "test_set_used": False,
        "per_group_metrics_sha256": _sha(evaluation / "per_group_metrics.csv"),
        "baseline_per_group_metrics_sha256": _sha(evaluation / "baseline_per_group_metrics.csv"),
        "runtime_and_cost_sha256": _sha(evaluation / "runtime_and_cost.csv"),
    })
    _write_json(evaluation / "analysis_report.json", {
        "status": "complete", "selected_same_supervision_stress_baseline": "edsr_noisy_m1",
        "sealed_flags": {"test_set_accessed": False},
    })
    runs = run / "runs"
    for method in FORMAL_METHODS:
        for seed in SEEDS:
            run_dir = runs / _legacy_run_name(method, seed)
            run_dir.mkdir(parents=True)
            (run_dir / "selection_log.csv").write_text(
                "update,selection_psnr_db,selection_target_role\n500,25.0,clean_development_hr\n"
                "20000,26.0,clean_development_hr\n", encoding="utf-8"
            )
    return run


def test_l6_figures_generate_from_hash_bound_results_and_fixed_qualitative_samples(tmp_path):
    run = _fixture_run(tmp_path)

    manifest = generate_l6_figures(run)

    output = run / "evaluation_l6_once/figures_l6_v1"
    assert manifest["test_set_accessed"] is False
    assert manifest["test_set_used"] is False
    assert manifest["qualitative_group_ids"] == list(range(8))
    assert len(manifest["outputs"]) == 14
    assert (output / "l6_training_convergence.png").is_file()
    assert (output / "l6_qualitative_error_maps.pdf").is_file()


def test_l6_figures_fail_closed_on_test_access_flag(tmp_path):
    run = _fixture_run(tmp_path)
    evaluation = run / "evaluation_l6_once"
    analysis = json.loads((evaluation / "analysis_report.json").read_text(encoding="utf-8"))
    analysis["sealed_flags"]["test_set_accessed"] = True
    _write_json(evaluation / "analysis_report.json", analysis)

    try:
        generate_l6_figures(run)
    except ValueError as error:
        assert "test访问标记异常" in str(error)
    else:
        raise AssertionError("测试像元访问标记异常时应拒绝生成图件")
    assert not (evaluation / "figures_l6_v1").exists()
