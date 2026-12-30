from __future__ import annotations

import csv
import json

import pytest

from scripts.phase_l_data import phase_l_group_ids
import scripts.phase_l_evaluation as phase_l_evaluation
from scripts.phase_l_evaluation import evaluate_frozen_model, verify_frozen_run
from scripts.phase_l_models import build_phase_l_model
from scripts.phase_l_runner import build_phase_l_role_arrays, run_phase_l_l1_matrix


def test_evaluator_requires_frozen_run_and_writes_full_paired_metrics(tmp_path):
    train_id = phase_l_group_ids("train")[4]
    dev_id = phase_l_group_ids("development")[4]
    eval_ids = phase_l_group_ids("evaluation")[4:6]
    run_dir = tmp_path / "model-matrix"
    run_phase_l_l1_matrix(
        output_dir=run_dir,
        seed=43,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-A",),
        train_group_ids=(train_id,),
        development_group_ids=(dev_id,),
    )
    model = build_phase_l_model("Direct-HR", features=4, blocks=1)
    data = build_phase_l_role_arrays("evaluation", group_ids=eval_ids, reference_count=1)
    result = evaluate_frozen_model(
        run_dir=run_dir / "runs/l1_a_s43",
        model=model,
        data=data,
        output_dir=tmp_path / "evaluation",
        method_id="L1-A",
        seed=43,
        cohort="evaluation",
        batch_size=1,
        device="cpu",
    )

    assert result["group_count"] == 2
    assert result["convolution_macs"]["convolution_macs"] > 0
    assert result["test_set_accessed"] is False and result["test_set_used"] is False
    with (tmp_path / "evaluation/per_group_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert [int(row["group_id"]) for row in rows] == list(eval_ids)
    assert float(rows[0]["psnr_delta_db"]) == pytest.approx(
        float(rows[0]["model_psnr_db"]) - float(rows[0]["baseline_psnr_db"])
    )
    evaluation_manifest = json.loads(
        (tmp_path / "evaluation/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert evaluation_manifest["status"] == "complete"
    assert evaluation_manifest["data_role"] == "evaluation"
    assert evaluation_manifest["group_ids_sha256"] == result["group_ids_sha256"]
    assert len(evaluation_manifest["input_manifest_sha256"]) == 64
    assert len(evaluation_manifest["per_group_metrics_sha256"]) == 64


def test_evaluator_accepts_registered_development_l3_role(tmp_path, monkeypatch):
    dev_ids = phase_l_group_ids("development_l3")[:1]
    data = build_phase_l_role_arrays("development_l3", group_ids=dev_ids, reference_count=1)
    monkeypatch.setattr(phase_l_evaluation, "verify_frozen_run", lambda *_args, **_kwargs: {})

    result = evaluate_frozen_model(
        run_dir=tmp_path / "unused-run",
        model=build_phase_l_model("Direct-HR", features=4, blocks=1),
        data=data,
        output_dir=tmp_path / "development-l3-evaluation",
        method_id="L3-A",
        seed=1,
        cohort="development_l3",
        batch_size=1,
        device="cpu",
    )

    assert result["group_count"] == 1
    manifest = json.loads(
        (tmp_path / "development-l3-evaluation/evaluation_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["data_role"] == "development_l3"
    assert manifest["test_set_accessed"] is False and manifest["test_set_used"] is False


def test_frozen_run_detects_manifest_mutation(tmp_path):
    run_dir = tmp_path / "model-matrix"
    run_phase_l_l1_matrix(
        output_dir=run_dir,
        seed=47,
        updates_per_arm=2,
        batch_size=1,
        features=4,
        blocks=1,
        device="cpu",
        use_amp=False,
        arm_ids=("L1-A",),
        train_group_ids=(phase_l_group_ids("train")[5],),
        development_group_ids=(phase_l_group_ids("development")[5],),
    )
    model = build_phase_l_model("Direct-HR", features=4, blocks=1)
    run = run_dir / "runs/l1_a_s47"
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["post_freeze_mutation"] = True
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest.*变化"):
        verify_frozen_run(run, model)


def test_evaluator_rejects_train_role_before_creating_output(tmp_path):
    train_data = build_phase_l_role_arrays(
        "train", group_ids=(phase_l_group_ids("train")[8],), reference_count=1
    )
    output = tmp_path / "should-not-exist"

    with pytest.raises(ValueError, match="已登记的development、evaluation或stress"):
        evaluate_frozen_model(
            run_dir=tmp_path / "unused-run",
            model=build_phase_l_model("Direct-HR", features=4, blocks=1),
            data=train_data,
            output_dir=output,
            method_id="L1-A",
            seed=1,
            cohort="train",
            batch_size=1,
            device="cpu",
        )

    assert not output.exists()


def test_cuda_preflight_failure_does_not_leave_an_empty_evaluation_directory(tmp_path, monkeypatch):
    eval_data = build_phase_l_role_arrays(
        "evaluation", group_ids=(phase_l_group_ids("evaluation")[8],), reference_count=1
    )
    output = tmp_path / "cuda-unavailable"
    monkeypatch.setattr(phase_l_evaluation, "verify_frozen_run", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(phase_l_evaluation.torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA 不可见"):
        evaluate_frozen_model(
            run_dir=tmp_path / "unused-run",
            model=build_phase_l_model("Direct-HR", features=4, blocks=1),
            data=eval_data,
            output_dir=output,
            method_id="L1-A",
            seed=1,
            cohort="evaluation",
            batch_size=1,
            device="cuda",
        )

    assert not output.exists()
