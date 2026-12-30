from __future__ import annotations

import csv
import json

from scripts.phase_l_data import phase_l_group_ids
from scripts.phase_l_evaluation import evaluate_frozen_model
from scripts.phase_l_models import build_phase_l_conditioned_model
from scripts.phase_l_runner import build_phase_l_role_arrays
from scripts.phase_l_training import freeze_phase_l_checkpoint, train_phase_l_stage


def test_condition_vectors_train_freeze_and_evaluate_cpu_model(tmp_path):
    train_ids = phase_l_group_ids("train")[:2]
    development_ids = phase_l_group_ids("development")[:2]
    evaluation_ids = phase_l_group_ids("evaluation")[:2]
    train = build_phase_l_role_arrays(
        "train",
        group_ids=train_ids,
        reference_count=1,
        conditions={"looks": [1, 8], "psf_sigma": [0.5, 1.2]},
    )
    development = build_phase_l_role_arrays(
        "development",
        group_ids=development_ids,
        reference_count=1,
        conditions={"looks": [2, 4], "psf_sigma": [0.8, 1.0]},
    )
    assert train["condition_vectors"].shape == (2, 8)
    assert not (train["condition_vectors"][0] == train["condition_vectors"][1]).all()

    model = build_phase_l_conditioned_model("Direct-HR", features=4, blocks=1)
    run_dir = tmp_path / "conditioned-run"
    result = train_phase_l_stage(
        run_dir=run_dir,
        model=model,
        train_inputs=train["input_lr"],
        train_reference_bank=train["clean_hr"],
        selection_inputs=development["input_lr"],
        selection_targets=development["clean_hr"],
        seed=59,
        updates=2,
        batch_size=1,
        learning_rate=1e-3,
        scale_factor=2,
        target_strategy="single_reference",
        reference_count=1,
        training_target_role="clean_hr_target_conditioned",
        selection_target_role="clean_development_hr_conditioned",
        selection_every=1,
        checkpoint_every=1,
        log_every=1,
        device="cpu",
        use_amp=False,
        train_condition_vectors=train["condition_vectors"],
        selection_condition_vectors=development["condition_vectors"],
        input_fingerprint={
            "train_condition_sha256": train["array_sha256"]["condition_vectors"],
            "development_condition_sha256": development["array_sha256"]["condition_vectors"],
        },
    )
    assert result["status"] == "complete"
    freeze = freeze_phase_l_checkpoint(run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert config["condition_dim"] == 8
    assert manifest["input_fingerprint"]["train_condition_vectors_sha256"] == train["array_sha256"][
        "condition_vectors"
    ]

    evaluation = build_phase_l_role_arrays(
        "evaluation",
        group_ids=evaluation_ids,
        reference_count=1,
        conditions={"looks": [1, 8], "psf_sigma": [0.5, 1.2]},
    )
    runtime = evaluate_frozen_model(
        run_dir=run_dir,
        model=model,
        data=evaluation,
        output_dir=tmp_path / "conditioned-eval",
        method_id="CONDITIONED",
        seed=59,
        cohort="evaluation",
        batch_size=1,
        device="cpu",
    )
    assert runtime["checkpoint_freeze"] == freeze
    assert runtime["group_count"] == 2
    with (tmp_path / "conditioned-eval/per_group_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert [int(row["group_id"]) for row in rows] == list(evaluation_ids)
