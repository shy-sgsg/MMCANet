from experiments.phase_g_sar_jdsr_20261201.qualitative_figures import (
    measure_predictor_latency,
    select_diagnostic_examples,
)


def test_diagnostic_examples_use_first_group_per_scene_type_in_protocol_order():
    rows = [
        {"group_id": group_id, "role": "diagnostic", "scene_type": scene_type}
        for group_id, scene_type in (
            (576, "continuous_geometry"),
            (577, "multiscale_texture"),
            (578, "sparse_bright_points"),
            (579, "mixed_structures"),
            (580, "piecewise_regions"),
            (581, "continuous_geometry"),
        )
    ]
    rows.extend(
        [
            {"group_id": 640, "role": "screen", "scene_type": "piecewise_regions"},
            {"group_id": 510, "role": "train", "scene_type": "piecewise_regions"},
        ]
    )

    selected = select_diagnostic_examples(
        rows,
        (
            "piecewise_regions",
            "continuous_geometry",
            "multiscale_texture",
            "sparse_bright_points",
            "mixed_structures",
        ),
    )

    assert list(selected.items()) == [
        ("piecewise_regions", 580),
        ("continuous_geometry", 576),
        ("multiscale_texture", 577),
        ("sparse_bright_points", 578),
        ("mixed_structures", 579),
    ]


def test_diagnostic_example_selection_fails_when_a_scene_type_is_missing():
    rows = [{"group_id": 576, "role": "diagnostic", "scene_type": "continuous_geometry"}]

    try:
        select_diagnostic_examples(rows, ("piecewise_regions",))
    except ValueError as exc:
        assert "piecewise_regions" in str(exc)
    else:
        raise AssertionError("missing scene type must fail closed")


def test_latency_measurement_uses_frozen_warmups_and_repeats():
    calls = []

    def predictor(inputs):
        calls.append(1)
        return inputs[:, 0].numpy()

    import numpy as np
    import torch

    result = measure_predictor_latency(
        predictor,
        torch.zeros((1, 1, 32, 32), dtype=torch.float32),
        warmup_runs=2,
        measurement_runs=5,
    )

    assert len(calls) == 7
    assert result["warmup_runs"] == 2
    assert result["measurement_runs"] == 5
    assert result["median_ms"] > 0
    assert result["p95_ms"] >= result["median_ms"]
    assert np.isfinite(result["mean_ms"])
