import numpy as np
import pytest
from pathlib import Path
import experiments.phase_f6_optical_informativeness as f6_module

from experiments.phase_f6_optical_informativeness import (
    SCREEN_ROLE,
    edge_correspondence,
    residual_diagnostics,
    select_visualization_groups,
    spearman_bootstrap,
    stable_quartiles,
    _f2_cloud_shadow_metadata_percentage,
)


def test_f6_uses_frozen_final_screen_evaluation_role():
    assert SCREEN_ROLE == "final_screen_evaluation"


def test_f6_uses_frozen_f2_cloud_shadow_metadata_field():
    assert _f2_cloud_shadow_metadata_percentage({"metadata_cloud_shadow_percentage": "7.5"}) == 7.5


def test_f6_rejects_input_manifest_with_different_hash_from_f5(tmp_path):
    manifest_path = tmp_path / "inputs.csv"
    manifest_path.write_text("sample_id,source_group_id\ns1,g1\n", encoding="utf-8")
    input_rows = [{"sample_id": "s1", "source_group_id": "g1"}]
    metric_rows = [
        {"condition": condition, "sample_id": "s1", "source_group_id": "g1"}
        for condition in ("M1", "M2_matched")
    ]
    validator = getattr(f6_module, "_validate_f5_input_binding", None)
    assert callable(validator), "F6必须提供F5输入绑定校验"
    with pytest.raises(ValueError, match="manifest SHA256"):
        validator({"输入清单SHA256": "0" * 64}, manifest_path, input_rows, metric_rows)


def test_f6_rejects_sample_ids_misaligned_with_same_source_groups(tmp_path):
    manifest_path = tmp_path / "inputs.csv"
    manifest_path.write_text("sample_id,source_group_id\ns1,g1\ns2,g2\n", encoding="utf-8")
    from experiments.phase_f6_optical_informativeness import sha256_file

    input_rows = [
        {"sample_id": "s1", "source_group_id": "g1"},
        {"sample_id": "s2", "source_group_id": "g2"},
    ]
    metric_rows = []
    for condition in ("M1", "M2_matched"):
        metric_rows.extend(
            [
                {"condition": condition, "sample_id": "s2", "source_group_id": "g1"},
                {"condition": condition, "sample_id": "s1", "source_group_id": "g2"},
            ]
        )
    manifest = {"输入清单SHA256": sha256_file(manifest_path)}
    validator = getattr(f6_module, "_validate_f5_input_binding", None)
    assert callable(validator), "F6必须提供F5输入绑定校验"
    with pytest.raises(ValueError, match="sample_id"):
        validator(manifest, manifest_path, input_rows, metric_rows)


def test_stable_quartiles_break_ties_by_source_group_id():
    groups = ["d", "c", "b", "a", "f", "e", "h", "g"]
    values = np.array([1, 1, 1, 1, 2, 2, 2, 2], dtype=np.float64)

    first = stable_quartiles(groups, values)
    second = stable_quartiles(list(reversed(groups)), values[::-1])

    assert first == second
    assert sorted(first.values()) == [1, 1, 2, 2, 3, 3, 4, 4]


def test_edge_correspondence_returns_one_for_identical_valid_edges():
    rng = np.random.default_rng(4)
    image = rng.uniform(0.0, 1.0, size=(32, 32)).astype(np.float32)
    rgb = np.stack((image, image, image), axis=0)
    sar = np.stack((image, image), axis=0)
    valid = np.ones((1, 32, 32), dtype=np.float32)

    correlation, support = edge_correspondence(rgb, valid, sar)

    assert correlation == 1.0
    assert support == (30 * 30) / (32 * 32)


def test_spearman_bootstrap_is_seeded_and_reports_rank_association():
    x = np.arange(12, dtype=np.float64)
    y = x**2

    first = spearman_bootstrap(x, y, iterations=2000, seed=9)
    second = spearman_bootstrap(x, y, iterations=2000, seed=9)

    assert first == second
    assert first["spearman_rho"] == 1.0
    assert first["有效组数"] == 12
    assert first["bootstrap_ci95_lower"] > 0.8


def test_residual_diagnostics_reports_frequency_and_matched_error_reduction():
    rng = np.random.default_rng(12)
    target = np.full((2, 32, 32), 0.5, dtype=np.float32)
    m1_prediction = np.full_like(target, 0.4)
    m2_prediction = np.full_like(target, 0.45)
    sar_lr = target.reshape(2, 16, 2, 16, 2).mean(axis=(2, 4), dtype=np.float32)
    optical = rng.uniform(0.1, 0.9, size=(3, 16, 16)).astype(np.float32)
    valid_hr = np.ones((1, 32, 32), dtype=np.float32)
    valid_lr = np.ones((1, 16, 16), dtype=np.float32)

    result = residual_diagnostics(
        target,
        m1_prediction,
        m2_prediction,
        sar_lr,
        optical,
        valid_hr,
        valid_lr,
    )

    assert result["M1残差绝对值均值"] == pytest.approx(0.1)
    assert result["M2相对M1的残差MAE比"] == pytest.approx(0.5, rel=1e-5)
    assert result["M1残差低频能量比例"] == pytest.approx(1.0)
    assert result["M1残差高频能量比例"] == pytest.approx(0.0, abs=1e-12)


def test_visualization_group_selection_always_includes_low_middle_high():
    rows = [
        {"source_group_id": f"roi{index}", "sample_id": f"sample{index}", "ΔPSNR_Matched-M1_dB": value}
        for index, value in enumerate([1, 1, 2, 3, 4, 5, 5])
    ]

    selected = select_visualization_groups(rows)

    assert [row["source_group_id"] for row in selected] == ["roi0", "roi3", "roi5"]
