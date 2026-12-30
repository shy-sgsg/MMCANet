from __future__ import annotations

import csv
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.phase_l_metrics import evaluate_edge_metrics
from scripts.phase_l_phase_k_audit import paired_group_bootstrap, sha256_file
from scripts.phase_l_screen_writer import PhaseLScreenWriter


class _VirtualRestorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, kernel_size=3, padding=1)

    def forward(self, values):
        return torch.sigmoid(self.conv(values))


def _psnr(prediction: np.ndarray, reference: np.ndarray) -> float:
    mse = float(np.mean((prediction - reference) ** 2, dtype=np.float64))
    return 10.0 * math.log10(1.0 / max(mse, 1e-12))


def test_virtual_training_freeze_inference_metrics_statistics_and_plot(tmp_path):
    torch.manual_seed(13)
    np.random.seed(13)
    yy, xx = np.mgrid[:16, :16].astype(np.float32)
    references = np.stack(
        [
            np.where(xx < 8, 0.15, 0.75),
            0.2 + 0.6 * xx / 15.0,
            np.where((xx // 4 + yy // 4) % 2 == 0, 0.25, 0.65),
        ]
    ).astype(np.float32)
    noise = np.random.normal(0.0, 0.04, size=references.shape).astype(np.float32)
    inputs = np.clip(references + noise, 0.0, 1.0)
    targets = torch.from_numpy(references[:, None])
    observations = torch.from_numpy(inputs[:, None])

    model = _VirtualRestorer().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(observations)
        loss = F.mse_loss(prediction, targets)
        loss.backward()
        optimizer.step()

    checkpoint = tmp_path / "best.pt"
    torch.save(model.state_dict(), checkpoint)
    checkpoint_sha = sha256_file(checkpoint)
    manifest = {
        "status": "complete",
        "updates": 4,
        "checkpoint_sha256": checkpoint_sha,
        "test_set_accessed": False,
        "test_set_used": False,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    freeze = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": checkpoint_sha,
        "manifest_sha256": sha256_file(manifest_path),
        "test_set_accessed": False,
        "test_set_used": False,
    }
    freeze_path = tmp_path / "checkpoint_freeze.json"
    freeze_path.write_text(json.dumps(freeze, sort_keys=True), encoding="utf-8")

    assert sha256_file(checkpoint) == freeze["checkpoint_sha256"]
    assert sha256_file(manifest_path) == freeze["manifest_sha256"]
    inference_model = _VirtualRestorer().cpu()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    inference_model.load_state_dict(state, strict=True)
    inference_model.eval()
    with torch.inference_mode():
        predictions = inference_model(observations).cpu().numpy()[:, 0]

    fieldnames = (
        "method_id",
        "seed",
        "cohort",
        "group_id",
        "model_psnr_db",
        "baseline_psnr_db",
        "psnr_delta_db",
        "edge_status",
        "edge_position_error_px",
        "edge_amplitude_mae",
        "edge_width_abs_error_px",
        "edge_direction_alignment",
        "edge_missing_fraction",
        "spurious_edge_fraction",
    )
    expected = {("VIRTUAL", 13, "development", 900_001 + index) for index in range(3)}
    result_path = tmp_path / "per_group.csv"
    writer = PhaseLScreenWriter(result_path, fieldnames, expected)
    rows = []
    deltas = []
    for index, prediction in enumerate(predictions):
        reference = references[index]
        metrics = evaluate_edge_metrics(prediction, reference)
        model_psnr = _psnr(prediction, reference)
        baseline_psnr = _psnr(inputs[index], reference)
        delta = model_psnr - baseline_psnr
        deltas.append(delta)
        rows.append(
            {
                "method_id": "VIRTUAL",
                "seed": 13,
                "cohort": "development",
                "group_id": 900_001 + index,
                "model_psnr_db": model_psnr,
                "baseline_psnr_db": baseline_psnr,
                "psnr_delta_db": delta,
                **metrics,
            }
        )
    writer.append_batch(rows[:1])
    writer.append_batch(rows[1:])
    assert writer.finalize() == 3

    with result_path.open(newline="", encoding="utf-8") as stream:
        saved_rows = list(csv.DictReader(stream))
    assert len(saved_rows) == 3
    assert len({row["group_id"] for row in saved_rows}) == 3

    statistics = paired_group_bootstrap(
        np.asarray([deltas], dtype=np.float64),
        n_boot=100,
        seed=19,
        alpha=0.05,
    )
    stats_path = tmp_path / "statistics.json"
    stats_path.write_text(
        json.dumps(statistics, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(4, 3))
    axis.plot(
        [int(row["group_id"]) for row in saved_rows],
        [float(row["model_psnr_db"]) for row in saved_rows],
        marker="o",
        label="Virtual model",
    )
    axis.set_xlabel("Group ID")
    axis.set_ylabel("PSNR (dB)")
    axis.legend()
    figure.tight_layout()
    figure_path = tmp_path / "virtual_pipeline.png"
    figure.savefig(figure_path, dpi=100)
    plt.close(figure)

    assert json.loads(stats_path.read_text(encoding="utf-8"))["bootstrap_replicates"] == 100.0
    assert statistics["lower"] <= statistics["upper"]
    assert figure_path.is_file() and figure_path.stat().st_size > 0
    assert manifest["test_set_accessed"] is False and manifest["test_set_used"] is False
    assert freeze["test_set_accessed"] is False and freeze["test_set_used"] is False
