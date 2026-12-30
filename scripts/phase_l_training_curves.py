"""绘制 Phase L L1 完整开发矩阵的 checkpoint 选择曲线。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


FONT_FAMILY = "WenQuanYi Zen Hei"
FONT_PATH = Path(font_manager.findfont(FONT_FAMILY, fallback_to_default=False))
ARM_LABELS = {
    "L1-A": "Direct-HR／clean",
    "L1-B": "Direct-HR／noisy",
    "L1-C": "EDSR-Joint／clean",
    "L1-D": "EDSR-Joint／noisy",
    "L1-E": "DN→SR／clean",
    "L1-F": "DN→SR／noisy",
}
ARM_EXPECTED = {
    "L1-A": ("Direct-HR", "clean"),
    "L1-B": ("Direct-HR", "noisy"),
    "L1-C": ("EDSR-Joint", "clean"),
    "L1-D": ("EDSR-Joint", "noisy"),
    "L1-E": ("DN→SR", "clean"),
    "L1-F": ("DN→SR", "noisy"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"预期 JSON 对象：{path}")
    return value


def _read_selection(path: Path, *, offset: int) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["update", "selection_psnr_db", "selection_target_role"]:
            raise ValueError(f"Selection CSV 表头不匹配：{path}")
        for row in reader:
            if row["selection_target_role"] != "clean_development_hr":
                raise ValueError(f"Selection 目标角色不是 clean development HR：{path}")
            step = int(row["update"])
            psnr = float(row["selection_psnr_db"])
            if step < 1 or not math.isfinite(psnr):
                raise ValueError(f"Selection 曲线包含非法数值：{path}")
            rows.append((offset + step, psnr))
    if not rows or any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Selection 曲线为空或步序非递增：{path}")
    return rows


def _stage_inputs(run_dir: Path, architecture: str) -> tuple[Path, int, list[Path]]:
    if architecture == "DN→SR":
        stage1 = run_dir / "stage1_denoiser"
        stage2 = run_dir / "stage2_super_resolution"
        stage1_runtime = _read_json(stage1 / "runtime.json")
        if stage1_runtime.get("status") != "complete":
            raise ValueError(f"DN→SR 第1阶段尚未完成：{stage1}")
        offset = int(stage1_runtime["completed_updates"])
        return stage2, offset, [
            stage1 / "manifest.json",
            stage1 / "runtime.json",
            stage1 / "checkpoint_freeze.json",
            stage1 / "selection_log.csv",
            stage2 / "manifest.json",
            stage2 / "runtime.json",
            stage2 / "checkpoint_freeze.json",
            stage2 / "selection_log.csv",
        ]
    return run_dir, 0, [
        run_dir / "manifest.json",
        run_dir / "runtime.json",
        run_dir / "checkpoint_freeze.json",
        run_dir / "selection_log.csv",
    ]


def _collect_curves(matrix_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    config_path = matrix_dir / "matrix_config.json"
    status_path = matrix_dir / "matrix_status.json"
    results_path = matrix_dir / "matrix_results.json"
    config = _read_json(config_path)
    status = _read_json(status_path)
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, list):
        raise ValueError("matrix_results.json 必须为 JSON list")
    expected_arms = list(ARM_LABELS)
    if status.get("status") != "complete" or status.get("completed_arms") != expected_arms:
        raise ValueError("只有完整且按冻结顺序完成的 L1 六臂矩阵可绘制最终曲线")
    if status.get("test_set_accessed") is not False or status.get("test_set_used") is not False:
        raise ValueError("L1 矩阵 test flags 必须为 false")
    if config.get("test_set_accessed") is not False or config.get("test_set_used") is not False:
        raise ValueError("L1 配置 test flags 必须为 false")
    seed = int(config["seed"])
    completed = {item["arm_id"]: item for item in results}
    if len(completed) != len(results) or list(completed) != expected_arms:
        raise ValueError("matrix_results.json 与冻结六臂顺序不一致")

    curves: list[dict[str, Any]] = []
    input_paths = [config_path, status_path, results_path]
    for arm_id in expected_arms:
        result = completed[arm_id]
        architecture = str(result["architecture"])
        supervision = str(result["supervision"])
        if (architecture, supervision) != ARM_EXPECTED[arm_id]:
            raise ValueError(
                f"{arm_id} 的架构/监督映射与冻结矩阵不一致："
                f"{architecture}/{supervision}，预期 {ARM_EXPECTED[arm_id]}"
            )
        run_id = f"{arm_id.lower().replace('-', '_')}_s{seed}"
        run_dir = matrix_dir / "runs" / run_id
        stage_dir, offset, paths = _stage_inputs(run_dir, architecture)
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"L1 结果缺少必要曲线或冻结文件：{path}")
            input_paths.append(path)
        manifest = _read_json(stage_dir / "manifest.json")
        runtime = _read_json(stage_dir / "runtime.json")
        freeze = _read_json(stage_dir / "checkpoint_freeze.json")
        if manifest.get("status") != "complete" or runtime.get("status") != "complete":
            raise ValueError(f"L1 run 尚未完成：{stage_dir}")
        if manifest.get("test_set_accessed") is not False or manifest.get("test_set_used") is not False:
            raise ValueError(f"L1 run test flags 必须为 false：{stage_dir}")
        if manifest.get("selection_target_role") != "clean_development_hr":
            raise ValueError(f"L1 run Selection 角色不匹配：{stage_dir}")
        if freeze.get("test_set_accessed") is not False or freeze.get("test_set_used") is not False:
            raise ValueError(f"checkpoint freeze test flags 必须为 false：{stage_dir}")
        if freeze.get("checkpoint_sha256") != manifest.get("checkpoint_sha256", {}).get("best.pt"):
            raise ValueError(f"checkpoint freeze SHA 与 manifest 不一致：{stage_dir}")
        selection_path = stage_dir / "selection_log.csv"
        points = _read_selection(selection_path, offset=offset)
        curves.append(
            {
                "arm_id": arm_id,
                "label": f"{arm_id} {ARM_LABELS[arm_id]}",
                "architecture": architecture,
                "supervision": supervision,
                "selection_points": points,
                "best_step": max(points, key=lambda item: item[1])[0],
                "best_selection_psnr_db": max(item[1] for item in points),
                "final_step": points[-1][0],
                "final_selection_psnr_db": points[-1][1],
                "selection_log": selection_path,
            }
        )
    hashes = {str(path.relative_to(matrix_dir)): _sha256(path) for path in sorted(set(input_paths))}
    return curves, hashes


def generate_training_curves(matrix_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    matrix_path = Path(matrix_dir)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{destination}")
    curves, input_hashes = _collect_curves(matrix_path)
    destination.mkdir(parents=True, exist_ok=False)
    colors = ("#315A7D", "#A23B3B", "#4A7C59", "#805B9A", "#C07A24", "#357F86")
    with plt.rc_context(
        {
            "font.family": FONT_FAMILY,
            "font.size": 10,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    ):
        figure, axis = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
        for color, curve in zip(colors, curves, strict=True):
            points = curve["selection_points"]
            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                markersize=2.8,
                linewidth=1.7,
                color=color,
                label=curve["label"],
            )
        axis.set_title("L1 六臂 clean-development checkpoint 选择曲线")
        axis.set_xlabel("累计优化更新步数（DN→SR 第2阶段从第1阶段结束处续接）")
        axis.set_ylabel("clean-development Selection PSNR（dB）")
        axis.grid(True, color="#D9E0E7", linewidth=0.7, alpha=0.8)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.legend(frameon=False, fontsize=8.3, ncol=2, loc="lower right")
        axis.text(
            0.01,
            -0.22,
            "仅为同一合成 development 队列上的 checkpoint 选择记录；不表示 evaluation/test 泛化或阶段晋级。",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="#526273",
        )
        png_path = destination / "l1_clean_development_selection_psnr.png"
        pdf_path = destination / "l1_clean_development_selection_psnr.pdf"
        figure.savefig(png_path, dpi=220, bbox_inches="tight")
        figure.savefig(pdf_path, bbox_inches="tight")
        plt.close(figure)

    summary_path = destination / "l1_selection_summary.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "arm_id",
                "architecture",
                "supervision",
                "selection_role",
                "best_step",
                "best_selection_psnr_db",
                "final_step",
                "final_selection_psnr_db",
                "selection_log_sha256",
            ],
        )
        writer.writeheader()
        for curve in curves:
            writer.writerow(
                {
                    "arm_id": curve["arm_id"],
                    "architecture": curve["architecture"],
                    "supervision": curve["supervision"],
                    "selection_role": "clean_development_hr",
                    "best_step": curve["best_step"],
                    "best_selection_psnr_db": curve["best_selection_psnr_db"],
                    "final_step": curve["final_step"],
                    "final_selection_psnr_db": curve["final_selection_psnr_db"],
                    "selection_log_sha256": input_hashes[
                        str(curve["selection_log"].relative_to(matrix_path))
                    ],
                }
            )

    manifest = {
        "figure_set_id": "phase-l-l1-training-curves-v1",
        "matrix_dir": str(matrix_path),
        "arms": [curve["arm_id"] for curve in curves],
        "inputs_sha256": input_hashes,
        "generator_sha256": _sha256(Path(__file__)),
        "font": {"family": FONT_FAMILY, "path": str(FONT_PATH), "sha256": _sha256(FONT_PATH)},
        "test_set_accessed": False,
        "test_set_used": False,
        "outputs": {
            path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in (png_path, pdf_path, summary_path)
        },
        "notes_zh": [
            "曲线只使用 clean-development HR 上的 checkpoint Selection PSNR。",
            "DN→SR 展示第2阶段曲线，并按第1阶段的更新数偏移累计步数。",
            "图件不是 evaluation/test 泛化证据，也不单独构成方法优胜或晋级结论。",
        ],
    }
    manifest_path = destination / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {"status": "complete", "figure_dir": str(destination), "figure_count": 2}


def main() -> int:
    parser = argparse.ArgumentParser(description="绘制 Phase L L1 完整开发矩阵的选择曲线")
    parser.add_argument("--matrix-dir", required=True, help="完整 L1 六臂矩阵目录")
    parser.add_argument("--output-dir", required=True, help="必须使用不存在的新图件目录")
    arguments = parser.parse_args()
    result = generate_training_curves(arguments.matrix_dir, arguments.output_dir)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
