"""独立校准 looks 权重在纹理异质与块相关噪声下的 CPU 敏感性筛查。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.phase_l_l3_estimated_look_weights_mc import estimate_look_weights, _summarize_errors


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def simulate(protocol: dict[str, Any], *, chunk_size: int = 64) -> dict[str, Any]:
    design = protocol["design"]
    looks = np.asarray(design["true_looks"], dtype=np.float64)
    n_refs = int(design["references_per_fusion"])
    n_pixels = int(design["calibration_pixel_count"])
    replicates = int(design["replicates_per_condition"])
    target_intensity = float(design["target_clean_intensity"])
    cvs = [float(value) for value in design["scene_intensity_coefficients_of_variation"]]
    block_sizes = [int(value) for value in design["noise_spatial_block_sizes_pixels"]]
    if len(looks) != n_refs or np.any(looks <= 0.0):
        raise ValueError("协议 looks 数量或取值非法")
    if any(n_pixels % block for block in block_sizes) or any(block < 1 for block in block_sizes):
        raise ValueError("校准像元数必须能被 noise block size 整除")
    if any(cv < 0.0 for cv in cvs) or len(set(cvs)) != len(cvs):
        raise ValueError("scene CV 非法")
    if float(design["reference_noise_correlation"]) != 0.0 or replicates < 1000:
        raise ValueError("协议只支持独立参考，且重复数至少为 1000")

    rng = np.random.default_rng(int(design["seed"]))
    equal = np.full(n_refs, 1.0 / n_refs, dtype=np.float64)
    oracle = looks / looks.sum()
    records: list[dict[str, Any]] = []
    all_bias_checks: list[bool] = []
    for cv in cvs:
        for block_size in block_sizes:
            errors = np.empty((3, replicates), dtype=np.float64)
            weights_sum = np.zeros(n_refs, dtype=np.float64)
            cursor = 0
            sigma = float(np.sqrt(np.log1p(cv**2)))
            while cursor < replicates:
                batch = min(chunk_size, replicates - cursor)
                scene_z = rng.standard_normal((batch, n_pixels))
                scene = np.exp(sigma * scene_z - 0.5 * sigma**2)
                independent_noise = rng.gamma(
                    shape=looks.reshape(1, n_refs, 1),
                    scale=(1.0 / looks).reshape(1, n_refs, 1),
                    size=(batch, n_refs, n_pixels),
                )
                if block_size == 1:
                    spatial_noise = independent_noise
                else:
                    spatial_noise = np.repeat(
                        independent_noise[:, :, ::block_size], block_size, axis=2
                    )
                calibration = scene[:, None, :] * spatial_noise
                estimated_weights = estimate_look_weights(calibration)
                target_noise = rng.gamma(
                    shape=looks.reshape(1, n_refs),
                    scale=(1.0 / looks).reshape(1, n_refs),
                    size=(batch, n_refs),
                )
                predictions = (
                    np.sum(target_noise * equal[None, :], axis=1),
                    np.sum(target_noise * estimated_weights, axis=1),
                    np.sum(target_noise * oracle[None, :], axis=1),
                )
                stop = cursor + batch
                for method_index, prediction in enumerate(predictions):
                    errors[method_index, cursor:stop] = prediction - 1.0
                weights_sum += estimated_weights.sum(axis=0)
                cursor = stop

            summaries = {
                name: _summarize_errors(errors[index], target_intensity)
                for index, name in enumerate(("equal_mean", "independent_calibration_weight", "known_looks_oracle"))
            }
            ratio_equal = summaries["independent_calibration_weight"]["mse"] / summaries["equal_mean"]["mse"]
            ratio_oracle = summaries["independent_calibration_weight"]["mse"] / summaries["known_looks_oracle"]["mse"]
            bias_ok = all(summary["five_se_bias_check"] for summary in summaries.values())
            useful = bool(bias_ok and ratio_equal < 1.0)
            all_bias_checks.extend(bool(summary["five_se_bias_check"]) for summary in summaries.values())
            records.append(
                {
                    "scene_intensity_cv": cv,
                    "noise_spatial_block_size_pixels": block_size,
                    "calibration_pixel_count": n_pixels,
                    "methods": summaries,
                    "estimated_weight_mse_ratio_vs_equal_mean": float(ratio_equal),
                    "estimated_weight_mse_ratio_vs_known_looks_oracle": float(ratio_oracle),
                    "mean_normalized_estimated_weight_vector": (weights_sum / replicates).tolist(),
                    "oracle_weight_vector": oracle.tolist(),
                    "bias_checks_passed": int(sum(summary["five_se_bias_check"] for summary in summaries.values())),
                    "bias_checks_total": len(summaries),
                    "condition_useful_under_protocol_rule": useful,
                }
            )

    return {
        "status": "complete",
        "protocol_id": protocol["protocol_id"],
        "seed": int(design["seed"]),
        "replicates_per_condition": replicates,
        "conditions_count": len(records),
        "bias_checks_passed": sum(all_bias_checks),
        "bias_checks_total": len(all_bias_checks),
        "all_bias_checks_passed": bool(all(all_bias_checks)),
        "useful_condition_count": sum(row["condition_useful_under_protocol_rule"] for row in records),
        "records": records,
        "interpretation_zh": "该敏感性筛查量化块相关噪声与场景强度异质对独立校准 looks 权重的影响；块复制和 lognormal 像元场是控制变量，不是物理 SAR 成像模型。",
        "test_set_accessed": False,
        "test_set_used": False,
    }


def run_diagnostic(protocol_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    protocol_file = Path(protocol_path)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))
    if protocol.get("protocol_id") != "phase_l_l3_calibration_sensitivity_mc_v1":
        raise ValueError("协议 ID 不匹配")
    if protocol.get("status") != "FROZEN_BEFORE_RUN":
        raise ValueError("协议尚未冻结")
    if protocol.get("test_set_accessed") is not False or protocol.get("test_set_used") is not False:
        raise ValueError("协议 test flags 必须为 false")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    (output / "figures").mkdir()
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    (output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]) + "\n", encoding="utf-8")
    try:
        result = simulate(protocol)
    except Exception as exc:
        _write_json(
            output / "status.json",
            {
                "status": "failed",
                "exception_type": type(exc).__name__,
                "exception": str(exc)[:800],
                "test_set_accessed": False,
                "test_set_used": False,
            },
        )
        raise

    result.update(
        {
            "run_id": output.name,
            "protocol_sha256": _sha256(protocol_file),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    cvs = [float(value) for value in protocol["design"]["scene_intensity_coefficients_of_variation"]]
    blocks = [int(value) for value in protocol["design"]["noise_spatial_block_sizes_pixels"]]
    colors = {blocks[0]: "#456B8A", blocks[-1]: "#BD5A52"}
    with plt.rc_context(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "WenQuanYi Zen Hei",
            "axes.unicode_minus": False,
            "font.size": 9,
        }
    ):
        figure, axis = plt.subplots(figsize=(7.0, 4.3))
        for block in blocks:
            rows = [row for row in result["records"] if row["noise_spatial_block_size_pixels"] == block]
            axis.plot(
                cvs,
                [row["estimated_weight_mse_ratio_vs_equal_mean"] for row in rows],
                marker="o",
                linewidth=1.8,
                color=colors[block],
                label=f"噪声块大小 {block} 像元",
            )
        axis.axhline(1.0, color="#777777", linewidth=0.9, linestyle="--", label="等权均值")
        axis.set_xlabel("校准块场景强度 CV")
        axis.set_ylabel("相对等权均值的 MSE")
        axis.set_title("校准 looks 权重的纹理与空间相关敏感性")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(output / "figures/l3_calibration_sensitivity.png", dpi=180)
        plt.close(figure)

    root = Path(__file__).resolve().parents[1]
    source = root / "scripts/phase_l_l3_calibration_sensitivity_mc.py"
    font = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")
    _write_json(output / "results.json", result)
    _write_json(
        output / "manifest.json",
        {
            "run_id": output.name,
            "status": result["status"],
            "protocol_sha256": result["protocol_sha256"],
            "source_sha256": _sha256(source),
            "figure_font_path": str(font) if font.is_file() else None,
            "figure_font_sha256": _sha256(font) if font.is_file() else None,
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "git_commit": subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
            ).stdout.strip(),
            "git_dirty": bool(
                subprocess.run(
                    ["git", "status", "--porcelain", "--untracked-files=all"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=20,
                ).stdout
            ),
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    _write_json(
        output / "status.json",
        {
            "status": result["status"],
            "useful_condition_count": result["useful_condition_count"],
            "conditions_count": result["conditions_count"],
            "test_set_accessed": False,
            "test_set_used": False,
        },
    )
    print(
        "L3 校准敏感性 CPU 筛查完成："
        f"有用条件 {result['useful_condition_count']}/{result['conditions_count']}；"
        f"偏差检查 {result['bias_checks_passed']}/{result['bias_checks_total']}。"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="L3 校准 looks 权重空间相关/异质性 CPU 筛查")
    parser.add_argument("--protocol", default="protocols/phase_l/phase_l_l3_calibration_sensitivity_mc_v1.json")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_diagnostic(args.protocol, args.output_dir)


if __name__ == "__main__":
    main()
