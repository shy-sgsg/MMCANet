"""在合成张量上核验F4三个固定模型的CUDA正反向与显存。"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from experiments.phase_f4_train_allclear_model import (
    SEED,
    build_edsr_model,
    build_method_input,
    build_swinir_model,
    initialize_m2_from_m1,
    masked_l1,
)


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def _driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip().splitlines()[0]
    except Exception:
        return None


def run(output_dir: Path, batch_size: int = 4, lr_size: int = 64) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("当前AISAR进程CUDA不可见")
    if output_dir.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{output_dir}")
    if batch_size < 1 or lr_size < 8 or lr_size % 8:
        raise ValueError("batch size必须为正，LR尺寸必须为至少8且可被SwinIR窗口整除")
    output_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    free_before, total_memory = torch.cuda.mem_get_info(device)
    command = [sys.executable, *sys.argv]
    result = {
        "标题": "F4固定模型配置CUDA合成小批次正反向核验",
        "状态": "IN_PROGRESS",
        "开始Unix": time.time(),
        "设备": torch.cuda.get_device_name(device),
        "驱动": _driver_version(),
        "Python": platform.python_version(),
        "Python可执行文件": sys.executable,
        "PyTorch": torch.__version__,
        "CUDA": torch.version.cuda,
        "cuDNN": torch.backends.cudnn.version(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "显存总量字节": int(total_memory),
        "启动前空闲显存字节": int(free_before),
        "batch_size": batch_size,
        "lr_shape": [lr_size, lr_size],
        "hr_shape": [lr_size * 2, lr_size * 2],
        "seed": SEED,
        "输入来源": "脚本生成的合成随机张量；不读取任何数据集、Optical、checkpoint或test/confirmation",
        "test_set_accessed": False,
        "test_set_used": False,
        "confirmation_payload_accessed": False,
        "command": command,
        "方法": [],
    }
    write_json(output_dir / "manifest.json", result)
    with (output_dir / "command.txt").open("x", encoding="utf-8") as stream:
        stream.write(" ".join(command) + "\n")
    with (output_dir / "environment.txt").open("x", encoding="utf-8") as stream:
        stream.write(
            f"Python：{result['Python']}\nPyTorch：{result['PyTorch']}\nCUDA：{result['CUDA']}\n"
            f"GPU：{result['设备']}\n驱动：{result['驱动']}\n"
            f"CUBLAS_WORKSPACE_CONFIG：{result['CUBLAS_WORKSPACE_CONFIG']}\n"
            f"显存：{free_before / 2**20:.1f}/{total_memory / 2**20:.1f} MiB空闲/总量\n"
        )

    for method in ("M0", "M1", "M2"):
        torch.manual_seed(SEED)
        item = {"方法": method}
        try:
            if method == "M0":
                model = build_swinir_model()
            elif method == "M1":
                model = build_edsr_model(2)
            else:
                torch.manual_seed(SEED)
                m1_initial = build_edsr_model(2)
                torch.manual_seed(SEED)
                model = build_edsr_model(6)
                initialize_m2_from_m1(m1_initial, model, 2)
                del m1_initial
            model = model.to(device).train()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            sar = torch.rand(batch_size, 2, lr_size, lr_size, device=device)
            target = torch.rand(batch_size, 2, lr_size * 2, lr_size * 2, device=device)
            valid = torch.ones(batch_size, 1, lr_size * 2, lr_size * 2, device=device)
            if method == "M2":
                optical = torch.rand(batch_size, 3, lr_size, lr_size, device=device)
                optical_valid = torch.ones(batch_size, 1, lr_size, lr_size, device=device)
            else:
                optical = optical_valid = None
            model_input = build_method_input(method, sar, optical, optical_valid)
            prediction = model(model_input)
            loss = masked_l1(prediction, target, valid)
            if not torch.isfinite(prediction).all() or not torch.isfinite(loss):
                raise FloatingPointError("输出或loss非有限")
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
            if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
                raise FloatingPointError("梯度缺失或非有限")
            optimizer.step()
            torch.cuda.synchronize(device)
            item.update(
                {
                    "状态": "PASS",
                    "参数量": sum(parameter.numel() for parameter in model.parameters()),
                    "输出形状": list(prediction.shape),
                    "loss": float(loss.detach()),
                    "耗时秒": time.perf_counter() - started,
                    "峰值分配字节": int(torch.cuda.max_memory_allocated(device)),
                    "峰值保留字节": int(torch.cuda.max_memory_reserved(device)),
                }
            )
            del optimizer, model, model_input, prediction, loss, sar, target, valid, gradients
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as error:
            item.update(
                {
                    "状态": "OOM",
                    "错误": f"{type(error).__name__}: {error}",
                    "峰值分配字节": int(torch.cuda.max_memory_allocated(device)),
                    "峰值保留字节": int(torch.cuda.max_memory_reserved(device)),
                }
            )
            torch.cuda.empty_cache()
        except Exception as error:
            item.update({"状态": "FAIL", "错误": f"{type(error).__name__}: {error}", "堆栈": traceback.format_exc()})
            torch.cuda.empty_cache()
        result["方法"].append(item)
        write_json(output_dir / "manifest.json", result)
        print(f"{method}合成CUDA核验：{item['状态']}。", flush=True)

    result["结束Unix"] = time.time()
    result["CUDA释放后空闲显存字节"] = int(torch.cuda.mem_get_info(device)[0])
    result["状态"] = "PASS" if all(item["状态"] == "PASS" for item in result["方法"]) else "FAIL"
    write_json(output_dir / "manifest.json", result)
    write_json(output_dir / "runtime.json", {"状态": result["状态"], "方法": result["方法"], "GPU": result["设备"]})
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="核验F4固定模型CUDA小批次正反向")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr-size", type=int, default=64)
    args = parser.parse_args()
    try:
        result = run(args.output_dir, args.batch_size, args.lr_size)
    except Exception as error:
        print(f"CUDA小批次核验失败：{type(error).__name__}: {error}")
        return 2
    print(f"CUDA小批次核验结束：状态={result['状态']}，方法数={len(result['方法'])}。")
    return 0 if result["状态"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
