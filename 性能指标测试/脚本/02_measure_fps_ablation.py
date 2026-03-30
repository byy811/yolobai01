"""
步骤 2 — 四组消融实验 FPS 补充测量
项目：基于 YOLO 模型的交通标志实时检测研究

用途：
    测量四组消融实验模型的推理 FPS，补全论文表2"消融实验结果对比"的帧率列。

论文表格目标（填入结果后的样式）：
    实验方案              mAP@0.5  mAP@0.5:0.95  Precision  Recall  FPS     参数量(M)  GFLOPs
    实验1: Baseline       0.9473   0.8197        0.9401     0.8972  ??      ??         ??
    实验2: Baseline+CBAM  0.9489   0.8136        0.9596     0.8805  ??      ??         ??
    实验3: Baseline+WIoU  0.9546   0.8231        0.9653     0.9023  ??      ??         ??
    实验4: CBAM+WIoU      0.9580   0.8201        0.9608     0.9073  ??      ??         ??

使用方法：
    python 02_measure_fps_ablation.py
    python 02_measure_fps_ablation.py --warmup 20 --runs 300

输出：
    控制台打印完整表格
    fps_ablation_results.csv（直接复制进论文）
"""

import argparse
import csv
import os
import time
import sys

import numpy as np
import torch
from copy import deepcopy

# 尝试导入thop库，用于计算FLOPs和参数量
try:
    from thop import profile
    THOP_AVAILABLE = True
except ImportError:
    print("警告: thop库未安装，将尝试安装...")
    try:
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "thop"])
        from thop import profile
        THOP_AVAILABLE = True
        print("thop库安装成功")
    except:
        THOP_AVAILABLE = False
        print("无法安装thop库，将使用备用方法")

# 尝试导入ptflops库作为备用
try:
    from ptflops import get_model_complexity_info
    PTFLOPS_AVAILABLE = True
except ImportError:
    PTFLOPS_AVAILABLE = False

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

from ultralytics import YOLO


# ─────────────────────────────────────────────
# 实验配置 — 按实际路径修改
# ─────────────────────────────────────────────
EXPERIMENTS = [
    {
        "label":   "实验1：Baseline",
        "pt_path": "../runs/baseline/weights/best.pt",
        # 以下数据来自中期报告，直接填入
        "mAP50":   0.9473,
        "mAP5095": 0.8197,
        "Precision": 0.9401,
        "Recall":  0.8972,
    },
    {
        "label":   "实验2：Baseline+CBAM",
        "pt_path": "../runs/cbam/weights/best.pt",
        "mAP50":   0.9489,
        "mAP5095": 0.8136,
        "Precision": 0.9596,
        "Recall":  0.8805,
    },
    {
        "label":   "实验3：Baseline+WIoU v3",
        "pt_path": "../runs/wiou/weights/best.pt",
        "mAP50":   0.9546,
        "mAP5095": 0.8231,
        "Precision": 0.9653,
        "Recall":  0.9023,
    },
    {
        "label":   "实验4：CBAM+WIoU v3（最终）",
        "pt_path": "../runs/final/weights/best.pt",
        "mAP50":   0.9580,
        "mAP5095": 0.8201,
        "Precision": 0.9608,
        "Recall":  0.9073,
    },
]


def get_model_info_manual(model, imgsz: int = 640) -> tuple[float, float]:
    """手动计算参数量和GFLOPs[6](@ref)"""
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    params_m = total_params / 1e6

    # 计算需要梯度的参数量
    total_grad_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return round(params_m, 3), total_grad_params


def get_model_info_thop(model, imgsz: int = 640, device: str = "cpu") -> tuple[float, float]:
    """使用thop库计算参数量和GFLOPs[1](@ref)[3](@ref)[4](@ref)"""
    try:
        # 创建输入张量
        input_tensor = torch.randn(1, 3, imgsz, imgsz).to(device)

        # 使用thop计算FLOPs和参数量
        flops, params = profile(deepcopy(model), inputs=(input_tensor,), verbose=False)

        # 注意：YOLO官方计算方式需要将flops乘以2[1](@ref)[4](@ref)
        # 因为大多数深度学习操作涉及乘加运算（multiply-add），每个乘加被计为2次浮点运算
        gflops = flops * 2 / 1e9  # 转换为GFLOPs并乘以2
        params_m = params / 1e6   # 转换为百万参数

        return round(params_m, 3), round(gflops, 2)
    except Exception as e:
        print(f"thop计算失败: {e}")
        return 0.0, 0.0


def get_model_info_ptflops(model, imgsz: int = 640) -> tuple[float, float]:
    """使用ptflops库计算参数量和GFLOPs[2](@ref)"""
    try:
        flops, params = get_model_complexity_info(
            model,
            (3, imgsz, imgsz),
            as_strings=False,
            print_per_layer_stat=False
        )
        # ptflops返回的FLOPs已经是乘加运算的总次数，不需要再乘以2
        gflops = flops / 1e9
        params_m = params / 1e6

        return round(params_m, 3), round(gflops, 2)
    except Exception as e:
        print(f"ptflops计算失败: {e}")
        return 0.0, 0.0


def get_model_info(pt_path: str, imgsz: int = 640, device: str = "cpu") -> tuple[float, float]:
    """返回 (params_M, gflops)，使用多种方法尝试[8](@ref)"""
    model = YOLO(pt_path)
    pytorch_model = model.model

    # 首先尝试使用thop
    if THOP_AVAILABLE:
        params_m, gflops = get_model_info_thop(pytorch_model, imgsz, device)
        if params_m > 0 and gflops > 0:
            return params_m, gflops

    # 如果thop不可用或失败，尝试ptflops
    if PTFLOPS_AVAILABLE:
        params_m, gflops = get_model_info_ptflops(pytorch_model, imgsz)
        if params_m > 0 and gflops > 0:
            return params_m, gflops

    # 最后使用手动计算方法
    params_m, grad_params = get_model_info_manual(pytorch_model, imgsz)

    # 对于GFLOPs，我们可以使用YOLO官方的方法估算
    # 这里提供一个简化的估算方法，实际应该根据模型结构计算
    print(f"  警告: 使用手动计算，GFLOPs需要根据模型结构估算")
    print(f"  参数量: {params_m:.3f} M, 梯度参数: {grad_params}")

    # 返回参数量，GFLOPs设为0（需要手动计算或估算）
    return params_m, 0.0


def measure_fps(pt_path: str, imgsz: int, warmup: int, runs: int, device: str) -> float:
    """用随机张量测单帧推理 FPS（CPU 或 GPU）"""
    model = YOLO(pt_path)
    model.to(device)
    model.model.eval()

    dummy = torch.rand(1, 3, imgsz, imgsz).to(device)

    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = model.model(dummy)

    # 计时
    latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model.model(dummy)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(latencies))
    fps      = 1000.0 / mean_ms
    return round(fps, 1), round(mean_ms, 2)


def run(warmup: int, runs: int, imgsz: int, device: str):
    results = []

    for exp in EXPERIMENTS:
        pt = exp["pt_path"]
        if not os.path.exists(pt):
            print(f"  ⚠️  跳过（找不到文件）：{pt}")
            results.append({**exp, "FPS": "N/A", "Latency_ms": "N/A",
                            "Params_M": "N/A", "GFLOPs": "N/A"})
            continue

        print(f"\n[测量] {exp['label']}")
        print(f"  模型路径：{pt}")

        fps, lat_ms = measure_fps(pt, imgsz, warmup, runs, device)
        params_m, gflops = get_model_info(pt, imgsz, device)

        print(f"  FPS      = {fps}")
        print(f"  延迟     = {lat_ms} ms")
        print(f"  参数量   = {params_m} M")
        print(f"  GFLOPs   = {gflops}")

        results.append({**exp, "FPS": fps, "Latency_ms": lat_ms,
                        "Params_M": params_m, "GFLOPs": gflops})

    # ── 打印表格 ──
    sep = "─" * 112
    print("\n\n" + sep)
    print(f"{'消融实验完整结果对比表':^112}")
    print(sep)
    print(f"{'实验方案':<24} {'mAP@0.5':>9} {'mAP@0.5:0.95':>13} {'Precision':>10} "
          f"{'Recall':>8} {'FPS':>7} {'参数量(M)':>10} {'GFLOPs':>8}")
    print(sep)
    for r in results:
        print(f"{r['label']:<24} {r['mAP50']:>9.4f} {r['mAP5095']:>13.4f} "
              f"{r['Precision']:>10.4f} {r['Recall']:>8.4f} "
              f"{str(r['FPS']):>7} {str(r['Params_M']):>10} {str(r['GFLOPs']):>8}")
    print(sep + "\n")

    # ── 保存 CSV ──
    out_csv = "fps_ablation_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "label", "mAP50", "mAP5095", "Precision", "Recall",
            "FPS", "Latency_ms", "Params_M", "GFLOPs"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "label": r["label"], "mAP50": r["mAP50"],
                "mAP5095": r["mAP5095"], "Precision": r["Precision"],
                "Recall": r["Recall"], "FPS": r["FPS"],
                "Latency_ms": r["Latency_ms"],
                "Params_M": r["Params_M"], "GFLOPs": r["GFLOPs"],
            })
    print(f"  ✅ 已保存 → {out_csv}")
    print("  下一步：运行  python 03_benchmark_pt_vs_onnx.py\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs",   type=int, default=200)
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    # 检查必要的库
    if not THOP_AVAILABLE and not PTFLOPS_AVAILABLE:
        print("警告: 未安装thop或ptflops库，将无法准确计算GFLOPs")
        print("建议安装: pip install thop ptflops")

    run(args.warmup, args.runs, args.imgsz, args.device)
