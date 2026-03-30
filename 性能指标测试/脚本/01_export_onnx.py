"""
步骤 1 — 导出 ONNX 模型
项目：基于 YOLO 模型的交通标志实时检测研究

用途：将训练好的 best.pt 导出为 best.onnx，供推理效率对比使用。

使用方法：
    python 01_export_onnx.py
    python 01_export_onnx.py --pt runs/ablation/030602/final/weights/best.pt

输出：
    best.onnx（与 best.pt 同目录）
"""

import argparse
import os
import time

import torch

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

from ultralytics import YOLO

DEFAULT_PT = r"../runs/final/weights/best.pt"

def export(pt_path: str, imgsz: int = 640):
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"找不到模型文件：{pt_path}")

    print(f"\n[导出] 加载模型：{pt_path}")
    model = YOLO(pt_path)

    print(f"[导出] 开始导出 ONNX（imgsz={imgsz}）...")
    t0 = time.time()
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=12,           # 兼容性最好
        simplify=True,      # 使用 onnx-simplifier 简化图结构
        dynamic=False,      # 固定 batch=1，推理更快
    )
    elapsed = time.time() - t0

    onnx_path = str(export_path)
    size_mb = os.path.getsize(onnx_path) / (1024 ** 2)

    print("\n" + "=" * 60)
    print("✅ 导出成功")
    print(f"   输出路径 : {onnx_path}")
    print(f"   文件大小 : {size_mb:.1f} MB")
    print(f"   耗时     : {elapsed:.1f}s")
    print("=" * 60)
    print("\n下一步：运行  python 02_measure_fps_ablation.py")
    return onnx_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt",    default=DEFAULT_PT, help="best.pt 路径")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    args = parser.parse_args()
    export(args.pt, args.imgsz)