"""
步骤 3 — PyTorch 与 ONNX Runtime 推理效率对比基准
项目：基于 YOLO 模型的交通标志实时检测研究

用途：
    对比最终方案（CBAM+WIoU）的 PyTorch 原生推理与 ONNX Runtime 推理，
    获取论文第四章"资源利用效率分析"所需数据。

测量指标：
    均值延迟 (ms) / P50 / P95 / FPS / 峰值内存占用 (MB)

使用方法：
    python 03_benchmark_pt_vs_onnx.py
    python 03_benchmark_pt_vs_onnx.py --warmup 20 --runs 300 --device cpu

输出：
    控制台打印对比表（含加速比）
    benchmark_results.csv（直接用于论文表格）
"""

import argparse
import csv
import time
import tracemalloc

import numpy as np
import torch

_orig_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _orig_load(*args, **kwargs)
torch.load = _patched_load

DEFAULT_PT   = r"../runs/final/weights/best.pt"
DEFAULT_ONNX = r"../runs/final/weights/best.onnx"


# ─────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────

def make_dummy(imgsz: int) -> np.ndarray:
    return np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)


def measure_latency(run_fn, dummy, warmup: int, runs: int) -> list[float]:
    for _ in range(warmup):
        run_fn(dummy)
    lats = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run_fn(dummy)
        lats.append((time.perf_counter() - t0) * 1000.0)
    return lats


def measure_memory(run_fn, dummy, runs: int = 50) -> float:
    tracemalloc.start()
    for _ in range(runs):
        run_fn(dummy)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 ** 2)


def summarize(lats: list[float], label: str) -> dict:
    a = np.array(lats)
    return {
        "label":   label,
        "mean_ms": float(np.mean(a)),
        "std_ms":  float(np.std(a)),
        "p50_ms":  float(np.percentile(a, 50)),
        "p95_ms":  float(np.percentile(a, 95)),
        "fps":     float(1000.0 / np.mean(a)),
    }


# ─────────────────────────────────────────────
# 推理函数构造
# ─────────────────────────────────────────────

def build_pt_runner(pt_path: str, device: str):
    from ultralytics import YOLO
    model = YOLO(pt_path)
    model.to(device)
    model.model.eval()
    def run(dummy_np: np.ndarray):
        t = torch.from_numpy(dummy_np).to(device)
        with torch.no_grad():
            _ = model.model(t)
    return run


def build_onnx_runner(onnx_path: str):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(onnx_path, sess_options=opts,
                                providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    def run(dummy_np: np.ndarray):
        _ = sess.run(None, {iname: dummy_np})
    return run


# ─────────────────────────────────────────────
# 输出
# ─────────────────────────────────────────────

def print_table(results: list[dict]):
    sep = "─" * 76
    print("\n" + sep)
    print(f"{'PyTorch  vs  ONNX Runtime  推理效率对比':^76}")
    print(sep)
    print(f"{'引擎':<22} {'均值(ms)':>9} {'Std':>7} {'P50(ms)':>9} {'P95(ms)':>9} {'FPS':>8}")
    print(sep)
    for r in results:
        print(f"{r['label']:<22} {r['mean_ms']:>9.2f} {r['std_ms']:>7.2f} "
              f"{r['p50_ms']:>9.2f} {r['p95_ms']:>9.2f} {r['fps']:>8.1f}")
    print(sep)
    if len(results) == 2:
        speedup  = results[0]["mean_ms"] / results[1]["mean_ms"]
        saved_ms = results[0]["mean_ms"] - results[1]["mean_ms"]
        print(f"\n  ONNX 相对 PyTorch 加速比    : {speedup:.2f}×")
        print(f"  平均每帧节省时间             : {saved_ms:.2f} ms")
    print(sep + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt",     default=DEFAULT_PT)
    parser.add_argument("--onnx",   default=DEFAULT_ONNX)
    parser.add_argument("--imgsz",  type=int, default=640)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs",   type=int, default=200)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dummy = make_dummy(args.imgsz)

    print(f"\n[配置] 设备={args.device}  输入={args.imgsz}²  预热={args.warmup}  正式={args.runs}\n")

    # PyTorch
    print(">>> 加载 PyTorch 模型...")
    pt_run  = build_pt_runner(args.pt, args.device)
    print(">>> 测量 PyTorch 延迟...")
    pt_lats = measure_latency(pt_run, dummy, args.warmup, args.runs)
    pt_mem  = measure_memory(pt_run, dummy)
    pt_res  = summarize(pt_lats, "PyTorch（原生）")

    # ONNX
    print(">>> 加载 ONNX Runtime 模型...")
    onnx_run  = build_onnx_runner(args.onnx)
    print(">>> 测量 ONNX Runtime 延迟...")
    onnx_lats = measure_latency(onnx_run, dummy, args.warmup, args.runs)
    onnx_mem  = measure_memory(onnx_run, dummy)
    onnx_res  = summarize(onnx_lats, "ONNX Runtime")

    print_table([pt_res, onnx_res])

    print(f"  内存占用（Python 堆峰值）")
    print(f"    PyTorch      : {pt_mem:.1f} MB")
    print(f"    ONNX Runtime : {onnx_mem:.1f} MB")
    if onnx_mem > 0:
        print(f"    内存节省     : {(1 - onnx_mem/pt_mem)*100:.1f}%")

    # CSV
    out_csv = "benchmark_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["引擎", "均值延迟(ms)", "Std(ms)", "P50(ms)", "P95(ms)", "FPS", "峰值内存(MB)"])
        w.writerow(["PyTorch",      f"{pt_res['mean_ms']:.2f}",   f"{pt_res['std_ms']:.2f}",
                    f"{pt_res['p50_ms']:.2f}",  f"{pt_res['p95_ms']:.2f}",
                    f"{pt_res['fps']:.1f}",     f"{pt_mem:.1f}"])
        w.writerow(["ONNX Runtime", f"{onnx_res['mean_ms']:.2f}", f"{onnx_res['std_ms']:.2f}",
                    f"{onnx_res['p50_ms']:.2f}", f"{onnx_res['p95_ms']:.2f}",
                    f"{onnx_res['fps']:.1f}",   f"{onnx_mem:.1f}"])
    print(f"\n  ✅ 已保存 → {out_csv}")
    print("  下一步：运行  python 04_collect_plots.py\n")


if __name__ == "__main__":
    main()