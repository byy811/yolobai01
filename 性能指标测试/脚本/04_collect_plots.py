"""
步骤 4 — 训练图表归集脚本
项目：基于 YOLO 模型的交通标志实时检测研究

用途：
    自动从 runs/ablation/030602/ 找到四组实验的所有图表，
    复制并重命名到 paper_figures/ 目录，便于直接插入论文。

YOLO 训练后自动生成的图表文件（plots=True 时）：
    results.png          — 训练/验证 Loss + mAP 曲线（4合1）
    confusion_matrix.png — 混淆矩阵
    PR_curve.png         — PR 曲线
    F1_curve.png         — F1 曲线
    P_curve.png          — Precision 曲线
    R_curve.png          — Recall 曲线
    val_batch0_pred.jpg  — 验证集预测样例（可用作定性对比图）

使用方法：
    python 04_collect_plots.py

输出目录结构：
    paper_figures/
        ├── fig_baseline_results.png
        ├── fig_baseline_confusion_matrix.png
        ├── fig_baseline_PR_curve.png
        ├── fig_cbam_results.png
        ├── ...（完整四组）
        ├── fig_final_results.png
        └── CHECKLIST.txt  — 图表清单，注明哪些缺失
"""

import os
import shutil
from pathlib import Path

# ── 实验目录映射 ──
EXPERIMENTS = {
    "baseline": "../runs/baseline",
    "cbam":     "../runs/cbam",
    "wiou":     "../runs/wiou",
    "final":    "../runs/final",
}

# ── 要收集的图表文件 ──
PLOT_FILES = [
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
    "F1_curve.png",
    "P_curve.png",
    "R_curve.png",
    "val_batch0_pred.jpg",
    "val_batch1_pred.jpg",
]

OUTPUT_DIR = Path("paper_figures")


def collect():
    OUTPUT_DIR.mkdir(exist_ok=True)
    checklist = []

    for tag, exp_dir in EXPERIMENTS.items():
        exp_path = Path(exp_dir)
        print(f"\n[收集] {tag}  ← {exp_dir}")

        for fname in PLOT_FILES:
            src = exp_path / fname
            dst_name = f"fig_{tag}_{fname}"
            dst = OUTPUT_DIR / dst_name

            if src.exists():
                shutil.copy2(src, dst)
                size_kb = src.stat().st_size // 1024
                print(f"  ✅ {fname:<45} → {dst_name}  ({size_kb} KB)")
                checklist.append(("✅", tag, fname, str(dst)))
            else:
                print(f"  ❌ {fname:<45}   (未找到，跳过)")
                checklist.append(("❌ 缺失", tag, fname, str(src)))

    # ── 写 CHECKLIST ──
    checklist_path = OUTPUT_DIR / "CHECKLIST.txt"
    with open(checklist_path, "w", encoding="utf-8") as f:
        f.write("论文图表收集清单\n")
        f.write("=" * 72 + "\n\n")
        cur_tag = None
        for status, tag, fname, path in checklist:
            if tag != cur_tag:
                f.write(f"\n【{tag}】\n")
                cur_tag = tag
            f.write(f"  {status:<10} {fname:<45} {path}\n")

        f.write("\n\n论文插图建议对应关系：\n")
        f.write("-" * 72 + "\n")
        f.write("图4-1  fig_baseline_results.png          （Baseline 训练曲线）\n")
        f.write("图4-2  fig_final_results.png             （最终方案训练曲线）\n")
        f.write("图4-3  fig_final_confusion_matrix.png    （混淆矩阵）\n")
        f.write("图4-4  fig_final_PR_curve.png            （PR 曲线）\n")
        f.write("图4-5  fig_final_val_batch0_pred.jpg     （检测效果样例）\n")
        f.write("图4-6  fig_baseline_val_batch0_pred.jpg  （Baseline效果对比）\n")

    total   = len(checklist)
    found   = sum(1 for s, *_ in checklist if s == "✅")
    missing = total - found

    print(f"\n{'=' * 60}")
    print(f"  收集完成：{found}/{total} 个文件")
    if missing:
        print(f"  缺失 {missing} 个（详见 {checklist_path}）")
    print(f"  输出目录：{OUTPUT_DIR.resolve()}")
    print(f"  清单文件：{checklist_path.resolve()}")
    print(f"{'=' * 60}")
    print("\n下一步：运行  python 05_generate_uml.py\n")


if __name__ == "__main__":
    collect()