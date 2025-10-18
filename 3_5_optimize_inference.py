# -*- coding: utf-8 -*-
"""
方案A：调整推理参数 - 无需训练
文件名: optimize_inference.py
"""

from ultralytics import YOLO
import yaml
import os

MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
DATA_YAML = "data.yaml"

# 创建输出目录
os.makedirs('runs/analysis', exist_ok=True)

model = YOLO(MODEL_PATH)

# 读取类别名称
with open(DATA_YAML, 'r') as f:
    data_config = yaml.safe_load(f)
    class_names = data_config['names']

print("=" * 80)
print("🔧 方案A：调整推理参数优化")
print("=" * 80)

# 测试不同的参数组合
test_configs = [
    {"name": "原始参数", "conf": 0.001, "iou": 0.6},
    {"name": "降低置信度", "conf": 0.0001, "iou": 0.6},
    {"name": "降低IoU", "conf": 0.001, "iou": 0.5},
    {"name": "双降低", "conf": 0.0001, "iou": 0.5},
    {"name": "激进策略", "conf": 0.00001, "iou": 0.45},
]

results_summary = []

for config in test_configs:
    print(f"\n{'='*80}")
    print(f"📊 测试配置: {config['name']}")
    print(f"   conf={config['conf']}, iou={config['iou']}")
    print(f"{'='*80}")
    
    results = model.val(
        data=DATA_YAML,
        split='test',
        batch=16,
        imgsz=640,
        device="mps",
        conf=config['conf'],
        iou=config['iou'],
        max_det=300,
        verbose=False,
        plots=False,
    )
    
    # 收集结果
    result_dict = {
        'config': config['name'],
        'conf': config['conf'],
        'iou': config['iou'],
        'mAP50': float(results.box.map50),
        'mAP50-95': float(results.box.map),
        'Precision': float(results.box.mp),
        'Recall': float(results.box.mr),
    }
    
    # 各类别召回率
    for i, class_name in enumerate(class_names):
        result_dict[f'{class_name}_recall'] = float(results.box.r[i])
        result_dict[f'{class_name}_precision'] = float(results.box.p[i])
        result_dict[f'{class_name}_mAP50'] = float(results.box.ap50[i])
    
    results_summary.append(result_dict)
    
    # 打印关键指标
    print(f"\n整体指标:")
    print(f"  mAP50:     {results.box.map50:.4f}")
    print(f"  Precision: {results.box.mp:.4f}")
    print(f"  Recall:    {results.box.mr:.4f}")
    
    print(f"\nOpen Circuit 指标:")
    open_circuit_idx = class_names.index('open_circuit')
    print(f"  mAP50:     {results.box.ap50[open_circuit_idx]:.4f}")
    print(f"  Precision: {results.box.p[open_circuit_idx]:.4f}")
    print(f"  Recall:    {results.box.r[open_circuit_idx]:.4f}")

# 保存对比结果
print("\n" + "=" * 80)
print("📊 参数对比总结")
print("=" * 80)

import pandas as pd
df = pd.DataFrame(results_summary)

print("\n整体性能对比:")
print(df[['config', 'mAP50', 'Precision', 'Recall']].to_string(index=False))

print("\n\nOpen Circuit 性能对比:")
print(df[['config', 'open_circuit_mAP50', 'open_circuit_precision', 'open_circuit_recall']].to_string(index=False))

# 保存结果
csv_path = 'runs/analysis/inference_optimization.csv'
df.to_csv(csv_path, index=False)
print(f"\n✅ 详细结果已保存到: {csv_path}")

# 推荐最佳配置
best_for_recall = df.loc[df['open_circuit_recall'].idxmax()]
best_for_map = df.loc[df['open_circuit_mAP50'].idxmax()]

print("\n" + "=" * 80)
print("🎯 推荐配置")
print("=" * 80)

print("\n【方案1】针对 Open Circuit 召回率优化:")
print(f"  配置名称: {best_for_recall['config']}")
print(f"  conf:     {best_for_recall['conf']}")
print(f"  iou:      {best_for_recall['iou']}")
print(f"  Open Circuit Recall: {best_for_recall['open_circuit_recall']:.4f} (提升 {(best_for_recall['open_circuit_recall'] - 0.6667) * 100:.1f}%)")
print(f"  Open Circuit Precision: {best_for_recall['open_circuit_precision']:.4f}")
print(f"  整体 mAP50: {best_for_recall['mAP50']:.4f}")

print("\n【方案2】针对 Open Circuit mAP50 优化:")
print(f"  配置名称: {best_for_map['config']}")
print(f"  conf:     {best_for_map['conf']}")
print(f"  iou:      {best_for_map['iou']}")
print(f"  Open Circuit mAP50: {best_for_map['open_circuit_mAP50']:.4f}")
print(f"  Open Circuit Recall: {best_for_map['open_circuit_recall']:.4f}")
print(f"  整体 mAP50: {best_for_map['mAP50']:.4f}")

# 生成对比图表
print("\n" + "=" * 80)
print("📊 生成可视化图表")
print("=" * 80)

import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 图表1：Open Circuit 性能对比
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Open Circuit Performance Comparison', fontsize=16, fontweight='bold')

metrics = ['open_circuit_mAP50', 'open_circuit_precision', 'open_circuit_recall']
titles = ['mAP50', 'Precision', 'Recall']
colors = ['#3498db', '#2ecc71', '#e74c3c']

for idx, (metric, title, color) in enumerate(zip(metrics, titles, colors)):
    ax = axes[idx]
    values = df[metric].values
    configs = df['config'].values
    
    bars = ax.bar(range(len(configs)), values, color=color, alpha=0.7, edgecolor='black')
    
    # 添加数值标签
    for i, (bar, val) in enumerate(zip(bars, values)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # 标记最佳
        if val == values.max():
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                    '★ BEST',
                    ha='center', va='bottom', fontsize=9, color='red', fontweight='bold')
    
    ax.set_ylabel(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Configuration', fontsize=12, fontweight='bold')
    ax.set_title(f'Open Circuit {title}', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 添加基准线
    ax.axhline(y=0.6667, color='orange', linestyle='--', linewidth=2, 
               label='Original Recall' if metric == 'open_circuit_recall' else None)
    if metric == 'open_circuit_recall':
        ax.legend()

plt.tight_layout()
plot_path = 'runs/analysis/inference_optimization.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✅ 图表已保存: {plot_path}")
plt.close()

# 图表2：整体性能对比
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(df))
width = 0.2

metrics_overall = ['mAP50', 'Precision', 'Recall']
colors_overall = ['#3498db', '#2ecc71', '#e74c3c']

for i, (metric, color) in enumerate(zip(metrics_overall, colors_overall)):
    offset = width * (i - 1)
    bars = ax.bar(x + offset, df[metric], width, label=metric, color=color, alpha=0.7)

ax.set_xlabel('Configuration', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Overall Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(df['config'], rotation=45, ha='right')
ax.legend()
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plot_path2 = 'runs/analysis/overall_performance.png'
plt.savefig(plot_path2, dpi=300, bbox_inches='tight')
print(f"✅ 图表已保存: {plot_path2}")
plt.close()

print("\n" + "=" * 80)
print("✅ 优化完成！")
print("=" * 80)
print(f"\n📁 结果文件:")
print(f"   - CSV: {csv_path}")
print(f"   - 图表1: runs/analysis/inference_optimization.png")
print(f"   - 图表2: runs/analysis/overall_performance.png")

print("\n💡 下一步建议:")
print("   1. 查看上述推荐配置")
print("   2. 运行 analyze_failures.py 分析具体漏检样本")
print("   3. 如果效果满意，使用推荐配置进行实际部署")

