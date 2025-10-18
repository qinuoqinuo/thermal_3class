# -*- coding: utf-8 -*-
"""
详细测试脚本 - 包含完整的性能分析和可视化
文件名: detailed_test.py
"""

from ultralytics import YOLO
import yaml
import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================================
# 配置区域
# ============================================================================
MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
DATA_YAML = "data.yaml"
DEVICE = "mps"
OUTPUT_DIR = "runs/test/detailed_results"

# 创建输出目录
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================================
# 加载模型和数据配置
# ============================================================================
print("=" * 80)
print("🚀 详细测试脚本")
print("=" * 80)

model = YOLO(MODEL_PATH)
print(f"✅ 模型加载成功: {MODEL_PATH}")

with open(DATA_YAML, 'r') as f:
    data_config = yaml.safe_load(f)
    class_names = data_config['names']

print(f"✅ 数据配置加载成功")
print(f"   类别数: {len(class_names)}")
print(f"   类别: {class_names}")

# ============================================================================
# 在测试集上评估
# ============================================================================
print("\n" + "=" * 80)
print("📊 在测试集上评估")
print("=" * 80)

results = model.val(
    data=DATA_YAML,
    split='test',
    batch=16,
    imgsz=640,
    device=DEVICE,
    plots=True,
    save_json=True,
    conf=0.001,
    iou=0.6,
    max_det=300,
    verbose=True,
    project='runs/test',
    name='detailed_results',
)

# ============================================================================
# 保存详细结果
# ============================================================================
print("\n" + "=" * 80)
print("📊 保存详细结果")
print("=" * 80)

# 整体指标
overall_metrics = {
    'mAP50': float(results.box.map50),
    'mAP50-95': float(results.box.map),
    'Precision': float(results.box.mp),
    'Recall': float(results.box.mr),
    'F1': float(2 * results.box.mp * results.box.mr / (results.box.mp + results.box.mr + 1e-6)),
}

# 各类别指标
per_class_metrics = []
for i, class_name in enumerate(class_names):
    precision = float(results.box.p[i])
    recall = float(results.box.r[i])
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    
    per_class_metrics.append({
        'class': class_name,
        'mAP50': float(results.box.ap50[i]),
        'mAP50-95': float(results.box.ap[i]),
        'Precision': precision,
        'Recall': recall,
        'F1': f1,
    })

# 保存为 JSON
results_dict = {
    'overall': overall_metrics,
    'per_class': per_class_metrics,
    'model_path': MODEL_PATH,
}

json_path = os.path.join(OUTPUT_DIR, 'test_results.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(results_dict, f, indent=4, ensure_ascii=False)
print(f"✅ JSON 结果已保存: {json_path}")

# 保存为 CSV
df = pd.DataFrame(per_class_metrics)
csv_path = os.path.join(OUTPUT_DIR, 'test_results.csv')
df.to_csv(csv_path, index=False, encoding='utf-8')
print(f"✅ CSV 结果已保存: {csv_path}")

# ============================================================================
# 生成可视化图表
# ============================================================================
print("\n" + "=" * 80)
print("📊 生成可视化图表")
print("=" * 80)

# 图表 1: 各类别性能对比
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Test Set Performance by Class', fontsize=16, fontweight='bold')

metrics_to_plot = ['mAP50', 'mAP50-95', 'Precision', 'Recall']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

for idx, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
    ax = axes[idx // 2, idx % 2]
    values = [m[metric] for m in per_class_metrics]
    bars = ax.bar(class_names, values, color=color, alpha=0.7, edgecolor='black')
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_title(f'{metric} by Class', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # 添加整体平均线
    overall_val = overall_metrics.get(metric, 0)
    ax.axhline(y=overall_val, color='red', linestyle='--', 
               linewidth=2, label=f'Overall: {overall_val:.3f}')
    ax.legend()

plt.tight_layout()
plot1_path = os.path.join(OUTPUT_DIR, 'performance_by_class.png')
plt.savefig(plot1_path, dpi=300, bbox_inches='tight')
print(f"✅ 图表已保存: {plot1_path}")
plt.close()

# 图表 2: 雷达图
fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection='polar')

angles = np.linspace(0, 2 * np.pi, len(class_names), endpoint=False).tolist()
angles += angles[:1]

metrics_radar = ['mAP50', 'mAP50-95', 'Precision', 'Recall']
colors_radar = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

for metric, color in zip(metrics_radar, colors_radar):
    values = [m[metric] for m in per_class_metrics]
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, label=metric, color=color)
    ax.fill(angles, values, alpha=0.15, color=color)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(class_names, fontsize=12)
ax.set_ylim(0, 1)
ax.set_title('Performance Radar Chart', fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
ax.grid(True)

plt.tight_layout()
plot2_path = os.path.join(OUTPUT_DIR, 'performance_radar.png')
plt.savefig(plot2_path, dpi=300, bbox_inches='tight')
print(f"✅ 图表已保存: {plot2_path}")
plt.close()

# ============================================================================
# 打印结果
# ============================================================================
print("\n" + "=" * 80)
print("📊 测试结果汇总")
print("=" * 80)

print(f"\n{'指标':<20} {'数值':>10}")
print("-" * 35)
for metric, value in overall_metrics.items():
    print(f"{metric:<20} {value:>10.4f}")

print("\n" + "=" * 80)
print("📊 各类别详细结果")
print("=" * 80)

print(f"\n{'类别':<15} {'mAP50':>10} {'mAP50-95':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print("-" * 70)

for m in per_class_metrics:
    print(f"{m['class']:<15} "
          f"{m['mAP50']:>10.4f} "
          f"{m['mAP50-95']:>10.4f} "
          f"{m['Precision']:>10.4f} "
          f"{m['Recall']:>10.4f} "
          f"{m['F1']:>10.4f}")

print("\n" + "=" * 80)
print("✅ 测试完成！")
print(f"📁 结果保存在: {OUTPUT_DIR}")
print("=" * 80)

# ============================================================================
# 生成 Markdown 报告
# ============================================================================
markdown_path = os.path.join(OUTPUT_DIR, 'test_report.md')
with open(markdown_path, 'w', encoding='utf-8') as f:
    f.write("# 模型测试报告\n\n")
    f.write(f"**模型路径**: `{MODEL_PATH}`\n\n")
    f.write(f"**数据配置**: `{DATA_YAML}`\n\n")
    
    f.write("## 整体性能\n\n")
    f.write("| 指标 | 数值 |\n")
    f.write("|------|------|\n")
    for metric, value in overall_metrics.items():
        f.write(f"| {metric} | {value:.4f} |\n")
    
    f.write("\n## 各类别详细结果\n\n")
    f.write("| 类别 | mAP50 | mAP50-95 | Precision | Recall | F1 |\n")
    f.write("|------|-------|----------|-----------|--------|----|\n")
    for m in per_class_metrics:
        f.write(f"| {m['class']} | {m['mAP50']:.4f} | {m['mAP50-95']:.4f} | "
                f"{m['Precision']:.4f} | {m['Recall']:.4f} | {m['F1']:.4f} |\n")
    
    f.write("\n## 可视化结果\n\n")
    f.write("![性能对比](performance_by_class.png)\n\n")
    f.write("![雷达图](performance_radar.png)\n")

print(f"✅ Markdown 报告已保存: {markdown_path}")

