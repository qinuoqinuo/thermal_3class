# -*- coding: utf-8 -*-
"""
快速测试脚本 - 在测试集上评估模型性能
文件名: quick_test.py
"""

from ultralytics import YOLO
import yaml

# ============================================================================
# 配置区域
# ============================================================================
MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"  # 最佳模型路径
DATA_YAML = "data.yaml"  # 数据配置文件
DEVICE = "mps"  # 使用 Apple Silicon GPU

# ============================================================================
# 加载模型
# ============================================================================
print("=" * 80)
print("🚀 开始测试模型")
print("=" * 80)

model = YOLO(MODEL_PATH)
print(f"✅ 模型加载成功: {MODEL_PATH}")

# ============================================================================
# 在测试集上评估
# ============================================================================
print("\n" + "=" * 80)
print("📊 在测试集上评估...")
print("=" * 80)

results = model.val(
    data=DATA_YAML,
    split='test',        # 使用测试集
    batch=16,            # 批次大小
    imgsz=640,           # 图像大小
    device=DEVICE,       # 使用 MPS
    plots=True,          # 生成可视化图表
    save_json=True,      # 保存 JSON 结果
    save_hybrid=True,    # 保存混合结果
    conf=0.001,          # 置信度阈值（低阈值以计算完整 PR 曲线）
    iou=0.6,             # NMS IoU 阈值
    max_det=300,         # 每张图最多检测数
    verbose=True,        # 详细输出
    project='runs/test', # 保存目录
    name='test_results', # 实验名称
)

# ============================================================================
# 打印结果
# ============================================================================
print("\n" + "=" * 80)
print("📊 测试结果汇总")
print("=" * 80)

print(f"\n{'指标':<20} {'数值':>10}")
print("-" * 35)
print(f"{'mAP50':<20} {results.box.map50:.4f}")
print(f"{'mAP50-95':<20} {results.box.map:.4f}")
print(f"{'Precision':<20} {results.box.mp:.4f}")
print(f"{'Recall':<20} {results.box.mr:.4f}")

print("\n" + "=" * 80)
print("📊 各类别详细结果")
print("=" * 80)

# 读取类别名称
with open(DATA_YAML, 'r') as f:
    data_config = yaml.safe_load(f)
    class_names = data_config['names']

print(f"\n{'类别':<15} {'mAP50':>10} {'mAP50-95':>10} {'Precision':>10} {'Recall':>10}")
print("-" * 60)

# 修复：使用正确的属性名称
for i, class_name in enumerate(class_names):
    # 使用 ap50 和 ap 代替 map50_per_class 和 map_per_class
    print(f"{class_name:<15} "
          f"{results.box.ap50[i]:>10.4f} "
          f"{results.box.ap[i]:>10.4f} "
          f"{results.box.p[i]:>10.4f} "
          f"{results.box.r[i]:>10.4f}")

print("\n" + "=" * 80)
print("✅ 测试完成！")
print(f"📁 结果保存在: runs/test/test_results/")
print("=" * 80)

