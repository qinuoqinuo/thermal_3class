# -*- coding: utf-8 -*-
"""
评估优化后的模型性能
"""

from ultralytics import YOLO
import yaml
from pathlib import Path
import cv2
import numpy as np
import json
from tqdm import tqdm

MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
TEST_IMAGES_DIR = "/Volumes/Untitled/ML/thermal_3class/test/images"
TEST_LABELS_DIR = "/Volumes/Untitled/ML/thermal_3class/test/labels"

model = YOLO(MODEL_PATH)

# 读取类别名称
with open("data.yaml", 'r') as f:
    data_config = yaml.safe_load(f)
class_names = data_config['names']

print("=" * 80)
print("📊 评估优化后的模型性能")
print("=" * 80)
print(f"类别: {class_names}")

def load_yolo_labels(label_path, img_shape):
    """加载YOLO格式标签"""
    if not label_path.exists():
        return []
    
    h, w = img_shape[:2]
    labels = []
    
    try:
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    
                    x1 = (x_center - width / 2) * w
                    y1 = (y_center - height / 2) * h
                    x2 = (x_center + width / 2) * w
                    y2 = (y_center + height / 2) * h
                    
                    labels.append({
                        'class': cls,
                        'class_name': class_names[cls],
                        'bbox': [x1, y1, x2, y2],
                    })
    except Exception as e:
        print(f"⚠️ 读取标签失败 {label_path}: {e}")
    
    return labels

def calculate_iou(box1, box2):
    """计算IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def evaluate_with_conf(conf_threshold, iou_threshold=0.6):
    """使用指定的置信度阈值评估模型"""
    
    test_images_dir = Path(TEST_IMAGES_DIR)
    test_labels_dir = Path(TEST_LABELS_DIR)
    
    test_images = [img for img in test_images_dir.glob("*.jpg") if not img.name.startswith("._")]
    test_images += [img for img in test_images_dir.glob("*.png") if not img.name.startswith("._")]
    
    # 每个类别的统计
    stats = {cls_name: {
        'tp': 0,  # True Positive
        'fp': 0,  # False Positive
        'fn': 0,  # False Negative (漏检)
        'total_gt': 0,  # 真实标签总数
        'total_pred': 0,  # 预测总数
    } for cls_name in class_names}
    
    for img_path in tqdm(test_images, desc=f"评估 (conf={conf_threshold})"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img_shape = img.shape
        
        # 读取真实标签
        label_path = test_labels_dir / f"{img_path.stem}.txt"
        gt_labels = load_yolo_labels(label_path, img_shape)
        
        # 预测
        results = model.predict(
            source=str(img_path),
            conf=conf_threshold,
            iou=iou_threshold,
            device="mps",
            verbose=False,
        )
        
        # 获取预测结果
        pred_boxes = []
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_idx = int(box.cls)
                pred_boxes.append({
                    'class': cls_idx,
                    'class_name': class_names[cls_idx],
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),
                    'conf': float(box.conf),
                })
        
        # 按类别匹配
        for cls_idx, cls_name in enumerate(class_names):
            gt_cls = [lb for lb in gt_labels if lb['class'] == cls_idx]
            pred_cls = [pb for pb in pred_boxes if pb['class'] == cls_idx]
            
            stats[cls_name]['total_gt'] += len(gt_cls)
            stats[cls_name]['total_pred'] += len(pred_cls)
            
            matched_gt = set()
            matched_pred = set()
            
            # 匹配预测和真实标签
            for i, gt in enumerate(gt_cls):
                best_iou = 0
                best_pred_idx = -1
                
                for j, pred in enumerate(pred_cls):
                    if j in matched_pred:
                        continue
                    iou = calculate_iou(gt['bbox'], pred['bbox'])
                    if iou >= 0.5 and iou > best_iou:
                        best_iou = iou
                        best_pred_idx = j
                
                if best_pred_idx >= 0:
                    matched_gt.add(i)
                    matched_pred.add(best_pred_idx)
                    stats[cls_name]['tp'] += 1
            
            # 漏检
            stats[cls_name]['fn'] += len(gt_cls) - len(matched_gt)
            
            # 误检
            stats[cls_name]['fp'] += len(pred_cls) - len(matched_pred)
    
    return stats

def print_metrics(stats, conf_threshold):
    """打印评估指标"""
    print(f"\n{'=' * 80}")
    print(f"📊 置信度阈值: {conf_threshold}")
    print(f"{'=' * 80}")
    
    overall_tp = 0
    overall_fp = 0
    overall_fn = 0
    
    for cls_name, cls_stats in stats.items():
        tp = cls_stats['tp']
        fp = cls_stats['fp']
        fn = cls_stats['fn']
        total_gt = cls_stats['total_gt']
        
        overall_tp += tp
        overall_fp += fp
        overall_fn += fn
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\n📌 {cls_name}:")
        print(f"   真实标签: {total_gt}")
        print(f"   正确检测: {tp}")
        print(f"   漏检: {fn}")
        print(f"   误检: {fp}")
        print(f"   Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"   Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"   F1 Score:  {f1:.4f}")
    
    # 总体指标
    overall_precision = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    overall_recall = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall) if (overall_precision + overall_recall) > 0 else 0
    
    print(f"\n{'=' * 80}")
    print(f"🎯 总体性能:")
    print(f"   Precision: {overall_precision:.4f} ({overall_precision*100:.2f}%)")
    print(f"   Recall:    {overall_recall:.4f} ({overall_recall*100:.2f}%)")
    print(f"   F1 Score:  {overall_f1:.4f}")
    print(f"   总误检数: {overall_fp}")
    print(f"   总漏检数: {overall_fn}")
    print(f"{'=' * 80}")
    
    return {
        'precision': overall_precision,
        'recall': overall_recall,
        'f1': overall_f1,
        'fp': overall_fp,
        'fn': overall_fn,
    }

# 测试不同的置信度阈值
print("\n🔍 测试不同的置信度阈值...")

conf_thresholds = [0.001, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
results_summary = []

for conf in conf_thresholds:
    stats = evaluate_with_conf(conf)
    metrics = print_metrics(stats, conf)
    results_summary.append({
        'conf': conf,
        **metrics
    })

# 找到最佳配置
print("\n" + "=" * 80)
print("🏆 最佳配置推荐")
print("=" * 80)

# 按F1分数排序
best_f1 = max(results_summary, key=lambda x: x['f1'])
print(f"\n🥇 最高F1分数:")
print(f"   置信度阈值: {best_f1['conf']}")
print(f"   Precision: {best_f1['precision']:.4f}")
print(f"   Recall: {best_f1['recall']:.4f}")
print(f"   F1 Score: {best_f1['f1']:.4f}")
print(f"   误检数: {best_f1['fp']}")
print(f"   漏检数: {best_f1['fn']}")

# 按Precision排序（如果你更关心准确率）
best_precision = max(results_summary, key=lambda x: x['precision'])
print(f"\n🎯 最高Precision:")
print(f"   置信度阈值: {best_precision['conf']}")
print(f"   Precision: {best_precision['precision']:.4f}")
print(f"   Recall: {best_precision['recall']:.4f}")
print(f"   F1 Score: {best_precision['f1']:.4f}")
print(f"   误检数: {best_precision['fp']}")

# 按Recall排序（如果你更关心召回率）
best_recall = max(results_summary, key=lambda x: x['recall'])
print(f"\n🔍 最高Recall:")
print(f"   置信度阈值: {best_recall['conf']}")
print(f"   Precision: {best_recall['precision']:.4f}")
print(f"   Recall: {best_recall['recall']:.4f}")
print(f"   F1 Score: {best_recall['f1']:.4f}")
print(f"   漏检数: {best_recall['fn']}")

# 保存结果
output_dir = Path("runs/evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

with open(output_dir / "conf_threshold_comparison.json", 'w') as f:
    json.dump(results_summary, f, indent=4)

print(f"\n✅ 详细结果保存在: {output_dir}/conf_threshold_comparison.json")

# 生成配置建议
print("\n" + "=" * 80)
print("💡 配置建议")
print("=" * 80)

print(f"\n根据你的应用场景选择:")
print(f"\n1️⃣ 平衡模式（推荐）:")
print(f"   conf = {best_f1['conf']}")
print(f"   适用于：一般检测任务，追求平衡")

print(f"\n2️⃣ 高精度模式:")
print(f"   conf = {best_precision['conf']}")
print(f"   适用于：不能容忍误检，宁可漏检")

print(f"\n3️⃣ 高召回模式:")
print(f"   conf = {best_recall['conf']}")
print(f"   适用于：不能漏检，可以容忍一些误检")

print("\n" + "=" * 80)
print("✅ 评估完成！")
print("=" * 80)

