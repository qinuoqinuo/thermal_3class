# -*- coding: utf-8 -*-
"""
方案D：分析漏检样本 - 无需训练（修复版）
文件名: analyze_failures.py
"""

from ultralytics import YOLO
import yaml
from pathlib import Path
import cv2
import numpy as np
import json
from tqdm import tqdm
import os

MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
DATA_YAML = "data.yaml"

model = YOLO(MODEL_PATH)

# 读取配置
with open(DATA_YAML, 'r') as f:
    data_config = yaml.safe_load(f)

print("=" * 80)
print("🔍 方案D：漏检样本分析")
print("=" * 80)

# 打印data.yaml内容以便调试
print("\n📄 data.yaml 配置:")
print(f"  train: {data_config.get('train', 'N/A')}")
print(f"  val: {data_config.get('val', 'N/A')}")
print(f"  test: {data_config.get('test', 'N/A')}")
print(f"  nc: {data_config.get('nc', 'N/A')}")
print(f"  names: {data_config.get('names', 'N/A')}")

# 智能解析测试集路径
test_path = data_config.get('test', '')
class_names = data_config['names']

# 尝试多种路径解析方式
possible_paths = []

if test_path:
    # 方式1: 直接使用配置中的路径
    possible_paths.append(Path(test_path))
    
    # 方式2: 如果路径包含 /images/test，提取基础路径
    if '/images/test' in test_path:
        base_path = test_path.split('/images/test')[0]
        possible_paths.append(Path(base_path) / 'images' / 'test')
    
    # 方式3: 如果是相对路径，尝试从当前目录
    if not test_path.startswith('/'):
        possible_paths.append(Path.cwd() / test_path)
        possible_paths.append(Path.cwd() / test_path.replace('/images/test', '') / 'images' / 'test')

# 方式4: 尝试常见的数据集结构
common_structures = [
    Path('dataset/images/test'),
    Path('data/images/test'),
    Path('datasets/images/test'),
    Path('test/images'),
    Path('images/test'),
]
possible_paths.extend(common_structures)

# 查找存在的路径
test_images_dir = None
test_labels_dir = None

print("\n🔍 搜索测试集路径...")
for path in possible_paths:
    print(f"  尝试: {path}")
    if path.exists() and path.is_dir():
        # 检查是否有图像文件
        images = list(path.glob('*.jpg')) + list(path.glob('*.png'))
        if len(images) > 0:
            test_images_dir = path
            # 推断标签路径
            test_labels_dir = path.parent.parent / 'labels' / 'test'
            if not test_labels_dir.exists():
                test_labels_dir = path.parent / 'labels'
            if not test_labels_dir.exists():
                test_labels_dir = path.parent.parent / 'labels' / path.name
            
            print(f"  ✅ 找到: {test_images_dir}")
            print(f"     标签: {test_labels_dir}")
            break

# 如果还是找不到，让用户手动指定
if test_images_dir is None:
    print("\n❌ 自动搜索失败！")
    print("\n请手动指定测试集图像目录的路径。")
    print("例如: dataset/images/test 或 /absolute/path/to/images/test")
    
    manual_path = input("\n请输入测试集图像目录路径: ").strip()
    
    if manual_path:
        test_images_dir = Path(manual_path)
        if not test_images_dir.exists():
            print(f"❌ 路径不存在: {test_images_dir}")
            exit(1)
        
        # 推断标签路径
        test_labels_dir = test_images_dir.parent.parent / 'labels' / test_images_dir.name
        if not test_labels_dir.exists():
            test_labels_dir = test_images_dir.parent / 'labels'
        
        print(f"✅ 使用路径: {test_images_dir}")
        print(f"   标签路径: {test_labels_dir}")
    else:
        print("❌ 未指定路径，退出")
        exit(1)

# 获取测试图像
test_images = list(test_images_dir.glob('*.jpg')) + list(test_images_dir.glob('*.png'))
print(f"\n✅ 找到 {len(test_images)} 张测试图像")

if len(test_images) == 0:
    print("❌ 错误：测试集为空！")
    exit(1)

# 检查标签目录
if not test_labels_dir.exists():
    print(f"⚠️ 警告：标签目录不存在: {test_labels_dir}")
    print("将假设所有图像都没有标签")

# 创建输出目录
output_dir = "runs/analysis/failures"
os.makedirs(output_dir, exist_ok=True)
os.makedirs(f"{output_dir}/images", exist_ok=True)
os.makedirs(f"{output_dir}/images/missed", exist_ok=True)
os.makedirs(f"{output_dir}/images/low_conf", exist_ok=True)
os.makedirs(f"{output_dir}/images/false_positive", exist_ok=True)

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
                    
                    # 转换为xyxy格式
                    x1 = (x_center - width / 2) * w
                    y1 = (y_center - height / 2) * h
                    x2 = (x_center + width / 2) * w
                    y2 = (y_center + height / 2) * h
                    
                    labels.append({
                        'class': cls,
                        'bbox': [x1, y1, x2, y2],
                    })
    except Exception as e:
        print(f"⚠️ 读取标签文件失败 {label_path}: {e}")
    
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

# 分析每张图像
print("\n开始分析...")

open_circuit_idx = class_names.index('open_circuit')
analysis_results = {
    'total_images': len(test_images),
    'total_gt_open_circuit': 0,
    'detected_open_circuit': 0,
    'missed_open_circuit': 0,
    'false_positives': 0,
    'missed_samples': [],
    'low_confidence_samples': [],
    'false_positive_samples': [],
}

for img_path in tqdm(test_images, desc="分析图像"):
    # 读取图像
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"⚠️ 警告：无法读取图像 {img_path}")
        continue
    
    img_shape = img.shape
    
    # 读取真实标签
    label_path = test_labels_dir / f"{img_path.stem}.txt"
    gt_labels = load_yolo_labels(label_path, img_shape)
    
    # 统计 open_circuit 真实标签
    gt_open_circuits = [lb for lb in gt_labels if lb['class'] == open_circuit_idx]
    analysis_results['total_gt_open_circuit'] += len(gt_open_circuits)
    
    # 预测
    results = model.predict(
        source=str(img_path),
        conf=0.001,
        iou=0.6,
        device="mps",
        verbose=False,
    )
    
    # 获取预测结果
    pred_boxes = []
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            pred_boxes.append({
                'class': int(box.cls),
                'bbox': box.xyxy[0].cpu().numpy().tolist(),
                'conf': float(box.conf),
            })
    
    # 筛选 open_circuit 预测
    pred_open_circuits = [pb for pb in pred_boxes if pb['class'] == open_circuit_idx]
    
    # 匹配真实标签和预测
    matched_gt = set()
    matched_pred = set()
    
    for i, gt in enumerate(gt_open_circuits):
        best_iou = 0
        best_pred_idx = -1
        
        for j, pred in enumerate(pred_open_circuits):
            if j in matched_pred:
                continue
            iou = calculate_iou(gt['bbox'], pred['bbox'])
            if iou >= 0.5 and iou > best_iou:
                best_iou = iou
                best_pred_idx = j
        
        if best_pred_idx >= 0:
            matched_gt.add(i)
            matched_pred.add(best_pred_idx)
            analysis_results['detected_open_circuit'] += 1
            
            pred = pred_open_circuits[best_pred_idx]
            
            # 记录低置信度检测
            if pred['conf'] < 0.5:
                analysis_results['low_confidence_samples'].append({
                    'image': img_path.name,
                    'confidence': pred['conf'],
                    'bbox': pred['bbox'],
                    'iou': best_iou,
                })
                
                # 可视化低置信度检测
                img_vis = img.copy()
                x1, y1, x2, y2 = map(int, pred['bbox'])
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(img_vis, f"LOW CONF: {pred['conf']:.3f}", (x1, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                
                # 绘制真实框
                gx1, gy1, gx2, gy2 = map(int, gt['bbox'])
                cv2.rectangle(img_vis, (gx1, gy1), (gx2, gy2), (0, 255, 0), 2)
                cv2.putText(img_vis, "GT", (gx1, gy1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                output_path = f"{output_dir}/images/low_conf/{img_path.name}"
                cv2.imwrite(output_path, img_vis)
    
    # 记录漏检
    missed_indices = set(range(len(gt_open_circuits))) - matched_gt
    if missed_indices:
        analysis_results['missed_open_circuit'] += len(missed_indices)
        
        for idx in missed_indices:
            gt = gt_open_circuits[idx]
            
            # 计算框的大小
            bbox_width = gt['bbox'][2] - gt['bbox'][0]
            bbox_height = gt['bbox'][3] - gt['bbox'][1]
            bbox_area = bbox_width * bbox_height
            img_area = img_shape[0] * img_shape[1]
            relative_area = bbox_area / img_area
            
            analysis_results['missed_samples'].append({
                'image': img_path.name,
                'bbox': gt['bbox'],
                'bbox_width': bbox_width,
                'bbox_height': bbox_height,
                'relative_area': relative_area,
                'img_path': str(img_path),
            })
            
            # 可视化漏检样本
            img_vis = img.copy()
            x1, y1, x2, y2 = map(int, gt['bbox'])
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(img_vis, "MISSED", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(img_vis, f"Size: {bbox_width:.0f}x{bbox_height:.0f}", (x1, y2+20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
            output_path = f"{output_dir}/images/missed/{img_path.name}"
            cv2.imwrite(output_path, img_vis)
    
    # 记录误检
    false_positive_indices = set(range(len(pred_open_circuits))) - matched_pred
    if false_positive_indices:
        analysis_results['false_positives'] += len(false_positive_indices)
        
        for idx in false_positive_indices:
            pred = pred_open_circuits[idx]
            analysis_results['false_positive_samples'].append({
                'image': img_path.name,
                'confidence': pred['conf'],
                'bbox': pred['bbox'],
            })
            
            # 可视化误检
            img_vis = img.copy()
            x1, y1, x2, y2 = map(int, pred['bbox'])
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(img_vis, f"FALSE POS: {pred['conf']:.3f}", (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            output_path = f"{output_dir}/images/false_positive/{img_path.name}"
            cv2.imwrite(output_path, img_vis)

# 计算统计指标
precision = analysis_results['detected_open_circuit'] / (
    analysis_results['detected_open_circuit'] + analysis_results['false_positives']
) if (analysis_results['detected_open_circuit'] + analysis_results['false_positives']) > 0 else 0

recall = analysis_results['detected_open_circuit'] / analysis_results['total_gt_open_circuit'] if analysis_results['total_gt_open_circuit'] > 0 else 0

f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

# 打印结果
print("\n" + "=" * 80)
print("📊 Open Circuit 检测分析结果")
print("=" * 80)

print(f"\n总体统计:")
print(f"  测试图像数量: {analysis_results['total_images']}")
print(f"  真实 Open Circuit 数量: {analysis_results['total_gt_open_circuit']}")
print(f"  正确检测数量: {analysis_results['detected_open_circuit']}")
print(f"  漏检数量: {analysis_results['missed_open_circuit']}")
print(f"  误检数量: {analysis_results['false_positives']}")

print(f"\n性能指标:")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")
if analysis_results['total_gt_open_circuit'] > 0:
    print(f"  漏检率:    {analysis_results['missed_open_circuit'] / analysis_results['total_gt_open_circuit']:.2%}")

print(f"\n低置信度检测:")
print(f"  数量: {len(analysis_results['low_confidence_samples'])}")
if analysis_results['low_confidence_samples']:
    avg_conf = np.mean([s['confidence'] for s in analysis_results['low_confidence_samples']])
    min_conf = min([s['confidence'] for s in analysis_results['low_confidence_samples']])
    max_conf = max([s['confidence'] for s in analysis_results['low_confidence_samples']])
    print(f"  平均置信度: {avg_conf:.4f}")
    print(f"  最低置信度: {min_conf:.4f}")
    print(f"  最高置信度: {max_conf:.4f}")

# 分析漏检样本的特征
if analysis_results['missed_samples']:
    print(f"\n漏检样本分析:")
    areas = [s['relative_area'] for s in analysis_results['missed_samples']]
    widths = [s['bbox_width'] for s in analysis_results['missed_samples']]
    heights = [s['bbox_height'] for s in analysis_results['missed_samples']]
    
    print(f"  平均相对面积: {np.mean(areas):.4f} ({np.mean(areas)*100:.2f}% of image)")
    print(f"  平均宽度: {np.mean(widths):.1f} px")
    print(f"  平均高度: {np.mean(heights):.1f} px")
    print(f"  最小面积: {np.min(areas):.4f}")
    print(f"  最大面积: {np.max(areas):.4f}")

# 保存详细结果
with open(f"{output_dir}/analysis_results.json", 'w', encoding='utf-8') as f:
    json.dump(analysis_results, f, indent=4, ensure_ascii=False, default=str)

print(f"\n✅ 分析完成！")
print(f"📁 详细结果保存在: {output_dir}/")
print(f"📁 漏检样本图像: {output_dir}/images/missed/ ({len(analysis_results['missed_samples'])} 张)")
print(f"📁 低置信度检测: {output_dir}/images/low_conf/ ({len(analysis_results['low_confidence_samples'])} 张)")
print(f"📁 误检样本: {output_dir}/images/false_positive/ ({len(analysis_results['false_positive_samples'])} 张)")

# 生成改进建议
print("\n" + "=" * 80)
print("📝 改进建议")
print("=" * 80)

if analysis_results['missed_open_circuit'] > 0:
    print(f"\n1. 发现 {analysis_results['missed_open_circuit']} 个漏检样本")
    print(f"   建议：查看 {output_dir}/images/missed/ 中的漏检图像")
    
    if analysis_results['missed_samples']:
        avg_area = np.mean([s['relative_area'] for s in analysis_results['missed_samples']])
        if avg_area < 0.01:
            print(f"   ⚠️ 漏检目标平均面积很小 ({avg_area*100:.2f}%)")
            print(f"      可能原因：小目标检测能力不足")
            print(f"      建议：使用更大的输入尺寸（如 imgsz=1280）或多尺度训练")
        else:
            print(f"   ℹ️ 漏检目标平均面积正常 ({avg_area*100:.2f}%)")
            print(f"      可能原因：特征不明显或样本不足")
            print(f"      建议：增加训练样本或降低置信度阈值")

if len(analysis_results['low_confidence_samples']) > 0:
    print(f"\n2. 发现 {len(analysis_results['low_confidence_samples'])} 个低置信度检测")
    avg_conf = np.mean([s['confidence'] for s in analysis_results['low_confidence_samples']])
    print(f"   平均置信度: {avg_conf:.4f}")
    print(f"   建议：将置信度阈值降低到 {avg_conf * 0.8:.4f} 可能提高召回率")

if analysis_results['false_positives'] > 0:
    print(f"\n3. 发现 {analysis_results['false_positives']} 个误检")
    if analysis_results['false_positive_samples']:
        avg_fp_conf = np.mean([s['confidence'] for s in analysis_results['false_positive_samples']])
        print(f"   平均误检置信度: {avg_fp_conf:.4f}")
        if avg_fp_conf < 0.3:
            print(f"   ✅ 误检置信度较低，提高阈值即可减少误检")
        else:
            print(f"   ⚠️ 误检置信度较高，可能需要增加负样本训练")

print(f"\n💡 快速改进方案：")
print(f"   1. ✅ 已完成漏检分析，查看可视化图像了解问题")
print(f"   2. 🔧 运行 optimize_inference.py 找到最佳推理参数")
print(f"   3. 📊 根据分析结果决定是否需要重新训练")

print("\n" + "=" * 80)
print("✅ 分析完成！")
print("=" * 80)

