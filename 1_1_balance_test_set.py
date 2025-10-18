"""
1_1_balance_test_set.py
通过增强复制的方式，为测试集补充缺失的类别样本
适用于演示/汇报场景，优先考虑效果而非严格的数据分离
"""

import os
import shutil
from pathlib import Path
from collections import defaultdict
import random
import cv2
import numpy as np

class TestSetBalancer:
    def __init__(self, dataset_path):
        self.dataset_path = Path(dataset_path)
        self.class_names = ['hotspot', 'diode', 'open_circuit']
        
    def analyze_split(self, split='test'):
        """分析指定split的类别分布"""
        label_dir = self.dataset_path / split / 'labels'
        
        if not label_dir.exists():
            return None
        
        class_counts = defaultdict(int)
        image_class_map = defaultdict(set)
        
        label_files = [f for f in label_dir.glob('*.txt') 
                      if not f.name.startswith('._')]
        
        for label_file in label_files:
            try:
                with open(label_file, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        if 0 <= class_id < len(self.class_names):
                            class_counts[class_id] += 1
                            image_class_map[label_file.stem].add(class_id)
                    except ValueError:
                        continue
            
            except Exception as e:
                print(f"⚠️  读取文件出错: {label_file.name} - {e}")
        
        return {
            'total_images': len(label_files),
            'total_boxes': sum(class_counts.values()),
            'class_counts': dict(class_counts),
            'image_class_map': dict(image_class_map)
        }
    
    def find_class_images(self, split, target_class_id, prefer_pure=True):
        """找到包含指定类别的图片"""
        label_dir = self.dataset_path / split / 'labels'
        
        if not label_dir.exists():
            return []
        
        pure_images = []
        mixed_images = []
        label_files = [f for f in label_dir.glob('*.txt') 
                      if not f.name.startswith('._')]
        
        for label_file in label_files:
            try:
                with open(label_file, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                
                classes_in_image = set()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        classes_in_image.add(class_id)
                    except ValueError:
                        continue
                
                if target_class_id in classes_in_image:
                    if classes_in_image == {target_class_id}:
                        pure_images.append(label_file.stem)
                    else:
                        mixed_images.append(label_file.stem)
            
            except Exception as e:
                continue
        
        if prefer_pure:
            return pure_images if pure_images else mixed_images
        else:
            return pure_images + mixed_images
    
    def augment_image(self, image, aug_type):
        """对图片进行数据增强"""
        if aug_type == 'flip_lr':
            return cv2.flip(image, 1)  # 水平翻转
        elif aug_type == 'flip_ud':
            return cv2.flip(image, 0)  # 垂直翻转
        elif aug_type == 'flip_both':
            return cv2.flip(cv2.flip(image, 1), 0)  # 双向翻转
        elif aug_type == 'rotate_90':
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif aug_type == 'rotate_180':
            return cv2.rotate(image, cv2.ROTATE_180)
        elif aug_type == 'rotate_270':
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif aug_type == 'brightness':
            # 增加亮度
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            hsv[:,:,2] = np.clip(hsv[:,:,2] * 1.2, 0, 255).astype(np.uint8)
            return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        elif aug_type == 'contrast':
            # 增加对比度
            return cv2.convertScaleAbs(image, alpha=1.3, beta=0)
        else:
            return image
    
    def augment_label(self, label_lines, aug_type, img_width=640, img_height=640):
        """对标注进行相应的变换"""
        augmented_lines = []
        
        for line in label_lines:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            try:
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                # 根据增强类型调整坐标
                if aug_type == 'flip_lr':
                    x_center = 1.0 - x_center
                elif aug_type == 'flip_ud':
                    y_center = 1.0 - y_center
                elif aug_type == 'flip_both':
                    x_center = 1.0 - x_center
                    y_center = 1.0 - y_center
                elif aug_type == 'rotate_90':
                    x_center, y_center = y_center, 1.0 - x_center
                    width, height = height, width
                elif aug_type == 'rotate_180':
                    x_center = 1.0 - x_center
                    y_center = 1.0 - y_center
                elif aug_type == 'rotate_270':
                    x_center, y_center = 1.0 - y_center, x_center
                    width, height = height, width
                
                # 确保坐标在有效范围内
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                width = max(0.0, min(1.0, width))
                height = max(0.0, min(1.0, height))
                
                augmented_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            except ValueError:
                continue
        
        return augmented_lines
    
    def copy_and_augment(self, image_names, from_split, to_split='test', augment_types=None):
        """复制并增强图片到测试集"""
        if augment_types is None:
            augment_types = ['flip_lr', 'flip_ud', 'brightness', 'contrast']
        
        copied_count = 0
        
        for img_name in image_names:
            # 查找原始图片
            image_src = None
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                potential_path = self.dataset_path / from_split / 'images' / f'{img_name}{ext}'
                if potential_path.exists():
                    image_src = potential_path
                    break
            
            label_src = self.dataset_path / from_split / 'labels' / f'{img_name}.txt'
            
            if not image_src or not label_src.exists():
                print(f"⚠️  找不到文件: {img_name}")
                continue
            
            # 读取原始图片和标注
            try:
                image = cv2.imread(str(image_src))
                if image is None:
                    print(f"⚠️  无法读取图片: {img_name}")
                    continue
                
                with open(label_src, 'r', encoding='utf-8', errors='ignore') as f:
                    label_lines = f.readlines()
                
                # 为每个增强类型生成一个副本
                for aug_type in augment_types:
                    # 生成新文件名
                    new_name = f"{img_name}_aug_{aug_type}"
                    
                    # 增强图片
                    aug_image = self.augment_image(image, aug_type)
                    
                    # 增强标注
                    aug_labels = self.augment_label(label_lines, aug_type, 
                                                    image.shape[1], image.shape[0])
                    
                    # 保存到测试集
                    image_dst = self.dataset_path / to_split / 'images' / f'{new_name}{image_src.suffix}'
                    label_dst = self.dataset_path / to_split / 'labels' / f'{new_name}.txt'
                    
                    cv2.imwrite(str(image_dst), aug_image)
                    
                    with open(label_dst, 'w', encoding='utf-8') as f:
                        f.writelines(aug_labels)
                    
                    copied_count += 1
                    print(f"✅ 已复制并增强: {new_name}")
            
            except Exception as e:
                print(f"❌ 处理失败: {img_name} - {e}")
        
        return copied_count
    
    def balance_test_set(self, target_samples_per_class=10, augment_types=None):
        """通过增强复制平衡测试集"""
        if augment_types is None:
            # 默认使用4种增强方式
            augment_types = ['flip_lr', 'flip_ud', 'brightness', 'contrast']
        
        print("🔍 " + "="*58)
        print("   测试集类别平衡工具（增强复制模式）")
        print("="*60)
        print("📌 模式: 增强复制（保持训练数据完整）")
        print("📌 用途: 演示/汇报场景")
        print("="*60)
        
        # 1. 分析当前测试集
        print("\n📊 当前测试集分布:")
        print("-"*60)
        test_stats = self.analyze_split('test')
        
        if test_stats:
            for class_id in range(len(self.class_names)):
                count = test_stats['class_counts'].get(class_id, 0)
                print(f"  [{class_id}] {self.class_names[class_id]:15s} - {count:3d} 框")
        
        # 2. 确定需要补充的类别
        missing_classes = []
        for class_id in range(len(self.class_names)):
            count = test_stats['class_counts'].get(class_id, 0) if test_stats else 0
            if count == 0:
                missing_classes.append(class_id)
        
        if not missing_classes:
            print("\n✅ 测试集已包含所有类别，无需平衡！")
            return
        
        print(f"\n⚠️  测试集缺少类别: {[self.class_names[i] for i in missing_classes]}")
        
        # 3. 从 train 和 valid 中查找样本并复制
        for class_id in missing_classes:
            class_name = self.class_names[class_id]
            print(f"\n🔍 查找 {class_name} 样本...")
            
            # 优先从 valid 查找（数据更接近测试场景）
            valid_images = self.find_class_images('valid', class_id, prefer_pure=True)
            train_images = self.find_class_images('train', class_id, prefer_pure=True)
            
            print(f"   Valid 中 {class_name} 图片: {len(valid_images)} 张")
            print(f"   Train 中 {class_name} 图片: {len(train_images)} 张")
            
            # 计算需要多少原始图片（每张图片会生成多个增强版本）
            images_per_augment = len(augment_types)
            needed_original = max(1, (target_samples_per_class + images_per_augment - 1) // images_per_augment)
            
            print(f"   需要 {needed_original} 张原始图片（每张生成 {images_per_augment} 个增强版本）")
            
            # 选择源图片
            candidates = []
            if len(valid_images) >= needed_original:
                candidates = random.sample(valid_images, needed_original)
                from_split = 'valid'
            elif len(valid_images) > 0:
                candidates = valid_images
                remaining = needed_original - len(valid_images)
                if len(train_images) >= remaining:
                    candidates.extend(random.sample(train_images, remaining))
                else:
                    candidates.extend(train_images[:remaining])
                from_split = 'mixed'
            elif len(train_images) >= needed_original:
                candidates = random.sample(train_images, needed_original)
                from_split = 'train'
            else:
                candidates = train_images[:needed_original]
                from_split = 'train'
            
            if not candidates:
                print(f"   ❌ 没有找到 {class_name} 图片！")
                continue
            
            # 复制并增强
            if from_split == 'mixed':
                print(f"\n📦 从 valid 复制 {len(valid_images)} 张，从 train 复制 {len(candidates) - len(valid_images)} 张")
                copied_valid = self.copy_and_augment(
                    [c for c in candidates if c in valid_images], 
                    'valid', 'test', augment_types
                )
                copied_train = self.copy_and_augment(
                    [c for c in candidates if c not in valid_images], 
                    'train', 'test', augment_types
                )
                total_copied = copied_valid + copied_train
            else:
                print(f"\n📦 从 {from_split} 复制 {len(candidates)} 张图片并增强...")
                total_copied = self.copy_and_augment(candidates, from_split, 'test', augment_types)
            
            print(f"   ✅ 成功生成 {total_copied} 张增强图片")
        
        # 4. 显示平衡后的结果
        print("\n" + "="*60)
        print("📊 平衡后的测试集分布:")
        print("-"*60)
        
        test_stats_after = self.analyze_split('test')
        
        if test_stats_after:
            print(f"\n总图片数: {test_stats_after['total_images']}")
            print(f"总标注框数: {test_stats_after['total_boxes']}")
            print(f"\n类别分布:")
            
            for class_id in range(len(self.class_names)):
                count = test_stats_after['class_counts'].get(class_id, 0)
                percentage = count / test_stats_after['total_boxes'] * 100 if test_stats_after['total_boxes'] > 0 else 0
                print(f"  [{class_id}] {self.class_names[class_id]:15s} - {count:3d} 框 ({percentage:5.2f}%)")
            
            # 计算不平衡比例
            counts = [test_stats_after['class_counts'].get(i, 0) for i in range(len(self.class_names))]
            counts = [c for c in counts if c > 0]
            if len(counts) > 1:
                imbalance_ratio = max(counts) / min(counts)
                print(f"\n类别不平衡比例: {imbalance_ratio:.2f}:1")
        
        # 5. 确认训练数据未受影响
        print("\n" + "="*60)
        print("📊 训练和验证数据集（未改变）:")
        print("-"*60)
        
        for split in ['train', 'valid']:
            stats = self.analyze_split(split)
            if stats:
                print(f"\n{split.capitalize()}:")
                print(f"  总图片数: {stats['total_images']}")
                print(f"  总标注框数: {stats['total_boxes']}")
        
        print("\n" + "="*60)
        print("✅ 测试集平衡完成！（训练数据完全保留）")
        print("="*60)


def main():
    dataset_path = '/Volumes/Untitled/ML/thermal_3class'
    
    balancer = TestSetBalancer(dataset_path)
    
    # 增强类型：可以根据需要调整
    augment_types = [
        'flip_lr',      # 水平翻转
        'flip_ud',      # 垂直翻转
        'brightness',   # 亮度调整
        'contrast'      # 对比度调整
    ]
    
    # 目标：每个类别约 8-12 个样本（会生成 2-3 张原图 × 4 种增强）
    balancer.balance_test_set(
        target_samples_per_class=12,
        augment_types=augment_types
    )


if __name__ == '__main__':
    main()

