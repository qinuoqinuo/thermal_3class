"""
修复版：分析数据集分布
"""

import os
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import yaml

class DatasetAnalyzer:
    def __init__(self, dataset_path, class_names):
        self.dataset_path = Path(dataset_path)
        self.class_names = class_names
        self.nc = len(class_names)
    
    def analyze_split(self, split='train'):
        """分析指定split的数据"""
        label_dir = self.dataset_path / split / 'labels'
        
        if not label_dir.exists():
            print(f"❌ 路径不存在: {label_dir}")
            return None
        
        # 统计
        class_counts = defaultdict(int)
        image_counts = defaultdict(set)
        total_boxes = 0
        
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
                        if 0 <= class_id < self.nc:
                            class_counts[class_id] += 1
                            image_counts[class_id].add(label_file.stem)
                            total_boxes += 1
                    except ValueError:
                        continue
            
            except Exception as e:
                print(f"⚠️  读取文件出错: {label_file.name} - {e}")
        
        return {
            'total_images': len(label_files),
            'total_boxes': total_boxes,
            'class_counts': dict(class_counts),
            'image_counts': {k: len(v) for k, v in image_counts.items()}
        }
    
    def print_analysis(self, split='train'):
        """打印分析结果"""
        print(f"\n{'='*60}")
        print(f"分析 {split} 数据集")
        print(f"{'='*60}")
        
        stats = self.analyze_split(split)
        
        if stats is None:
            return
        
        print(f"\n总图片数: {stats['total_images']}")
        print(f"总标注框数: {stats['total_boxes']}")
        if stats['total_images'] > 0:
            print(f"平均每张图片标注框数: {stats['total_boxes']/stats['total_images']:.2f}")
        
        print(f"\n{'='*60}")
        print(f"类别分布:")
        print(f"{'='*60}")
        
        # 按类别ID排序
        sorted_classes = sorted(stats['class_counts'].items())
        
        for class_id, count in sorted_classes:
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"Unknown_{class_id}"
            percentage = count / stats['total_boxes'] * 100 if stats['total_boxes'] > 0 else 0
            img_count = stats['image_counts'].get(class_id, 0)
            
            print(f"  [{class_id}] {class_name:25s} - {count:5d} 框 ({percentage:5.2f}%) - {img_count:4d} 张图")
        
        # 计算类别不平衡比例
        if len(stats['class_counts']) > 0:
            max_count = max(stats['class_counts'].values())
            min_count = min(stats['class_counts'].values())
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            print(f"\n⚠️  类别不平衡比例: {imbalance_ratio:.2f}:1")
            if imbalance_ratio > 5:
                print(f"   建议对少数类进行额外增强！")
        
        return stats
    
    def plot_distribution(self, split='train', save_path=None):
        """绘制类别分布图"""
        stats = self.analyze_split(split)
        
        if stats is None or len(stats['class_counts']) == 0:
            return
        
        # 准备数据
        class_ids = sorted(stats['class_counts'].keys())
        class_labels = [self.class_names[i] if i < len(self.class_names) else f"Class_{i}" 
                       for i in class_ids]
        counts = [stats['class_counts'][i] for i in class_ids]
        
        # 绘图
        plt.figure(figsize=(12, 6))
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', 
                 '#F7DC6F', '#BB8FCE', '#85C1E2']
        bar_colors = [colors[i % len(colors)] for i in class_ids]
        
        bars = plt.bar(class_labels, counts, color=bar_colors, alpha=0.8, edgecolor='black')
        
        # 添加数值标签
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{count}\n({count/stats["total_boxes"]*100:.1f}%)',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.xlabel('类别', fontsize=12, fontweight='bold')
        plt.ylabel('标注框数量', fontsize=12, fontweight='bold')
        plt.title(f'{split.capitalize()} Set - 类别分布 (共 {stats["total_boxes"]} 个标注框)', 
                 fontsize=14, fontweight='bold')
        plt.xticks(rotation=15, ha='right')
        plt.grid(axis='y', alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n✅ 分布图已保存到: {save_path}")
        
        plt.close()


def main():
    print("🔍 " + "="*58)
    print("   数据集分析工具")
    print("="*60)
    
    # 分析原始8类数据集
    print("\n" + "="*60)
    print("分析原始8类数据集 (ImageSet)")
    print("="*60)
    
    dataset_8class = '/Volumes/Untitled/ML/thermal_datasets/ImageSet'
    class_names_8 = [
        'MultiByPassed', 'MultiDiode', 'MultiHotSpot',
        'SingleByPassed', 'SingleDiode', 'SingleHotSpot',
        'StringOpenCircuit', 'StringReversedPolarity'
    ]
    
    analyzer_8 = DatasetAnalyzer(dataset_8class, class_names_8)
    
    for split in ['train', 'valid', 'test']:
        stats = analyzer_8.print_analysis(split)
        if split == 'train' and stats:
            analyzer_8.plot_distribution(split, 'distribution_8class_train.png')
    
    # 分析转换后的3类数据集
    print("\n" + "="*60)
    print("分析转换后的3类数据集 (thermal_3class)")
    print("="*60)
    
    dataset_3class = '/Volumes/Untitled/ML/thermal_3class'
    class_names_3 = ['hotspot', 'diode', 'open_circuit']
    
    analyzer_3 = DatasetAnalyzer(dataset_3class, class_names_3)
    
    for split in ['train', 'valid', 'test']:
        stats = analyzer_3.print_analysis(split)
        if split == 'train' and stats:
            analyzer_3.plot_distribution(split, 'distribution_3class_train.png')
    
    print("\n" + "="*60)
    print("✅ 分析完成！")
    print("="*60)


if __name__ == '__main__':
    main()

