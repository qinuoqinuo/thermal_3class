"""
将8类数据集转换为3类数据集
- 保留: hotspot, diode, open_circuit
- 忽略: bypassed 和 reversed polarity
"""

import os
import shutil
from pathlib import Path
from tqdm import tqdm
import yaml

class DatasetConverter:
    def __init__(self, source_path, target_path):
        self.source_path = Path(source_path)
        self.target_path = Path(target_path)
        
        # 根据data.yaml定义的8类映射
        # 0: MultiByPassed
        # 1: MultiDiode
        # 2: MultiHotSpot
        # 3: SingleByPassed
        # 4: SingleDiode
        # 5: SingleHotSpot
        # 6: StringOpenCircuit
        # 7: StringReversedPolarity
        
        self.mapping_8_to_3 = {
            2: 0,  # MultiHotSpot -> hotspot
            5: 0,  # SingleHotSpot -> hotspot
            1: 1,  # MultiDiode -> diode
            4: 1,  # SingleDiode -> diode
            6: 2,  # StringOpenCircuit -> open_circuit
            # 忽略的类别：0, 3, 7 (bypassed 和 reversed polarity)
        }
        
        self.class_names_8 = [
            'MultiByPassed', 'MultiDiode', 'MultiHotSpot',
            'SingleByPassed', 'SingleDiode', 'SingleHotSpot',
            'StringOpenCircuit', 'StringReversedPolarity'
        ]
        
        self.class_names_3 = ['hotspot', 'diode', 'open_circuit']
        
        self.stats = {
            'total_images': 0,
            'converted_images': 0,
            'skipped_images': 0,
            'total_boxes': 0,
            'converted_boxes': 0,
            'skipped_boxes': 0
        }
    
    def convert_label_file(self, label_path):
        """
        转换单个标签文件
        返回: (新标签内容列表, 是否有有效标注)
        """
        new_lines = []
        has_valid_annotation = False
        
        try:
            # 尝试多种编码读取
            content = None
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    with open(label_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            
            if content is None:
                # 二进制模式兜底
                with open(label_path, 'rb') as f:
                    content = f.read().decode('utf-8', errors='ignore')
            
            lines = content.strip().split('\n')
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) < 5:
                    continue
                
                try:
                    old_class_id = int(parts[0])
                    self.stats['total_boxes'] += 1
                    
                    # 检查是否需要转换
                    if old_class_id in self.mapping_8_to_3:
                        new_class_id = self.mapping_8_to_3[old_class_id]
                        
                        # 构建新的标注行
                        new_line = f"{new_class_id} {' '.join(parts[1:])}"
                        new_lines.append(new_line)
                        
                        has_valid_annotation = True
                        self.stats['converted_boxes'] += 1
                    else:
                        # 忽略的类别
                        self.stats['skipped_boxes'] += 1
                
                except ValueError:
                    continue
        
        except Exception as e:
            print(f"⚠️  处理标签文件出错: {label_path.name} - {e}")
            return [], False
        
        return new_lines, has_valid_annotation
    
    def convert_split(self, split='train'):
        """转换指定的数据集split"""
        print(f"\n{'='*60}")
        print(f"转换 {split} 数据集")
        print(f"{'='*60}")
        
        source_img_dir = self.source_path / split / 'images'
        source_label_dir = self.source_path / split / 'labels'
        
        target_img_dir = self.target_path / split / 'images'
        target_label_dir = self.target_path / split / 'labels'
        
        # 创建目标目录
        target_img_dir.mkdir(parents=True, exist_ok=True)
        target_label_dir.mkdir(parents=True, exist_ok=True)
        
        if not source_label_dir.exists():
            print(f"❌ 源路径不存在: {source_label_dir}")
            return
        
        # 获取所有标签文件
        label_files = [f for f in source_label_dir.glob('*.txt') 
                      if not f.name.startswith('._')]
        
        print(f"找到 {len(label_files)} 个标签文件")
        
        converted_count = 0
        skipped_count = 0
        
        for label_file in tqdm(label_files, desc=f"处理 {split}"):
            self.stats['total_images'] += 1
            
            # 转换标签
            new_lines, has_valid = self.convert_label_file(label_file)
            
            if has_valid and len(new_lines) > 0:
                # 保存新标签文件
                target_label_path = target_label_dir / label_file.name
                with open(target_label_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(new_lines))
                
                # 复制对应的图片文件
                # 查找对应的图片（可能是jpg、png等）
                img_name = label_file.stem
                source_img = None
                
                for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                    potential_img = source_img_dir / f"{img_name}{ext}"
                    if potential_img.exists():
                        source_img = potential_img
                        break
                
                if source_img and source_img.exists():
                    target_img_path = target_img_dir / source_img.name
                    shutil.copy2(source_img, target_img_path)
                    
                    converted_count += 1
                    self.stats['converted_images'] += 1
                else:
                    print(f"⚠️  找不到图片: {img_name}")
            else:
                skipped_count += 1
                self.stats['skipped_images'] += 1
        
        print(f"\n✅ 转换完成:")
        print(f"   - 成功转换: {converted_count} 张图片")
        print(f"   - 跳过: {skipped_count} 张图片（无有效标注）")
    
    def create_yaml(self):
        """创建新的data.yaml文件"""
        yaml_content = {
            'path': str(self.target_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': 3,
            'names': self.class_names_3
        }
        
        yaml_path = self.target_path / 'data.yaml'
        with open(yaml_path, 'w', encoding='utf-8') as f:
            yaml.dump(yaml_content, f, default_flow_style=False, allow_unicode=True)
        
        print(f"\n✅ 已创建配置文件: {yaml_path}")
    
    def print_summary(self):
        """打印转换统计"""
        print("\n" + "="*60)
        print("转换统计汇总")
        print("="*60)
        print(f"总图片数: {self.stats['total_images']}")
        print(f"  - 成功转换: {self.stats['converted_images']} ({self.stats['converted_images']/max(self.stats['total_images'],1)*100:.1f}%)")
        print(f"  - 跳过: {self.stats['skipped_images']} ({self.stats['skipped_images']/max(self.stats['total_images'],1)*100:.1f}%)")
        
        print(f"\n总标注框数: {self.stats['total_boxes']}")
        print(f"  - 成功转换: {self.stats['converted_boxes']} ({self.stats['converted_boxes']/max(self.stats['total_boxes'],1)*100:.1f}%)")
        print(f"  - 跳过: {self.stats['skipped_boxes']} ({self.stats['skipped_boxes']/max(self.stats['total_boxes'],1)*100:.1f}%)")
        
        print("\n" + "="*60)
        print("类别映射关系:")
        print("="*60)
        for old_id, new_id in sorted(self.mapping_8_to_3.items()):
            old_name = self.class_names_8[old_id]
            new_name = self.class_names_3[new_id]
            print(f"  [{old_id}] {old_name:30s} -> [{new_id}] {new_name}")
        
        print("\n忽略的类别:")
        ignored_ids = [i for i in range(8) if i not in self.mapping_8_to_3]
        for old_id in ignored_ids:
            old_name = self.class_names_8[old_id]
            print(f"  [{old_id}] {old_name:30s} -> [忽略]")


def main():
    # 配置路径
    SOURCE_PATH = '/Volumes/Untitled/ML/thermal_datasets/ImageSet'
    TARGET_PATH = '/Volumes/Untitled/ML/thermal_3class'
    
    print("🔄 " + "="*58)
    print("   8类数据集 -> 3类数据集转换工具")
    print("="*60)
    print(f"源路径: {SOURCE_PATH}")
    print(f"目标路径: {TARGET_PATH}")
    
    # 创建转换器
    converter = DatasetConverter(SOURCE_PATH, TARGET_PATH)
    
    # 确认是否继续
    if Path(TARGET_PATH).exists():
        response = input(f"\n⚠️  目标路径已存在，是否覆盖? (yes/no): ")
        if response.lower() != 'yes':
            print("❌ 取消转换")
            return
        
        # 清空目标目录
        shutil.rmtree(TARGET_PATH)
        print("✅ 已清空目标目录")
    
    # 转换各个split
    for split in ['train', 'valid', 'test']:
        converter.convert_split(split)
    
    # 创建data.yaml
    converter.create_yaml()
    
    # 打印统计
    converter.print_summary()
    
    print("\n" + "="*60)
    print("✅ 转换完成！")
    print("="*60)
    print(f"\n下一步:")
    print(f"1. 运行分析脚本验证: python 1_analyze_dataset.py")
    print(f"2. 开始训练模型: python train.py")


if __name__ == '__main__':
    main()

