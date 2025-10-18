# quick_diagnosis.py
"""快速诊断：测试不同置信度下的检测结果"""

from ultralytics import YOLO
import yaml
from pathlib import Path
from collections import defaultdict

def quick_diagnosis(image_dir, config_path="config_production.yaml"):
    """快速诊断"""
    
    # 加载配置和模型
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    model = YOLO(config['inference']['model'])
    
    # 获取图像
    image_dir = Path(image_dir)
    image_files = list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
    
    print(f"\n{'='*80}")
    print(f"🔍 快速诊断 - 测试不同置信度")
    print(f"{'='*80}")
    print(f"图像数量: {len(image_files)}")
    print(f"{'='*80}\n")
    
    # 测试不同置信度
    for conf in [0.10, 0.15, 0.20, 0.25, 0.30]:
        print(f"置信度 {conf}:")
        
        class_stats = defaultdict(int)
        total = 0
        
        for img_file in image_files:
            results = model.predict(
                source=str(img_file),
                conf=conf,
                iou=0.45,
                verbose=False
            )
            
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_name = model.names[int(box.cls)]
                    class_stats[cls_name] += 1
                    total += 1
        
        print(f"  总计: {total}")
        for cls_name in ['open_circuit', 'hotspot', 'diode']:
            count = class_stats.get(cls_name, 0)
            percent = (count / total * 100) if total > 0 else 0
            print(f"    {cls_name:15s}: {count:4d} ({percent:5.1f}%)")
        print()
    
    print(f"{'='*80}\n")

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("用法: python quick_diagnosis.py <图像目录>")
        sys.exit(1)
    
    quick_diagnosis(sys.argv[1])

