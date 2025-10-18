# -*- coding: utf-8 -*-
"""
可视化不同置信度阈值的效果对比
"""

from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np

MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
TEST_IMAGES_DIR = "/Volumes/Untitled/ML/thermal_3class/test/images"

model = YOLO(MODEL_PATH)

def predict_and_visualize(image_path, conf_thresholds=[0.001, 0.05, 0.1, 0.2]):
    """对同一张图像使用不同置信度阈值进行预测并可视化"""
    
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    h, w = img.shape[:2]
    
    # 创建拼接图像
    n_cols = len(conf_thresholds)
    combined = np.zeros((h, w * n_cols, 3), dtype=np.uint8)
    
    for i, conf in enumerate(conf_thresholds):
        img_copy = img.copy()
        
        # 预测
        results = model.predict(
            source=str(image_path),
            conf=conf,
            iou=0.6,
            device="mps",
            verbose=False,
        )
        
        # 绘制检测框
        n_detections = 0
        if results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                confidence = float(box.conf)
                cls = int(box.cls)
                label = f"{model.names[cls]} {confidence:.2f}"
                
                # 颜色
                if cls == 0:  # open_circuit
                    color = (0, 0, 255)
                elif cls == 1:  # short_circuit
                    color = (255, 0, 0)
                else:  # normal
                    color = (0, 255, 0)
                
                cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img_copy, label, (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                n_detections += 1
        
        # 添加标题
        title = f"conf={conf} ({n_detections} dets)"
        cv2.putText(img_copy, title, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 放入拼接图像
        combined[:, i*w:(i+1)*w, :] = img_copy
    
    return combined

# 处理几张测试图像
test_images_dir = Path(TEST_IMAGES_DIR)
test_images = [img for img in test_images_dir.glob("*.jpg") if not img.name.startswith("._")][:5]

output_dir = Path("runs/comparison")
output_dir.mkdir(parents=True, exist_ok=True)

print("🎨 生成对比可视化...")

for img_path in test_images:
    print(f"处理: {img_path.name}")
    
    combined = predict_and_visualize(img_path)
    
    if combined is not None:
        output_path = output_dir / f"comparison_{img_path.name}"
        cv2.imwrite(str(output_path), combined)
        print(f"  保存: {output_path}")

print(f"\n✅ 对比图像保存在: {output_dir}/")
print(f"💡 打开图像查看不同置信度阈值的效果差异")

