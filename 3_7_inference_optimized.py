# -*- coding: utf-8 -*-
"""
优化后的推理脚本
"""

from ultralytics import YOLO
import cv2
from pathlib import Path

MODEL_PATH = "runs/train/stage2_finetune/weights/best.pt"
model = YOLO(MODEL_PATH)

def predict_optimized(image_path, conf=0.05, iou=0.6):
    """
    使用优化后的参数进行推理
    
    Args:
        image_path: 图像路径
        conf: 置信度阈值（默认0.05，根据分析结果调整）
        iou: IoU阈值（默认0.6）
    
    Returns:
        results: YOLO检测结果
    """
    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        device="mps",
        verbose=False,
    )
    return results

def visualize_results(image_path, results, save_path=None):
    """可视化检测结果"""
    img = cv2.imread(str(image_path))
    
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            conf = float(box.conf)
            cls = int(box.cls)
            label = f"{model.names[cls]} {conf:.2f}"
            
            # 根据类别选择颜色
            if cls == 0:  # open_circuit
                color = (0, 0, 255)  # 红色
            elif cls == 1:  # short_circuit
                color = (255, 0, 0)  # 蓝色
            else:  # normal
                color = (0, 255, 0)  # 绿色
            
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    if save_path:
        cv2.imwrite(save_path, img)
    
    return img

# 测试
if __name__ == "__main__":
    test_dir = Path("/Volumes/Untitled/ML/thermal_3class/test/images")
    output_dir = Path("runs/inference_optimized")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🚀 使用优化参数进行推理...")
    print("   conf=0.05, iou=0.6")
    
    test_images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    test_images = [img for img in test_images if not img.name.startswith("._")]
    
    for img_path in test_images[:5]:  # 先测试5张
        print(f"\n处理: {img_path.name}")
        
        results = predict_optimized(img_path, conf=0.05, iou=0.6)
        
        # 统计检测结果
        if results[0].boxes is not None:
            detections = {}
            for box in results[0].boxes:
                cls_name = model.names[int(box.cls)]
                detections[cls_name] = detections.get(cls_name, 0) + 1
            
            print(f"  检测结果: {detections}")
        else:
            print(f"  未检测到目标")
        
        # 保存可视化
        save_path = output_dir / img_path.name
        visualize_results(img_path, results, save_path)
    
    print(f"\n✅ 结果保存在: {output_dir}/")

