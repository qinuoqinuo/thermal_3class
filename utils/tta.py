"""
测试时增强（Test Time Augmentation）
"""
import cv2
import numpy as np
import os
from pathlib import Path

class TTADetector:
    """测试时增强检测器"""
    
    def __init__(self, detector):
        self.detector = detector
        self.class_names = detector.class_names
    
    def predict_with_tta(self, image_path, conf=0.15):
        """
        使用TTA进行预测
        """
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"❌ 无法读取图片: {image_path}")
            return []
        
        h, w = img.shape
        
        # 定义变换及其逆变换
        transforms = [
            ('original', lambda x: x, lambda b, s: b),
            ('hflip', lambda x: cv2.flip(x, 1), self.inverse_hflip),
            ('vflip', lambda x: cv2.flip(x, 0), self.inverse_vflip),
            ('rotate90', lambda x: cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE), self.inverse_rotate90),
            ('rotate180', lambda x: cv2.rotate(x, cv2.ROTATE_180), self.inverse_rotate180),
            ('rotate270', lambda x: cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE), self.inverse_rotate270),
        ]
        
        all_predictions = []
        temp_dir = Path('temp_tta')
        temp_dir.mkdir(exist_ok=True)
        
        for transform_name, transform_func, inverse_func in transforms:
            # 应用变换
            transformed = transform_func(img.copy())
            
            # 临时保存变换后的图片
            temp_path = temp_dir / f'{Path(image_path).stem}_{transform_name}.jpg'
            cv2.imwrite(str(temp_path), transformed)
            
            # 预测
            predictions = self.detector.predict(str(temp_path), conf=conf)
            
            # 处理预测结果
            for pred in predictions:
                bbox = pred['bbox']
                
                # 逆变换边界框坐标
                bbox_original = inverse_func(bbox, (h, w))
                
                all_predictions.append({
                    'bbox': bbox_original,
                    'conf': pred['confidence'],
                    'class': pred['class'],
                    'class_name': pred['class_name'],
                    'transform': transform_name
                })
        
        # 清理临时文件
        for f in temp_dir.glob('*.jpg'):
            f.unlink()
        temp_dir.rmdir()
        
        # 融合所有预测
        final_predictions = self.fuse_tta_predictions(all_predictions)
        
        return final_predictions
    
    def inverse_hflip(self, bbox, size):
        """水平翻转的逆变换"""
        h, w = size
        x1, y1, x2, y2 = bbox
        return np.array([w - x2, y1, w - x1, y2])
    
    def inverse_vflip(self, bbox, size):
        """垂直翻转的逆变换"""
        h, w = size
        x1, y1, x2, y2 = bbox
        return np.array([x1, h - y2, x2, h - y1])
    
    def inverse_rotate90(self, bbox, size):
        """90度旋转的逆变换"""
        h, w = size
        x1, y1, x2, y2 = bbox
        return np.array([y1, w - x2, y2, w - x1])
    
    def inverse_rotate180(self, bbox, size):
        """180度旋转的逆变换"""
        h, w = size
        x1, y1, x2, y2 = bbox
        return np.array([w - x2, h - y2, w - x1, h - y1])
    
    def inverse_rotate270(self, bbox, size):
        """270度旋转的逆变换"""
        h, w = size
        x1, y1, x2, y2 = bbox
        return np.array([h - y2, x1, h - y1, x2])
    
    def fuse_tta_predictions(self, predictions, iou_threshold=0.5):
        """融合TTA预测结果"""
        if len(predictions) == 0:
            return []
        
        # 按类别分组
        class_preds = {}
        for pred in predictions:
            cls = pred['class']
            if cls not in class_preds:
                class_preds[cls] = []
            class_preds[cls].append(pred)
        
        final_boxes = []
        
        for cls, preds in class_preds.items():
            # 聚类重叠的预测框
            clusters = []
            
            for pred in preds:
                added = False
                for cluster in clusters:
                    for existing in cluster:
                        iou = self.calculate_iou(pred['bbox'], existing['bbox'])
                        if iou > iou_threshold:
                            cluster.append(pred)
                            added = True
                            break
                    if added:
                        break
                
                if not added:
                    clusters.append([pred])
            
            # 对每个聚类进行融合
            for cluster in clusters:
                if len(cluster) >= 2:  # 至少2个变换检测到
                    # 加权平均
                    weights = np.array([p['conf'] for p in cluster])
                    weights = weights / weights.sum()
                    
                    fused_bbox = np.average(
                        [p['bbox'] for p in cluster],
                        axis=0,
                        weights=weights
                    )
                    fused_conf = np.mean([p['conf'] for p in cluster])
                    
                    final_boxes.append({
                        'bbox': fused_bbox,
                        'confidence': fused_conf,
                        'class': cls,
                        'class_name': self.class_names[cls],
                        'tta_votes': len(cluster)
                    })
        
        return final_boxes
    
    def calculate_iou(self, box1, box2):
        """计算IoU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        inter_area = max(0, inter_xmax - inter_xmin) * max(0, inter_ymax - inter_ymin)
        
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0

