import cv2
import numpy as np
import os
from pathlib import Path
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

class OpenCircuitDetector:
    """开路故障检测器 - 检测高温（白色）区域"""
    
    def __init__(self, config=None):
        self.config = config or {
            'temp_threshold_factor': 1.5,
            'min_area': 3000,
            'min_width': 80,
            'min_height': 80,
            'rectangularity': 0.55,
            'temp_uniformity_factor': 0.6,
            'confidence_threshold': 0.5,
            'morphology_kernel_size': 15,
        }
    
    def load_thermal_image(self, image_path):
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        
        return img, gray
    
    def create_panel_mask(self, image):
        mask = np.ones(image.shape[:2], dtype=np.uint8) * 255
        mask[image < 20] = 0
        mask[image > 250] = 0
        return mask
    
    def detect_high_temp_regions(self, thermal_image, panel_mask):
        valid_temps = thermal_image[panel_mask > 0]
        
        if len(valid_temps) == 0:
            return np.zeros_like(thermal_image, dtype=np.uint8), 0, 0
        
        mean_temp = np.mean(valid_temps)
        std_temp = np.std(valid_temps)
        
        high_temp_threshold = mean_temp + self.config['temp_threshold_factor'] * std_temp
        high_temp_mask = ((thermal_image > high_temp_threshold) & (panel_mask > 0)).astype(np.uint8)
        
        kernel_size = self.config['morphology_kernel_size']
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        high_temp_mask = cv2.morphologyEx(high_temp_mask, cv2.MORPH_CLOSE, kernel)
        
        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        high_temp_mask = cv2.morphologyEx(high_temp_mask, cv2.MORPH_OPEN, kernel_small)
        
        return high_temp_mask, mean_temp, std_temp
    
    def analyze_regions(self, high_temp_mask, thermal_image, mean_temp, std_temp):
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            high_temp_mask, connectivity=8)
        
        open_circuit_candidates = []
        
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]
            
            if area < self.config['min_area']:
                continue
            
            if width < self.config['min_width'] or height < self.config['min_height']:
                continue
            
            rectangularity = area / (width * height)
            if rectangularity < self.config['rectangularity']:
                continue
            
            region_mask = (labels == i)
            region_temps = thermal_image[region_mask]
            region_mean_temp = np.mean(region_temps)
            region_std_temp = np.std(region_temps)
            
            if region_std_temp > std_temp * self.config['temp_uniformity_factor']:
                continue
            
            temp_diff = region_mean_temp - mean_temp
            temp_diff_normalized = temp_diff / (std_temp + 1e-6)
            
            confidence = min(
                (temp_diff_normalized / 2.0) * 0.4 +
                min(area / 10000, 1.0) * 0.3 +
                rectangularity * 0.3,
                1.0
            )
            
            if confidence < self.config['confidence_threshold']:
                continue
            
            open_circuit_candidates.append({
                'bbox': [int(x), int(y), int(width), int(height)],
                'area': int(area),
                'mean_temp': float(region_mean_temp),
                'temp_diff': float(temp_diff),
                'rectangularity': float(rectangularity),
                'confidence': float(confidence),
                'centroid': [float(centroids[i][0]), float(centroids[i][1])]
            })
        
        open_circuit_candidates.sort(key=lambda x: x['confidence'], reverse=True)
        
        return open_circuit_candidates
    
    def visualize_detections(self, original_img, detections, thermal_image, high_temp_mask):
        """
        可视化检测结果 - 只画框，置信度用数字标注
        """
        vis_img = original_img.copy()
        
        if len(vis_img.shape) == 2:
            vis_img = cv2.cvtColor(vis_img, cv2.COLOR_GRAY2BGR)
        
        # 统一使用红色框
        box_color = (0, 0, 255)  # 红色
        thickness = 4
        
        # 绘制检测框
        for idx, det in enumerate(detections, 1):
            x, y, w, h = det['bbox']
            confidence = det['confidence']
            
            # 绘制矩形框
            cv2.rectangle(vis_img, (x, y), (x+w, y+h), box_color, thickness)
            
            # 绘制四个角的标记
            corner_len = 30
            cv2.line(vis_img, (x, y), (x+corner_len, y), box_color, thickness+2)
            cv2.line(vis_img, (x, y), (x, y+corner_len), box_color, thickness+2)
            cv2.line(vis_img, (x+w, y), (x+w-corner_len, y), box_color, thickness+2)
            cv2.line(vis_img, (x+w, y), (x+w, y+corner_len), box_color, thickness+2)
            cv2.line(vis_img, (x, y+h), (x+corner_len, y+h), box_color, thickness+2)
            cv2.line(vis_img, (x, y+h), (x, y+h-corner_len), box_color, thickness+2)
            cv2.line(vis_img, (x+w, y+h), (x+w-corner_len, y+h), box_color, thickness+2)
            cv2.line(vis_img, (x+w, y+h), (x+w, y+h-corner_len), box_color, thickness+2)
            
            # 主标签：编号 + 置信度
            label = f"#{idx} Confidence: {confidence:.3f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            
            # 文本背景
            overlay = vis_img.copy()
            cv2.rectangle(overlay, 
                         (x, y - label_size[1] - 20), 
                         (x + label_size[0] + 20, y), 
                         (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, vis_img, 0.3, 0, vis_img)
            
            # 绘制文本
            cv2.putText(vis_img, label, (x + 10, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            
            # 详细信息
            info_lines = [
                f"Area: {det['area']} pixels",
                f"Temp Diff: +{det['temp_diff']:.1f}",
                f"Size: {w}x{h}"
            ]
            
            info_y = y + h + 30
            for line in info_lines:
                text_size, _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                
                overlay = vis_img.copy()
                cv2.rectangle(overlay, 
                             (x, info_y - text_size[1] - 8), 
                             (x + text_size[0] + 15, info_y + 8), 
                             (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, vis_img, 0.3, 0, vis_img)
                
                cv2.putText(vis_img, line, (x + 8, info_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                info_y += 35
        
        # 顶部汇总信息
        if len(detections) > 0:
            summary = f"Detected {len(detections)} Open Circuit(s)"
            summary_size, _ = cv2.getTextSize(summary, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            
            overlay = vis_img.copy()
            cv2.rectangle(overlay, (10, 10), (summary_size[0] + 40, 70), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.8, vis_img, 0.2, 0, vis_img)
            
            cv2.putText(vis_img, summary, (25, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        
        return vis_img
    
    def detect(self, image_path):
        original_img, thermal_image = self.load_thermal_image(image_path)
        panel_mask = self.create_panel_mask(thermal_image)
        high_temp_mask, mean_temp, std_temp = self.detect_high_temp_regions(
            thermal_image, panel_mask)
        detections = self.analyze_regions(
            high_temp_mask, thermal_image, mean_temp, std_temp)
        vis_image = self.visualize_detections(
            original_img, detections, thermal_image, high_temp_mask)
        
        return detections, vis_image
    
    def batch_detect(self, image_dir, output_dir=None, save_visualization=True):
        image_dir = Path(image_dir)
        
        if output_dir is None:
            output_dir = image_dir / 'open_circuit_detection_results'
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        if save_visualization:
            vis_dir = output_dir / 'visualizations'
            vis_dir.mkdir(exist_ok=True)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(image_dir.glob(f'*{ext}')))
            image_files.extend(list(image_dir.glob(f'*{ext.upper()}')))
        
        print(f"找到 {len(image_files)} 张图像")
        
        all_results = []
        images_with_detections = []
        
        for img_path in tqdm(image_files, desc="检测进度"):
            try:
                detections, vis_image = self.detect(img_path)
                
                result = {
                    'image_name': img_path.name,
                    'image_path': str(img_path),
                    'num_detections': len(detections),
                    'detections': detections
                }
                
                all_results.append(result)
                
                if len(detections) > 0:
                    images_with_detections.append(result)
                    
                    if save_visualization:
                        vis_path = vis_dir / f"{img_path.stem}_detection.jpg"
                        cv2.imwrite(str(vis_path), vis_image)
                
            except Exception as e:
                print(f"\n处理 {img_path.name} 时出错: {str(e)}")
                continue
        
        self.save_results(all_results, images_with_detections, output_dir)
        
        return all_results, images_with_detections
    
    def save_results(self, all_results, images_with_detections, output_dir):
        output_dir = Path(output_dir)
        
        with open(output_dir / 'all_results.json', 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        with open(output_dir / 'images_with_open_circuit.json', 'w', encoding='utf-8') as f:
            json.dump(images_with_detections, f, indent=2, ensure_ascii=False)
        
        with open(output_dir / 'summary_report.txt', 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("开路故障检测报告（高温白色区域）\n")
            f.write("=" * 60 + "\n")
            f.write(f"检测时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"总图像数: {len(all_results)}\n")
            f.write(f"检测到开路的图像数: {len(images_with_detections)}\n")
            f.write(f"检出率: {len(images_with_detections)/len(all_results)*100:.2f}%\n")
            f.write("\n" + "=" * 60 + "\n")
            f.write("检测到开路的图像列表:\n")
            f.write("=" * 60 + "\n\n")
            
            for i, result in enumerate(images_with_detections, 1):
                f.write(f"{i}. {result['image_name']}\n")
                f.write(f"   检测数量: {result['num_detections']}\n")
                for j, det in enumerate(result['detections'], 1):
                    f.write(f"   [{j}] 置信度: {det['confidence']:.3f}, ")
                    f.write(f"面积: {det['area']}, ")
                    f.write(f"温度差: +{det['temp_diff']:.1f}, ")
                    f.write(f"位置: {det['bbox']}\n")
                f.write("\n")
        
        print(f"\n{'='*60}")
        print(f"检测完成！")
        print(f"{'='*60}")
        print(f"总图像数: {len(all_results)}")
        print(f"检测到开路的图像数: {len(images_with_detections)}")
        print(f"检出率: {len(images_with_detections)/len(all_results)*100:.2f}%")
        print(f"结果已保存到: {output_dir}")
        print(f"{'='*60}\n")


def main():
    config = {
        'temp_threshold_factor': 1.5,
        'min_area': 3000,
        'min_width': 80,
        'min_height': 80,
        'rectangularity': 0.55,
        'temp_uniformity_factor': 0.6,
        'confidence_threshold': 0.5,
        'morphology_kernel_size': 15,
    }
    
    detector = OpenCircuitDetector(config)
    
    image_dir = input("请输入图像目录路径: ").strip().strip('"').strip("'")
    
    if not os.path.exists(image_dir):
        print(f"错误：目录不存在 {image_dir}")
        return
    
    print(f"\n开始检测高温（白色）区域...")
    all_results, images_with_detections = detector.batch_detect(
        image_dir=image_dir,
        save_visualization=True
    )


if __name__ == "__main__":
    main()

