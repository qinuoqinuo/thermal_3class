# -*- coding: utf-8 -*-
"""
生产环境推理脚本（完整版 - 简洁输出）
集成后处理优化器

使用方法：
    # 单张图像
    python inference_production.py --image path/to/image.jpg
    
    # 批量处理
    python inference_production.py --dir path/to/images/
    
    # 不使用后处理
    python inference_production.py --dir path/to/images/ --no-postprocess
    
    # 自定义置信度
    python inference_production.py --dir path/to/images/ --conf 0.35
"""

from ultralytics import YOLO
import cv2
import yaml
from pathlib import Path
import json
from datetime import datetime
import sys
import argparse

# 导入后处理器
sys.path.append(str(Path(__file__).parent))
from utils.postprocess_v5 import PostProcessorV5

class ThermalDetector:
    """热成像缺陷检测器（生产级）"""
    
    def __init__(self, config_path="config_production.yaml", use_postprocess=True):
        """
        初始化检测器
        
        Args:
            config_path: 配置文件路径
            use_postprocess: 是否使用后处理优化
        """
        
        print(f"\n{'='*80}")
        print(f"🚀 初始化热成像缺陷检测器")
        print(f"{'='*80}")
        
        # 加载配置
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 加载模型
        model_path = self.config['inference']['model']
        if not Path(model_path).exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        print(f"📦 加载模型: {model_path}")
        self.model = YOLO(model_path)
        
        # 推理参数
        self.conf = self.config['inference']['conf']
        self.iou = self.config['inference']['iou']
        self.device = self.config['inference']['device']
        self.imgsz = self.config['inference']['imgsz']
        
        # 类别信息
        self.class_names = list(self.config['classes'].keys())
        
        print(f"✅ 模型加载成功")
        print(f"📊 推理配置:")
        print(f"   - 置信度阈值: {self.conf}")
        print(f"   - NMS IoU阈值: {self.iou}")
        print(f"   - 设备: {self.device}")
        print(f"   - 图像尺寸: {self.imgsz}")
        print(f"   - 类别: {', '.join(self.class_names)}")
        
        # 后处理器
        self.use_postprocess = use_postprocess
        if use_postprocess:
            self.postprocessor = PostProcessorV5(
                base_panel_size=200,
                defect_ratio_range=(0.01, 0.10)
            )
            print(f"✅ 后处理器已启用")
        else:
            self.postprocessor = None
            print(f"⚠️  后处理器已禁用")
        
        # 预期性能
        metrics = self.config['inference']['metrics']
        print(f"\n🎯 预期性能（测试集）:")
        print(f"   - Precision: {metrics['precision']:.2%}")
        print(f"   - Recall: {metrics['recall']:.2%}")
        print(f"   - F1 Score: {metrics['f1_score']:.2%}")
        print(f"   - 误检数: {metrics['false_positives']}")
        print(f"   - 漏检数: {metrics['false_negatives']}")
        
        print(f"\n📋 各类别性能:")
        for cls_name, cls_info in self.config['classes'].items():
            print(f"   {cls_name}:")
            print(f"      Precision: {cls_info['precision']:.2%}, "
                  f"Recall: {cls_info['recall']:.2%} - {cls_info['note']}")
        
        print(f"{'='*80}\n")
    
    def predict(self, image_path, save_result=True, output_dir="runs/production", verbose=False):
        """
        对单张图像进行预测
        
        Args:
            image_path: 图像路径
            save_result: 是否保存结果
            output_dir: 输出目录
            verbose: 是否打印详细信息
        
        Returns:
            dict: 检测结果
        """
        
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图像不存在: {image_path}")
        
        print(f"\n🔍 处理图像: {image_path.name}")
        
        # 读取图像获取尺寸
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"无法读取图像: {image_path}")
        img_height, img_width = img.shape[:2]
        
        print(f"   图像尺寸: {img_width}×{img_height}")
        
        # YOLO预测
        results = self.model.predict(
            source=str(image_path),
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            imgsz=self.imgsz,
            verbose=False,
        )
        
        # 解析检测结果
        detections = []
        if results[0].boxes is not None and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_idx = int(box.cls)
                cls_name = self.model.names[cls_idx]
                conf = float(box.conf)
                bbox = box.xyxy[0].cpu().numpy().tolist()
                
                detections.append({
                    'class': cls_name,
                    'confidence': conf,
                    'bbox': bbox,
                })
        
        print(f"   YOLO原始检测: {len(detections)} 个目标")
        
        # 后处理优化
        if self.use_postprocess and len(detections) > 0:
            detections_before = len(detections)
            
            if verbose:
                print(f"\n{'─'*60}")
                print(f"🔧 应用后处理优化...")
                print(f"{'─'*60}")
            
            detections = self.postprocessor.process(
                detections, 
                img_width=img_width,
                img_height=img_height,
                verbose=verbose
            )
            detections_after = len(detections)
            
            if detections_before != detections_after:
                print(f"   后处理过滤: {detections_before} → {detections_after} "
                      f"(过滤了 {detections_before - detections_after} 个)")
        
        # 统计
        stats = {}
        for det in detections:
            cls = det['class']
            stats[cls] = stats.get(cls, 0) + 1
        
        # ✅ 简洁的统计输出
        print(f"\n📊 检测统计: 总计 {len(detections)} 个")
        if stats:
            stats_str = ", ".join([f"{cls}: {count}" for cls, count in stats.items()])
            print(f"   {stats_str}")
        else:
            print(f"   未检测到任何目标")
        
        # 构建结果
        result = {
            'image': str(image_path),
            'timestamp': datetime.now().isoformat(),
            'detections': detections,
            'statistics': stats,
            'total_detections': len(detections),
            'config': {
                'conf_threshold': self.conf,
                'iou_threshold': self.iou,
                'postprocess_enabled': self.use_postprocess,
            }
        }
        
        # 保存结果
        if save_result:
            self._save_result(image_path, result, detections, output_dir, verbose, img)
        
        return result
    
    def _save_result(self, image_path, result, detections, output_dir, verbose, img=None):
        """保存检测结果（图像+JSON）"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 如果已经传入图像，就不用再读取
        if img is None:
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"⚠️  无法读取图像: {image_path}")
                return
        
        # 复制图像用于绘制
        img_draw = img.copy()
        
        # 绘制检测框
        for det in detections:
            cls_name = det['class']
            conf = det['confidence']
            bbox = det['bbox']
            
            x1, y1, x2, y2 = map(int, bbox)
            
            # 根据类别选择颜色
            if cls_name == 'open_circuit':
                color = (0, 0, 255)      # 红色
                label_bg = (0, 0, 200)
            elif cls_name == 'hotspot':
                color = (0, 165, 255)    # 橙色
                label_bg = (0, 140, 200)
            elif cls_name == 'diode':
                color = (255, 0, 0)      # 蓝色
                label_bg = (200, 0, 0)
            elif cls_name == 'shadowing':
                color = (0, 255, 255)    # 黄色
                label_bg = (0, 200, 200)
            else:
                color = (0, 255, 0)      # 绿色（其他类别）
                label_bg = (0, 200, 0)
            
            # 绘制边界框
            cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签背景
            label = f"{cls_name} {conf:.2f}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_draw, (x1, y1 - label_h - 10), (x1 + label_w + 10, y1), label_bg, -1)
            
            # 绘制标签文字
            cv2.putText(img_draw, label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 添加统计信息到图像
        stats_text = f"Total: {len(detections)}"
        if result['statistics']:
            stats_text += " | " + ", ".join([f"{k}: {v}" for k, v in result['statistics'].items()])
        
        # 在图像顶部添加统计信息
        cv2.rectangle(img_draw, (0, 0), (img_draw.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img_draw, stats_text, (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 保存图像
        img_output = output_path / f"{image_path.stem}_result{image_path.suffix}"
        cv2.imwrite(str(img_output), img_draw)
        
        # 保存 JSON
        json_output = output_path / f"{image_path.stem}_result.json"
        with open(json_output, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        if verbose:
            print(f"\n   ✅ 结果已保存:")
            print(f"      图像: {img_output}")
            print(f"      JSON: {json_output}")
        else:
            print(f"   ✅ 结果已保存: {img_output.name}")
    
    def predict_batch(self, image_dir, output_dir="runs/production", verbose=False):
        """
        批量处理图像
        
        Args:
            image_dir: 图像目录
            output_dir: 输出目录
            verbose: 是否打印详细信息
        
        Returns:
            list: 所有图像的检测结果
        """
        
        image_dir = Path(image_dir)
        if not image_dir.exists():
            raise FileNotFoundError(f"目录不存在: {image_dir}")
        
        # 支持的图像格式
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(image_dir.glob(f"*{ext}")))
            image_files.extend(list(image_dir.glob(f"*{ext.upper()}")))
        
        if len(image_files) == 0:
            print(f"⚠️  在 {image_dir} 中未找到图像文件")
            return []
        
        print(f"\n{'='*80}")
        print(f"📁 批量处理: {len(image_files)} 张图像")
        print(f"{'='*80}")
        
        results = []
        total_detections = 0
        total_stats = {}
        
        for i, image_file in enumerate(image_files, 1):
            print(f"\n{'─'*80}")
            print(f"[{i}/{len(image_files)}]")
            print(f"{'─'*80}")
            
            try:
                result = self.predict(
                    image_file, 
                    save_result=True, 
                    output_dir=output_dir,
                    verbose=verbose
                )
                results.append(result)
                total_detections += result['total_detections']
                
                # 累计统计
                for cls, count in result['statistics'].items():
                    total_stats[cls] = total_stats.get(cls, 0) + count
            
            except Exception as e:
                print(f"   ❌ 处理失败: {e}")
                continue
        
        # ✅ 简洁的批量统计
        print(f"\n{'='*80}")
        print(f"📈 批量处理统计")
        print(f"{'='*80}")
        print(f"   处理图像: {len(results)}/{len(image_files)}")
        print(f"   总检测数: {total_detections}")
        if results:
            print(f"   平均每张: {total_detections / len(results):.1f}")
        print(f"{'─'*80}")
        if total_stats:
            print(f"   各类别统计:")
            stats_items = []
            for cls_name in ['open_circuit', 'hotspot', 'diode', 'shadowing']:
                if cls_name in total_stats:
                    stats_items.append(f"{cls_name}: {total_stats[cls_name]}")
            print(f"   {', '.join(stats_items)}")
        else:
            print(f"   未检测到任何目标")
        print(f"{'='*80}\n")
        
        # 保存批量统计
        batch_summary = {
            'timestamp': datetime.now().isoformat(),
            'total_images': len(image_files),
            'processed_images': len(results),
            'total_detections': total_detections,
            'average_detections_per_image': total_detections / len(results) if results else 0,
            'class_statistics': total_stats,
            'results': results
        }
        
        summary_path = Path(output_dir) / "batch_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(batch_summary, f, indent=2, ensure_ascii=False)
        
        print(f"✅ 统计文件已保存: {summary_path}\n")
        
        return results


def main():
    """主函数"""
    
    parser = argparse.ArgumentParser(
        description='太阳能板热成像缺陷检测（生产环境）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单张图像
  python inference_production.py --image test.jpg
  
  # 批量处理
  python inference_production.py --dir images/
  
  # 不使用后处理
  python inference_production.py --image test.jpg --no-postprocess
  
  # 自定义置信度
  python inference_production.py --dir images/ --conf 0.35
  
  # 详细输出
  python inference_production.py --image test.jpg --verbose
        """
    )
    
    # 输入参数
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--image', type=str, help='单张图像路径')
    input_group.add_argument('--dir', type=str, help='图像目录路径（批量处理）')
    
    # 配置参数
    parser.add_argument('--config', type=str, default='config_production.yaml',
                       help='配置文件路径 (默认: config_production.yaml)')
    parser.add_argument('--conf', type=float, default=None,
                       help='置信度阈值 (覆盖配置文件)')
    parser.add_argument('--output', type=str, default='runs/production',
                       help='输出目录 (默认: runs/production)')
    
    # 功能开关
    parser.add_argument('--no-postprocess', action='store_true',
                       help='禁用后处理优化')
    parser.add_argument('--verbose', action='store_true',
                       help='显示详细信息')
    
    args = parser.parse_args()
    
    try:
        # 初始化检测器
        detector = ThermalDetector(
            config_path=args.config,
            use_postprocess=not args.no_postprocess
        )
        
        # 如果指定了置信度，覆盖配置文件
        if args.conf is not None:
            detector.conf = args.conf
            print(f"⚠️  置信度阈值已覆盖为: {args.conf}\n")
        
        # 单张图像
        if args.image:
            result = detector.predict(
                args.image, 
                output_dir=args.output, 
                verbose=args.verbose
            )
            print()  # 添加空行
        
        # 批量处理
        else:
            results = detector.predict_batch(
                args.dir, 
                output_dir=args.output,
                verbose=args.verbose
            )
    
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
        sys.exit(0)
    
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

