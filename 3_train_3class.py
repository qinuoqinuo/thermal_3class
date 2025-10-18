"""
在3类数据集上微调模型
"""
from ultralytics import YOLO
from pathlib import Path
import yaml

class ThreeClassTrainer:
    def __init__(self, pretrained_model, data_yaml, use_official=True):
        self.pretrained_model = pretrained_model
        self.data_yaml = data_yaml
        self.use_official = use_official  # 新增参数
        
        print(f"{'='*60}")
        print(f"初始化训练器")
        print(f"{'='*60}")
        
        if use_official:
            # 使用官方预训练模型
            official_models = {
                'n': 'yolov8n.pt',
                's': 'yolov8s.pt',
                'm': 'yolov8m.pt',
                'l': 'yolov8l.pt',
                'x': 'yolov8x.pt'
            }
            self.model_to_use = official_models['m']  # 默认使用 medium
            print(f"✅ 使用官方预训练模型: {self.model_to_use}")
        else:
            # 使用自定义模型（需要确保类别匹配）
            if not Path(pretrained_model).exists():
                raise FileNotFoundError(f"模型文件不存在: {pretrained_model}")
            self.model_to_use = pretrained_model
            print(f"⚠️  使用自定义模型: {pretrained_model}")
            print(f"   注意：如果类别不匹配，训练可能失败！")
        
        print(f"数据配置: {data_yaml}")
        
        if not Path(data_yaml).exists():
            raise FileNotFoundError(f"数据配置不存在: {data_yaml}")
    
    def train_stage1_frozen(self, epochs=50, batch=16):
        """
        阶段1: 冻结骨干网络，快速适应3类
        """
        print(f"\n{'='*60}")
        print(f"阶段1: 冻结骨干网络训练")
        print(f"{'='*60}")
        
        model = YOLO(self.model_to_use)  # 使用处理后的模型路径
        
        results = model.train(
            data=self.data_yaml,
            epochs=epochs,
            imgsz=640,
            batch=batch,
            patience=20,
            freeze=10,  # 冻结前10层
            optimizer='SGD',
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            project='runs/train',
            name='stage1_frozen',
            exist_ok=True,
            pretrained=True,
            verbose=True,
            seed=42,
            deterministic=True,
            plots=True,
            save=True,
            save_period=10,
            # 数据增强（轻微，因为数据已增强过）
            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.3,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.0,
            mosaic=0.5,
            mixup=0.0
        )
        
        print(f"\n✅ 阶段1训练完成")
        print(f"最佳模型: runs/train/stage1_frozen/weights/best.pt")
        
        return results
    
    def train_stage2_finetune(self, stage1_model, epochs=150, batch=8):
        """
        阶段2: 全局微调，提升精度
        """
        print(f"\n{'='*60}")
        print(f"阶段2: 全局微调")
        print(f"{'='*60}")
        
        model = YOLO(stage1_model)
        
        results = model.train(
            data=self.data_yaml,
            epochs=epochs,
            imgsz=640,
            batch=batch,
            patience=50,
            optimizer='AdamW',
            lr0=0.0005,
            lrf=0.0001,
            cos_lr=True,
            weight_decay=0.0005,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            project='runs/train',
            name='stage2_finetune',
            exist_ok=True,
            verbose=True,
            seed=42,
            deterministic=True,
            plots=True,
            save=True,
            save_period=20,
            # 数据增强
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            degrees=0.0,
            translate=0.1,
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.0,
            mosaic=1.0,
            mixup=0.1,
            copy_paste=0.0
        )
        
        print(f"\n✅ 阶段2训练完成")
        print(f"最佳模型: runs/train/stage2_finetune/weights/best.pt")
        
        return results
    
    def train_full_pipeline(self):
        """
        完整训练流程
        """
        print(f"\n{'='*60}")
        print(f"开始完整训练流程")
        print(f"{'='*60}\n")
        
        # 阶段1
        print(">>> 开始阶段1训练...")
        results_stage1 = self.train_stage1_frozen(epochs=50, batch=16)
        
        # 阶段2
        print("\n>>> 开始阶段2训练...")
        stage1_best = 'runs/train/stage1_frozen/weights/best.pt'
        results_stage2 = self.train_stage2_finetune(stage1_best, epochs=150, batch=8)
        
        print(f"\n{'='*60}")
        print(f"训练完成！")
        print(f"{'='*60}")
        print(f"阶段1最佳模型: runs/train/stage1_frozen/weights/best.pt")
        print(f"阶段2最佳模型: runs/train/stage2_finetune/weights/best.pt")
        print(f"\n建议使用阶段2的最佳模型进行推理")
        
        return results_stage1, results_stage2


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='训练3类太阳能板缺陷检测模型')
    parser.add_argument('--model', type=str,
                       default='/Volumes/Untitled/ML/ThermalDetector/Th_G_v9.pt',
                       help='预训练模型路径（仅当use_custom=True时使用）')
    parser.add_argument('--data', type=str,
                       default='thermal_3class.yaml',
                       help='数据配置文件')
    parser.add_argument('--stage', type=int, choices=[1, 2], default=0,
                       help='训练阶段 (1=冻结训练, 2=微调, 0=完整流程)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--use_custom', action='store_true',
                       help='使用自定义预训练模型（默认使用官方YOLOv8）')
    
    args = parser.parse_args()
    
    # 创建数据配置文件（如果不存在）
    if not Path(args.data).exists():
        print(f"数据配置文件不存在，创建新的...")
        data_config = {
            'path': '/Volumes/Untitled/ML/thermal_3class',
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': 3,
            'names': ['hotspot', 'diode', 'open_circuit']
        }
        with open(args.data, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        print(f"✅ 已创建: {args.data}")
    
    # 初始化训练器
    trainer = ThreeClassTrainer(
        pretrained_model=args.model,
        data_yaml=args.data,
        use_official=not args.use_custom  # 默认使用官方模型
    )
    
    # 根据参数执行训练
    if args.stage == 1:
        trainer.train_stage1_frozen(epochs=args.epochs, batch=args.batch)
    elif args.stage == 2:
        stage1_model = 'runs/train/stage1_frozen/weights/best.pt'
        if not Path(stage1_model).exists():
            print(f"❌ 阶段1模型不存在: {stage1_model}")
            print(f"请先运行阶段1训练: python 3_train_3class.py --stage 1")
            return
        trainer.train_stage2_finetune(stage1_model, epochs=args.epochs, batch=args.batch)
    else:
        # 完整流程
        trainer.train_full_pipeline()


if __name__ == '__main__':
    main()

