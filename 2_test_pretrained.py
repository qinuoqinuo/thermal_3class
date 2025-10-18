"""
测试预训练模型Th_G_v9.pt在3类数据集上的基线性能
"""
from ultralytics import YOLO
from pathlib import Path
import yaml

class PretrainedModelTester:
    def __init__(self, model_path, data_yaml=None):
        self.model_path = model_path
        
        # 检查模型文件是否存在
        if not Path(model_path).exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 智能查找或创建配置文件
        self.data_yaml = self._find_or_create_yaml(data_yaml)
        
        print(f"✅ 加载模型: {model_path}")
        self.model = YOLO(model_path)
        
        # 查看模型信息
        print(f"\n模型信息:")
        print(f"  类别数: {self.model.model.nc}")
        print(f"  类别名称: {self.model.names}")
    
    def _find_or_create_yaml(self, specified_yaml=None):
        """智能查找或创建YAML配置文件"""
        
        # 情况1: 用户指定了文件
        if specified_yaml:
            if Path(specified_yaml).exists():
                print(f"✅ 使用指定的配置文件: {specified_yaml}")
                return specified_yaml
            else:
                print(f"⚠️  指定的配置文件不存在: {specified_yaml}")
        
        # 情况2: 自动查找当前目录的 .yaml 文件
        current_dir = Path.cwd()
        yaml_files = list(current_dir.glob('*.yaml'))
        
        if yaml_files:
            # 优先使用 data.yaml
            if (current_dir / 'data.yaml').exists():
                print(f"✅ 找到配置文件: data.yaml")
                return 'data.yaml'
            
            # 否则使用第一个找到的 .yaml 文件
            yaml_file = yaml_files[0].name
            print(f"✅ 找到配置文件: {yaml_file}")
            return yaml_file
        
        # 情况3: 没有找到任何 .yaml 文件，创建一个
        print(f"⚠️  未找到配置文件，自动创建 data.yaml")
        return self._create_yaml('data.yaml')
    
    def _create_yaml(self, output_path='data.yaml'):
        """创建3类数据集配置文件"""
        
        # 尝试自动检测数据集路径
        possible_paths = [
            '/Volumes/Untitled/ML/thermal_3class',
            './thermal_3class',
            '../thermal_3class',
        ]
        
        dataset_path = None
        for path in possible_paths:
            if Path(path).exists():
                dataset_path = path
                break
        
        if dataset_path is None:
            print("⚠️  警告: 未找到数据集目录，使用默认路径")
            dataset_path = '/Volumes/Untitled/ML/thermal_3class'
        
        data_config = {
            'path': dataset_path,
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': 3,
            'names': ['hotspot', 'diode', 'open_circuit']
        }
        
        with open(output_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False, sort_keys=False)
        
        print(f"✅ 已创建配置文件: {output_path}")
        print(f"   数据集路径: {dataset_path}")
        
        # 验证路径是否存在
        if not Path(dataset_path).exists():
            print(f"⚠️  警告: 数据集路径不存在，请检查配置文件并修改路径")
        
        return output_path
    
    def test_single_image(self, image_path, conf=0.25):
        """测试单张图片"""
        print(f"\n{'='*60}")
        print(f"测试图片: {image_path}")
        print(f"{'='*60}")
        
        results = self.model(image_path, conf=conf, verbose=False)
        
        for r in results:
            boxes = r.boxes
            print(f"检测到 {len(boxes)} 个目标:")
            
            for box in boxes:
                class_id = int(box.cls)
                conf = float(box.conf)
                class_name = self.model.names[class_id]
                
                print(f"  - {class_name} (ID={class_id}): {conf:.2%}")
        
        # 保存结果
        output_path = f"test_result_{Path(image_path).stem}.jpg"
        results[0].save(output_path)
        print(f"\n✅ 结果已保存: {output_path}")
    
    def validate_on_dataset(self, conf=0.25, iou=0.45):
        """在验证集上评估"""
        print(f"\n{'='*60}")
        print(f"在验证集上评估模型性能")
        print(f"配置文件: {self.data_yaml}")
        print(f"{'='*60}")
        
        try:
            results = self.model.val(
                data=self.data_yaml,
                conf=conf,
                iou=iou,
                split='val',
                save_json=True,
                plots=True
            )
            
            print(f"\n{'='*60}")
            print("评估结果:")
            print(f"{'='*60}")
            print(f"mAP@0.5:      {results.box.map50:.4f} ({results.box.map50*100:.2f}%)")
            print(f"mAP@0.5:0.95: {results.box.map:.4f} ({results.box.map*100:.2f}%)")
            print(f"Precision:    {results.box.mp:.4f} ({results.box.mp*100:.2f}%)")
            print(f"Recall:       {results.box.mr:.4f} ({results.box.mr*100:.2f}%)")
            
            # 分类别指标
            class_names = ['hotspot', 'diode', 'open_circuit']
            print(f"\n分类别指标:")
            
            for i, name in enumerate(class_names):
                if i < len(results.box.ap50):
                    print(f"\n  {name}:")
                    print(f"    Precision: {results.box.p[i]:.4f} ({results.box.p[i]*100:.2f}%)")
                    print(f"    Recall:    {results.box.r[i]:.4f} ({results.box.r[i]*100:.2f}%)")
                    print(f"    mAP@0.5:   {results.box.ap50[i]:.4f} ({results.box.ap50[i]*100:.2f}%)")
            
            # 判断是否需要微调
            if results.box.map50 < 0.90:
                print(f"\n⚠️  mAP@0.5 < 90%，建议进行微调训练！")
            else:
                print(f"\n✅ mAP@0.5 >= 90%，可以直接使用或进一步优化！")
            
            return results
            
        except Exception as e:
            print(f"\n❌ 评估失败: {e}")
            print(f"提示: 请检查配置文件 {self.data_yaml} 中的路径是否正确")
            return None


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='测试预训练模型')
    parser.add_argument('--model', type=str,
                       default='/Volumes/Untitled/ML/ThermalDetector/Th_G_v9.pt',
                       help='模型路径')
    parser.add_argument('--data', type=str,
                       help='数据配置文件（可选，会自动查找）')
    parser.add_argument('--image', type=str,
                       help='测试单张图片')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.45,
                       help='IoU阈值')
    parser.add_argument('--skip-val', action='store_true',
                       help='跳过验证集评估')
    
    args = parser.parse_args()
    
    # 创建测试器（会自动查找或创建配置文件）
    tester = PretrainedModelTester(
        model_path=args.model,
        data_yaml=args.data  # 可以是 None，会自动处理
    )
    
    # 如果指定了单张图片，测试它
    if args.image:
        if Path(args.image).exists():
            tester.test_single_image(args.image, conf=args.conf)
        else:
            print(f"❌ 图片不存在: {args.image}")
    else:
        # 否则测试测试集中的第一张图片
        # 从配置文件读取数据集路径
        try:
            with open(tester.data_yaml, 'r') as f:
                config = yaml.safe_load(f)
                dataset_path = Path(config['path'])
                test_dir = dataset_path / 'test' / 'images'
        except:
            test_dir = Path('/Volumes/Untitled/ML/thermal_3class/test/images')
        
        if test_dir.exists():
            test_images = list(test_dir.glob('*.jpg')) + list(test_dir.glob('*.png'))
            if test_images:
                print(f"\n找到 {len(test_images)} 张测试图片")
                tester.test_single_image(str(test_images[0]), conf=args.conf)
            else:
                print(f"⚠️  测试集目录中没有图片: {test_dir}")
        else:
            print(f"⚠️  测试集目录不存在: {test_dir}")
            print(f"提示: 请检查配置文件 {tester.data_yaml} 中的路径")
    
    # 在验证集上评估
    if not args.skip_val:
        tester.validate_on_dataset(conf=args.conf, iou=args.iou)


if __name__ == '__main__':
    main()

