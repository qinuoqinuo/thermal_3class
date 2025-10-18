from ultralytics import YOLO
import os

# 尝试加载模型
model_paths = [
    '/Volumes/Untitled/ML/scripts/runs/train/stage2_finetune/weights/best.pt',
    '/Volumes/Untitled/ML/runs/detect/train2/weights/best.pt'
]

for model_path in model_paths:
    if os.path.exists(model_path):
        print(f"✅ 找到模型: {model_path}")
        
        try:
            model = YOLO(model_path)
            print(f"✅ 模型加载成功！")
            print(f"📊 模型信息:")
            print(f"   - 类别数: {len(model.names)}")
            print(f"   - 类别名: {model.names}")
            print(f"   - 参数量: {sum(p.numel() for p in model.model.parameters()):,}")
            print()
            
            # 测试推理
            test_img = '/Volumes/Untitled/ML/thermal_3class/valid/images'
            if os.path.exists(test_img):
                import glob
                test_images = glob.glob(f"{test_img}/*.jpg")[:1]
                if test_images:
                    print(f"🧪 测试推理...")
                    results = model(test_images[0])
                    print(f"✅ 推理成功！")
                    print(f"   - 检测到 {len(results[0].boxes)} 个目标")
            
            print("=" * 60)
            print("🎉 模型完全可用！")
            print("=" * 60)
            break
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
    else:
        print(f"❌ 模型不存在: {model_path}")

