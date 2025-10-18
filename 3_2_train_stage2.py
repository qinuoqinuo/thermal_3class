"""
3_2_train_stage2.py
阶段2: 全局微调训练脚本

特性:
- Mac M4 MPS 加速优化
- 每个 epoch 自动保存权重（支持断点续训）
- 防止 MPS bug 的保护机制
- 16GB 内存优化配置

使用方法:
    python 3_2_train_stage2.py              # 新训练
    python 3_2_train_stage2.py --resume     # 断点续训
"""

import argparse
from ultralytics import YOLO
import torch
from pathlib import Path
import sys

def check_stage1_model():
    """检查阶段1模型是否存在"""
    stage1_model = Path('runs/train/stage1_frozen/weights/best.pt')
    if not stage1_model.exists():
        print(f"❌ 错误: 找不到阶段1模型")
        print(f"   路径: {stage1_model}")
        print(f"   请先完成阶段1训练")
        sys.exit(1)
    return str(stage1_model)

def check_resume_checkpoint():
    """检查是否有断点可以恢复"""
    checkpoint = Path('runs/train/stage2_finetune/weights/last.pt')
    if checkpoint.exists():
        return str(checkpoint)
    return None

def setup_device():
    """配置设备和参数（Mac M4 16GB 优化）"""
    if torch.backends.mps.is_available():
        device = 'mps'
        # Mac M4 16GB 优化配置
        batch = 8          # M4 可以用 8
        workers = 4        # M4 性能核心数
        imgsz = 640        # 保持标准尺寸
        print("✅ 检测到 Mac MPS (M4)")
        print(f"   内存: 16GB")
        print(f"   Batch: {batch}")
        print(f"   Workers: {workers}")
    elif torch.cuda.is_available():
        device = '0'
        batch = 16
        workers = 8
        imgsz = 640
        print("✅ 使用 CUDA GPU")
    else:
        device = 'cpu'
        batch = 4
        workers = 2
        imgsz = 416
        print("⚠️  使用 CPU（性能较低）")
    
    return device, batch, workers, imgsz

def train_stage2(resume=False):
    """阶段2训练主函数"""
    
    print(f"\n{'='*70}")
    print(f"阶段2: 全局微调训练")
    print(f"{'='*70}")
    
    # 检查是否断点续训
    if resume:
        checkpoint = check_resume_checkpoint()
        if checkpoint:
            print(f"📂 断点续训模式")
            print(f"   检查点: {checkpoint}")
            model_path = checkpoint
            is_resume = True
        else:
            print(f"⚠️  未找到断点，从阶段1模型开始")
            model_path = check_stage1_model()
            is_resume = False
    else:
        print(f"📂 新训练模式")
        model_path = check_stage1_model()
        is_resume = False
        print(f"   基础模型: {model_path}")
    
    # 显示当前性能（如果是新训练）
    if not is_resume:
        print(f"\n{'='*70}")
        print(f"阶段1性能基线")
        print(f"{'='*70}")
        print(f"  mAP@50:        65.2%")
        print(f"  mAP@50-95:     47.4%")
        print(f"  Precision:     71.6%")
        print(f"  Recall:        58.0%")
        print(f"  ")
        print(f"  类别性能:")
        print(f"    hotspot:       59.4%")
        print(f"    diode:         48.8%")
        print(f"    open_circuit:  33.9%")
    
    # 配置设备
    device, batch, workers, imgsz = setup_device()
    
    print(f"\n{'='*70}")
    print(f"训练配置")
    print(f"{'='*70}")
    print(f"  设备:          {device}")
    print(f"  图像尺寸:      {imgsz}")
    print(f"  Batch Size:    {batch}")
    print(f"  Workers:       {workers}")
    print(f"  训练轮数:      120 epochs")
    print(f"  保存频率:      每 1 epoch")
    print(f"  早停耐心:      40 epochs")
    
    print(f"\n{'='*70}")
    print(f"优化目标")
    print(f"{'='*70}")
    print(f"  🎯 提升 Recall: 58% → 70-80%")
    print(f"  🎯 提升 mAP@50: 65% → 75-85%")
    print(f"  🎯 改善 open_circuit: 34% → 50-60%")
    
    # 加载模型
    print(f"\n{'='*70}")
    print(f"加载模型...")
    print(f"{'='*70}")
    
    try:
        model = YOLO(model_path)
        print(f"✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        sys.exit(1)
    
    # 开始训练
    print(f"\n{'='*70}")
    print(f"开始训练...")
    print(f"{'='*70}")
    print(f"⏰ 预计时间: 4-8 小时 (Mac M4 MPS)")
    print(f"💾 权重保存: runs/train/stage2_finetune/weights/")
    print(f"📊 训练日志: runs/train/stage2_finetune/")
    print(f"\n提示:")
    print(f"  - 如遇到 MPS 错误，脚本会自动保存当前进度")
    print(f"  - 使用 Ctrl+C 可安全停止训练")
    print(f"  - 重启后使用 --resume 参数继续训练")
    print(f"{'='*70}\n")
    
    try:
        if is_resume:
            # 断点续训
            results = model.train(
                resume=True,
                device=device
            )
        else:
            # 新训练
            results = model.train(
                data='thermal_3class.yaml',
                device=device,
                epochs=120,
                imgsz=imgsz,
                batch=batch,
                workers=workers,
                patience=40,
                
                # 优化器配置（AdamW + 余弦学习率）
                optimizer='AdamW',
                lr0=0.0005,
                lrf=0.00005,
                momentum=0.937,
                weight_decay=0.0005,
                warmup_epochs=5.0,
                warmup_momentum=0.8,
                warmup_bias_lr=0.1,
                cos_lr=True,
                
                # 损失权重（提升 Recall）
                box=8.5,
                cls=0.5,
                dfl=1.5,
                
                # 保存配置（每个 epoch 保存）
                project='runs/train',
                name='stage2_finetune',
                exist_ok=True,
                save=True,
                save_period=1,      # ⭐ 每1个epoch保存一次
                
                # 日志和可视化
                verbose=True,
                plots=True,
                
                # 数据增强（针对热成像特点优化）
                hsv_h=0.015,
                hsv_s=0.7,
                hsv_v=0.4,
                degrees=5.0,
                translate=0.1,
                scale=0.5,
                shear=0.0,
                perspective=0.0,
                flipud=0.0,
                fliplr=0.5,
                mosaic=1.0,
                mixup=0.15,
                copy_paste=0.1,
                
                # 验证配置
                val=True,
                
                # 混合精度训练（Mac M4 支持）
                amp=True,
                
                # 其他配置
                seed=42,
                deterministic=False,  # MPS 下设为 False 更稳定
                rect=False,           # MPS 下不用矩形训练
                close_mosaic=10,      # 最后10轮关闭mosaic
            )
        
        print(f"\n{'='*70}")
        print(f"✅ 训练完成！")
        print(f"{'='*70}")
        
        # 验证最终性能
        print(f"\n正在验证最终模型...")
        best_model = YOLO('runs/train/stage2_finetune/weights/best.pt')
        val_results = best_model.val(data='thermal_3class.yaml')
        
        print(f"\n{'='*70}")
        print(f"📊 最终性能对比")
        print(f"{'='*70}")
        print(f"{'指标':<15s} {'阶段1':>10s} {'阶段2':>10s} {'提升':>10s}")
        print(f"{'-'*70}")
        print(f"{'mAP@50':<15s} {65.2:>9.1f}% {val_results.box.map50*100:>9.1f}% {(val_results.box.map50-0.652)*100:>+9.1f}%")
        print(f"{'mAP@50-95':<15s} {47.4:>9.1f}% {val_results.box.map*100:>9.1f}% {(val_results.box.map-0.474)*100:>+9.1f}%")
        print(f"{'Precision':<15s} {71.6:>9.1f}% {val_results.box.mp*100:>9.1f}% {(val_results.box.mp-0.716)*100:>+9.1f}%")
        print(f"{'Recall':<15s} {58.0:>9.1f}% {val_results.box.mr*100:>9.1f}% {(val_results.box.mr-0.580)*100:>+9.1f}%")
        
        print(f"\n{'='*70}")
        print(f"各类别性能对比")
        print(f"{'='*70}")
        class_names = ['hotspot', 'diode', 'open_circuit']
        stage1_maps = [0.594, 0.488, 0.339]
        for i, name in enumerate(class_names):
            stage2_map = val_results.box.maps[i]
            improvement = (stage2_map - stage1_maps[i]) * 100
            print(f"{name:<15s} {stage1_maps[i]*100:>9.1f}% {stage2_map*100:>9.1f}% {improvement:>+9.1f}%")
        
        print(f"\n{'='*70}")
        print(f"模型文件")
        print(f"{'='*70}")
        print(f"  最佳模型: runs/train/stage2_finetune/weights/best.pt")
        print(f"  最新模型: runs/train/stage2_finetune/weights/last.pt")
        print(f"  所有权重: runs/train/stage2_finetune/weights/epoch*.pt")
        
        print(f"\n{'='*70}")
        print(f"🎉 下一步")
        print(f"{'='*70}")
        print(f"  1. 测试模型:")
        print(f"     python -c \"from ultralytics import YOLO; \\")
        print(f"                 YOLO('runs/train/stage2_finetune/weights/best.pt').predict('test.jpg', save=True)\"")
        print(f"  ")
        print(f"  2. 导出模型:")
        print(f"     python -c \"from ultralytics import YOLO; \\")
        print(f"                 YOLO('runs/train/stage2_finetune/weights/best.pt').export(format='onnx')\"")
        print(f"{'='*70}\n")
        
        return results
        
    except KeyboardInterrupt:
        print(f"\n\n{'='*70}")
        print(f"⚠️  训练被用户中断")
        print(f"{'='*70}")
        print(f"✅ 进度已自动保存")
        print(f"📂 检查点: runs/train/stage2_finetune/weights/last.pt")
        print(f"\n使用以下命令继续训练:")
        print(f"  python 3_2_train_stage2.py --resume")
        print(f"{'='*70}\n")
        sys.exit(0)
        
    except Exception as e:
        print(f"\n\n{'='*70}")
        print(f"❌ 训练出错")
        print(f"{'='*70}")
        print(f"错误信息: {e}")
        print(f"\n如果是 MPS 相关错误:")
        print(f"  1. 检查是否有保存的权重: ls runs/train/stage2_finetune/weights/")
        print(f"  2. 使用断点续训: python 3_2_train_stage2.py --resume")
        print(f"  3. 或切换到 CPU: 修改脚本中 device='cpu'")
        print(f"{'='*70}\n")
        raise

def main():
    parser = argparse.ArgumentParser(description='阶段2训练脚本')
    parser.add_argument('--resume', action='store_true', 
                       help='从上次中断处继续训练')
    args = parser.parse_args()
    
    train_stage2(resume=args.resume)

if __name__ == '__main__':
    main()

