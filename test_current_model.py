from ultralytics import YOLO

print(f"\n{'='*60}")
print(f"测试当前最佳模型")
print(f"{'='*60}")

# 加载最佳模型
model = YOLO('runs/train/stage1_frozen/weights/best.pt')

# 在验证集上测试
print("\n📊 验证集性能:")
results = model.val(data='thermal_3class.yaml')

print(f"\n{'='*60}")
print(f"性能指标")
print(f"{'='*60}")
print(f"mAP@50:        {results.box.map50:.3f}")
print(f"mAP@50-95:     {results.box.map:.3f}")
print(f"Precision:     {results.box.mp:.3f}")
print(f"Recall:        {results.box.mr:.3f}")

# 按类别显示
print(f"\n{'='*60}")
print(f"各类别性能")
print(f"{'='*60}")
for i, name in enumerate(['hotspot', 'diode', 'open_circuit']):
    print(f"{name:15s} - mAP@50: {results.box.maps[i]:.3f}")

# 测试推理速度
print(f"\n{'='*60}")
print(f"推理速度测试")
print(f"{'='*60}")
import time
import glob

# 找一张测试图片
test_images = glob.glob('/Volumes/Untitled/ML/thermal_3class/test/images/*.jpg')
if test_images:
    test_img = test_images[0]
    print(f"测试图片: {test_img}")
    
    # 预热
    _ = model(test_img)
    
    # 测速
    times = []
    for _ in range(10):
        start = time.time()
        _ = model(test_img, verbose=False)
        times.append(time.time() - start)
    
    avg_time = sum(times) / len(times)
    print(f"平均推理时间: {avg_time*1000:.1f} ms")
    print(f"推理速度: {1/avg_time:.1f} FPS")
else:
    print("未找到测试图片")

print(f"\n{'='*60}")
print(f"结论: 如果 mAP@50 > 60%，可以直接进入阶段2")
print(f"{'='*60}")
