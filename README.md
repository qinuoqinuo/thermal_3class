# 太阳能板缺陷检测系统

基于YOLOv9的高精度太阳能板热成像缺陷检测系统，支持3类缺陷检测：
- **Hotspot** (热斑)
- **Diode** (二极管故障)
- **Open Circuit** (开路)

---

## 📁 项目结构

/Volumes/Untitled/ML/
├── thermal_datasets/ImageSet/    # 原始8类数据集
├── thermal_3class/                # 映射到3类的数据集
├── ThermalDetector/
│   └── Th_G_v9.pt                # 预训练模型
└── scripts/                       # 本项目脚本
├── 1_analyze_dataset.py      # 数据集分析
├── 2_test_pretrained.py      # 测试预训练模型
├── 3_train_3class.py         # 训练脚本
├── 4_high_precision_detect.py # 高精度检测
├── 5_evaluate.py             # 模型评估
├── run_all.sh                # 一键运行脚本
└── utils/
├── detector.py           # 检测器
├── tta.py                # 测试时增强
└── postprocess.py        # 后处理

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install ultralytics opencv-python matplotlib seaborn pyyaml

