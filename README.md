# 遥感图像建筑物提取 — 课程报告复现项目

本仓库复现报告《基于深度学习的遥感图像建筑物提取技术研究》中的实验。

- **数据集**：Massachusetts Buildings Dataset（Mnih, 2013）。1500×1500 航拍正射影像，分辨率 1 m。Train/Val/Test = 137 / 4 / 10。
- **方法**：U-Net (ResNet-34)、DeepLabV3+ (ResNet-50)、SegFormer-B2。
- **损失**：BCE + Dice (1:1)。
- **优化器**：AdamW + Poly 学习率（power=0.9），AMP 混合精度。

## 环境

```
conda activate ssvepnet_rs
# 依赖见 requirements 段；关键包：torch 2.6+cu124, segmentation_models_pytorch 0.5,
# transformers 5.x, albumentations 2.x, timm 1.x
```

## 复现

```
# 1) 下载数据
python scripts/download_mass_buildings.py

# 2) 三模型训练 + 测试 + 可视化 (默认 40 epoch)
bash scripts/train_all.sh 40

# 3) 汇总指标 & 生成 LaTeX 表格
python scripts/aggregate_results.py

# 4) 训练曲线图
python scripts/plot_curves.py
```

产物在 `outputs/<tag>/`、`checkpoints/<tag>_best.pt`，
汇总在 `outputs/summary.json`，可视化在 `outputs/visualizations/`。

## 目录结构

```
configs/         统一基础配置 + 每模型差异
datasets/        Mass Buildings 数据集 + Dataset 实现
models/factory.py  3 个模型工厂
losses/bce_dice.py BCE + Dice 损失
engine/train.py    训练入口
engine/evaluate.py 测试评估（含 P/R/F1/IoU/BF/Params/FLOPs/Latency）
engine/visualize.py 三模型并排可视化
utils/metrics.py   分割指标实现（含 Boundary-F1）
utils/config.py    YAML 配置加载
scripts/           下载 / 训练 / 汇总 / 绘图脚本
```
