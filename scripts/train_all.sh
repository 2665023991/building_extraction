#!/usr/bin/env bash
# Sequentially train U-Net -> DeepLabV3+ -> SegFormer-B2.
# Usage:  bash scripts/train_all.sh [epochs]
set -e
EP=${1:-40}
cd "$(dirname "$0")/.."

echo "=========================================="
echo "  Training U-Net (ResNet-34), epochs=$EP"
echo "=========================================="
python -u -m engine.train --cfg configs/unet.yaml --epochs $EP

echo "=========================================="
echo "  Training DeepLabV3+ (ResNet-50), epochs=$EP"
echo "=========================================="
python -u -m engine.train --cfg configs/deeplabv3p.yaml --epochs $EP

echo "=========================================="
echo "  Training SegFormer-B2, epochs=$EP"
echo "=========================================="
python -u -m engine.train --cfg configs/segformer.yaml --epochs $EP

echo "=========================================="
echo "  Test-set evaluation"
echo "=========================================="
python -u -m engine.evaluate --tag unet_resnet34       --cfg configs/unet.yaml
python -u -m engine.evaluate --tag deeplabv3p_resnet50 --cfg configs/deeplabv3p.yaml
python -u -m engine.evaluate --tag segformer_b2        --cfg configs/segformer.yaml

echo "=========================================="
echo "  Visualizations"
echo "=========================================="
python -u -m engine.visualize \
  --tags unet_resnet34 deeplabv3p_resnet50 segformer_b2 \
  --cfgs configs/unet.yaml configs/deeplabv3p.yaml configs/segformer.yaml \
  --split test --n 6

echo "done."
