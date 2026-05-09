#!/usr/bin/env bash
# YOLOv5 VOC2012 优化训练脚本：不改变模型结构，只改训练策略与参数
set -e
cd "$(dirname "$0")"

DATA_YAML="D:/Python/VOC/VOC2012_YOLO/voc2012.yaml"
WEIGHTS="yolov5s.pt"
IMG=640
BATCH=16
EPOCHS=100

python train.py \
  --img "$IMG" \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --data "$DATA_YAML" \
  --weights "$WEIGHTS" \
  --hyp data/hyps/hyp.VOC.yaml \
  --optimizer SGD \
  --cos-lr \
  --cache \
  --patience 50 \
  --name voc2012_yolov5s_640_optimized
