#!/usr/bin/env bash
# YOLOv5s + CBAM 注意力机制训练脚本
set -e
cd "$(dirname "$0")"

DATA_YAML="D:/Python/VOC/VOC2012_YOLO/voc2012.yaml"
CFG="models/yolov5s_cbam_voc.yaml"
WEIGHTS="yolov5s.pt"
IMG=640
BATCH=16
EPOCHS=120

python train.py \
  --img "$IMG" \
  --batch-size "$BATCH" \
  --epochs "$EPOCHS" \
  --data "$DATA_YAML" \
  --cfg "$CFG" \
  --weights "$WEIGHTS" \
  --hyp data/hyps/hyp.VOC.yaml \
  --optimizer SGD \
  --cos-lr \
  --cache \
  --patience 60 \
  --name voc2012_yolov5s_cbam_640
