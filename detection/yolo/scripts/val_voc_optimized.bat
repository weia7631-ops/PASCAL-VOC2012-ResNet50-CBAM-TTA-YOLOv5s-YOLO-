@echo off
REM 验证优化后的 YOLOv5 模型。mAP 验证建议 conf-thres 保持 0.001。

cd /d %~dp0

set DATA_YAML=D:/Python/VOC/VOC2012_YOLO/voc2012.yaml
set WEIGHTS=runs/train/voc2012_yolov5s_640_optimized/weights/best.pt

python val.py ^
  --weights "%WEIGHTS%" ^
  --data "%DATA_YAML%" ^
  --img 640 ^
  --conf-thres 0.001 ^
  --iou-thres 0.50 ^
  --name voc2012_yolov5s_640_optimized_val

pause
