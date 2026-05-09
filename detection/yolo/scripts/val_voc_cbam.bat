@echo off
REM YOLOv5s + CBAM 验证脚本

cd /d %~dp0

set DATA_YAML=D:/Python/VOC/VOC2012_YOLO/voc2012.yaml
set WEIGHTS=runs/train/voc2012_yolov5s_cbam_640/weights/best.pt
set IMG=640

python val.py ^
  --weights "%WEIGHTS%" ^
  --data "%DATA_YAML%" ^
  --img %IMG% ^
  --conf-thres 0.001 ^
  --iou-thres 0.50 ^
  --name voc2012_yolov5s_cbam_val

pause
