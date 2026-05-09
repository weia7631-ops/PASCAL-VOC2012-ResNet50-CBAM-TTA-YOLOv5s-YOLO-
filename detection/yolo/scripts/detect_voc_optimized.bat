@echo off
REM 预测脚本。根据你当前 F1 曲线，conf-thres 先用 0.33；漏检多可改成 0.20。

cd /d %~dp0

set WEIGHTS=runs/train/voc2012_yolov5s_640_optimized/weights/best.pt
set SOURCE=data/images

python detect.py ^
  --weights "%WEIGHTS%" ^
  --source "%SOURCE%" ^
  --img 640 ^
  --conf-thres 0.33 ^
  --iou-thres 0.50 ^
  --name voc2012_yolov5s_640_optimized_detect

pause
