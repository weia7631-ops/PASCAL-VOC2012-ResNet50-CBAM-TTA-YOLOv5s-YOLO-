@echo off
REM YOLOv5s + CBAM 预测脚本
REM 把 SOURCE 改成你的测试图片或文件夹路径

cd /d %~dp0

set WEIGHTS=runs/train/voc2012_yolov5s_cbam_640/weights/best.pt
set SOURCE=D:/Python/VOC/VOC2012_YOLO/images/val
set IMG=640
set CONF=0.33

python detect.py ^
  --weights "%WEIGHTS%" ^
  --source "%SOURCE%" ^
  --img %IMG% ^
  --conf-thres %CONF% ^
  --iou-thres 0.45 ^
  --name voc2012_yolov5s_cbam_detect

pause
