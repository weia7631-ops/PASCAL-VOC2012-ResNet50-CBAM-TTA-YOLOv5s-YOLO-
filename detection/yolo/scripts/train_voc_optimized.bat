@echo off
REM YOLOv5 VOC2012 优化训练脚本：不改变模型结构，只改训练策略与参数
REM 请先运行根目录的 voc2012_to_yolo.py，生成 D:/Python/VOC/VOC2012_YOLO/voc2012.yaml

cd /d %~dp0

set DATA_YAML=D:/Python/VOC/VOC2012_YOLO/voc2012.yaml
set WEIGHTS=yolov5s.pt
set IMG=640
set BATCH=16
set EPOCHS=100

python train.py ^
  --img %IMG% ^
  --batch-size %BATCH% ^
  --epochs %EPOCHS% ^
  --data "%DATA_YAML%" ^
  --weights "%WEIGHTS%" ^
  --hyp data/hyps/hyp.VOC.yaml ^
  --optimizer SGD ^
  --cos-lr ^
  --cache ^
  --patience 50 ^
  --name voc2012_yolov5s_640_optimized

pause
