@echo off
REM YOLOv5s + CBAM 注意力机制训练脚本
REM 请先运行根目录的 voc2012_to_yolo.py，生成 D:/Python/VOC/VOC2012_YOLO/voc2012.yaml

cd /d %~dp0

set DATA_YAML=D:/Python/VOC/VOC2012_YOLO/voc2012.yaml
set CFG=models/yolov5s_cbam_voc.yaml
set WEIGHTS=yolov5s.pt
set IMG=640
set BATCH=16
set EPOCHS=120

python train.py ^
  --img %IMG% ^
  --batch-size %BATCH% ^
  --epochs %EPOCHS% ^
  --data "%DATA_YAML%" ^
  --cfg "%CFG%" ^
  --weights "%WEIGHTS%" ^
  --hyp data/hyps/hyp.VOC.yaml ^
  --optimizer SGD ^
  --cos-lr ^
  --cache ^
  --patience 60 ^
  --name voc2012_yolov5s_cbam_640

pause
