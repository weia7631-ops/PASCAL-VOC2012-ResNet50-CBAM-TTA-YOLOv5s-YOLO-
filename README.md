# PASCAL VOC2012 图像分类与目标检测综合实践项目

## 一、项目介绍

本项目基于 PASCAL VOC 2012 数据集完成计算机视觉综合实践任务，主要包含两个部分：

1. 图像分类任务：基于 ResNet-50 构建 PASCAL VOC2012 多标签图像分类模型，并进一步加入 CBAM 注意力机制、TTA 测试时增强和图像尺寸调整等改进方法。
2. 目标检测任务：基于 YOLOv5s 完成 PASCAL VOC2012 目标检测任务，并进行训练、验证、推理和结果分析。

PASCAL VOC2012 是计算机视觉领域常用的公开数据集，包含 20 个目标类别，可用于图像分类、目标检测和语义分割等任务。数据集中每张图像可能包含多个类别目标，因此图像分类任务采用多标签分类方式；目标检测任务则需要预测目标类别及其边界框位置。PASCAL VOC 数据集包含 20 个常见类别，并广泛用于检测、分类和分割任务。数据集训练验证数据包含图像和对应标注文件。  

### 数据集下载地址

PASCAL VOC2012 官方数据集页面：

```text
https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/
```

VOC2012 trainval 数据下载地址：

```
http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
```

如果官方下载较慢，也可以使用镜像或 Kaggle 版本，但最终目录结构应保持与 VOC2012 官方格式一致。

解压后建议数据集结构如下：

```
VOCdevkit/
└─ VOC2012/
   ├─ Annotations/
   ├─ ImageSets/
   │  ├─ Main/
   │  ├─ Segmentation/
   │  └─ Layout/
   ├─ JPEGImages/
   ├─ SegmentationClass/
   └─ SegmentationObject/
```

## 二、项目文件框架及对应作用

本项目建议整理为如下结构：

```
VOC_Project/
├─ README.md
├─ requirements_classification.txt
│
├─ classification/
│  ├─ code/
│  │  ├─ augmentation_configs.py
│  │  ├─ build_voc_multilabel_csv.py
│  │  ├─ check_voc_dataset.py
│  │  ├─ member3_analysis.py
│  │  ├─ predict_single_image.py
│  │  ├─ predict_single_image_cbam.py
│  │  ├─ train_classifier.py
│  │  ├─ train_classifier_resnet50.py
│  │  ├─ train_resnet50_cbam.py
│  │  ├─ train_resnet50_cbam_tta_finetune.py
│  │  ├─ train_resnet50_cbam_img384_tta_finetune.py
│  │  └─ voc_multilabel_dataset.py
│  │
│  ├─ data/
│  │  ├─ VOCdevkit/
│  │  │  └─ VOC2012/
│  │  │     ├─ Annotations/
│  │  │     ├─ JPEGImages/
│  │  │     └─ ImageSets/
│  │  │        └─ Main/
│  │  ├─ voc_multilabel_train.csv
│  │  ├─ voc_multilabel_val.csv
│  │  └─ voc_multilabel_test.csv
│  │
│  ├─ experiments/
│  │  ├─ resnet50/
│  │  ├─ resnet50_cbam/
│  │  ├─ resnet50_cbam_tta/
│  │  └─ resnet50_cbam_img384_tta/
│  │
│  ├─ outputs/
│  │  ├─ predictions/
│  │  ├─ figures/
│  │  └─ report_images/
│  │
│  └─ check_outputs/
│     ├─ dataset_check/
│     └─ label_visualization/


├─ detection/
└─ yolo/
│  ├─ .github/
│  ├─ __pycache__/
│  ├─ data/
│  ├─ models/
│  ├─ runs/
│  ├─ scripts/
│  ├─ utils/
│  │
│  ├─ benchmarks.py
│  ├─ detect.py
│  ├─ export.py
│  ├─ hubconf.py
│  ├─ train.py
│  ├─ val.py
│  │
│  ├─ train_voc_cbam.sh
│  ├─ train_voc_optimized.sh
│  │
│  ├─ requirements.txt
│  ├─ README.md
│  ├─ README.zh-CN.md
│  ├─ pyproject.toml
│  ├─ tutorial.ipynb
│  └─ yolov5s.pt
├─ yolo_runs/
│  ├─ yolov5s_voc_base/
│  ├─ yolov5s_voc_640_ep100/
│  ├─ yolov5s_640_ep100_2gpu2/
│  ├─ yolov5s_640_ep100_CBAM/
│  ├─ yolov5s_640_ep150_image_weights/
│  ├─ yolov5s_origin_640_ep150_cos/
│  └─ yolov5s_origin_640_ep150_iw/
```

### 主要文件作用说明

#### 1. 图像分类部分

| 文件或文件夹                                 | 作用                                             |
| -------------------------------------------- | ------------------------------------------------ |
| `classification/code/`                       | 存放图像分类任务的全部代码                       |
| `build_voc_multilabel_csv.py`                | 读取 VOC XML 标注，生成多标签分类 CSV 文件       |
| `voc_multilabel_dataset.py`                  | 自定义 PyTorch Dataset，用于读取图片和多标签向量 |
| `check_voc_dataset.py`                       | 检查 VOC 数据集路径、图片、标注和 CSV 是否正确   |
| `augmentation_configs.py`                    | 配置数据增强方法，如随机翻转、裁剪、颜色扰动等   |
| `train_classifier_resnet50.py`               | 使用 ResNet-50 训练 VOC 多标签分类模型           |
| `train_resnet50_cbam.py`                     | 使用 ResNet-50 + CBAM 训练改进模型               |
| `train_resnet50_cbam_tta_finetune.py`        | 使用 CBAM + TTA 微调模型                         |
| `train_resnet50_cbam_img384_tta_finetune.py` | 使用 384 图像尺寸、CBAM 和 TTA 进行进一步优化    |
| `predict_single_image.py`                    | 使用普通分类模型预测单张图片                     |
| `predict_single_image_cbam.py`               | 使用 CBAM 分类模型预测单张图片                   |
| `member3_analysis.py`                        | 用于实验结果统计、数据增强对比或可视化分析       |
| `classification/data/`                       | 存放 VOC2012 数据集和多标签 CSV                  |
| `classification/experiments/`                | 存放不同分类模型的训练结果                       |
| `classification/outputs/`                    | 存放预测结果、可视化图片和报告用图               |

#### 2. 目标检测部分

| 文件                    | 作用                             |
| ----------------------- | -------------------------------- |
| `weights/best.pt`       | 验证集表现最好的模型权重，最重要 |
| `weights/last.pt`       | 最后一轮训练权重                 |
| `results.csv`           | 每一轮训练指标数据               |
| `results.png`           | 训练过程曲线图，可以放 PPT       |
| `confusion_matrix.png`  | 混淆矩阵，可以分析类别混淆       |
| `PR_curve.png`          | Precision-Recall 曲线            |
| `F1_curve.png`          | F1 曲线                          |
| `P_curve.png`           | Precision 曲线                   |
| `R_curve.png`           | Recall 曲线                      |
| `labels.jpg`            | 数据集中标签分布                 |
| `val_batch0_labels.jpg` | 验证集真实标注图                 |
| `val_batch0_pred.jpg`   | 验证集预测效果图                 |

## 三、环境配置、运行步骤、数据集路径与算力适配说明

### 3.1 环境配置说明

本项目包含图像分类和目标检测两个任务，建议使用 Anaconda 创建独立环境，避免不同项目之间依赖冲突。

#### 1. 创建 Conda 环境

```bash
conda create -n cv-voc python=3.10 -y
conda activate cv-voc
```

#### 2. 安装 PyTorch

如果使用 NVIDIA GPU，可根据本机 CUDA 版本安装 GPU 版 PyTorch。例如本项目在 NVIDIA RTX 5060 Laptop GPU 环境下运行，可使用如下命令：

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

如果没有 GPU，也可以安装 CPU 版本：

```
pip install torch torchvision torchaudio
```

#### 3. 图像分类任务依赖

图像分类任务需要的 安装命令：

```
pip install -r requirements.txt
```

#### 4. 目标检测任务依赖

目标检测任务基于 YOLOv5 实现，依赖文件位于：

```
detection/yolo/requirements.txt
```

进入 YOLOv5 代码目录后安装：

```
cd detection/yolo
pip install -r requirements.txt
```

### 3.2 算力适配调整说明

本项目实验主要面向普通笔记本 GPU 或中等算力服务器环境设计。以 NVIDIA RTX 5060 Laptop GPU、16GB 内存为例，推荐使用 ResNet-50 和 YOLOv5s 作为主模型，兼顾训练速度和实验效果。

#### 1. 图像分类任务算力适配

| 配置项     | 推荐设置          | 说明                                              |
| ---------- | ----------------- | ------------------------------------------------- |
| 模型       | ResNet-50         | 相比 ResNet18 精度更高，相比 ResNet101 计算量更小 |
| 输入尺寸   | 224 / 384         | 224 用于基础实验，384 用于最终微调                |
| batch size | 16 或 8           | 显存不足时降低到 8 或 4                           |
| epoch      | 30 ~ 50           | 分类任务训练时间相对较短                          |
| loss       | BCEWithLogitsLoss | 适合 VOC2012 多标签分类任务                       |
| workers    | 0                 | Windows 环境建议设置为 0，减少 DataLoader 报错    |

#### 2. 目标检测任务算力适配

| 配置项     | 推荐设置       | 说明                               |
| ---------- | -------------- | ---------------------------------- |
| 模型       | YOLOv5s        | 精度和速度较均衡，适合中等显存设备 |
| 输入尺寸   | 640            | YOLOv5 常用尺寸，训练稳定          |
| batch size | 8              | RTX 5060 Laptop GPU 可优先尝试 8   |
| epoch      | 100 / 150      | 100 用于基础实验，150 用于充分训练 |
| workers    | 0              | Windows 环境建议设置为 0           |
| device     | 0              | 使用单张 GPU                       |
| project    | `../yolo_runs` | 统一保存检测实验结果               |

#### 3. 显存不足时的调整方法

如果训练过程中出现 CUDA out of memory，可以按以下顺序调整：

| 问题             | 修改建议                                 |
| ---------------- | ---------------------------------------- |
| 显存不足         | 将 `--batch 8` 改为 `--batch 4`          |
| 仍然显存不足     | 将 `--img 640` 改为 `--img 512`          |
| 数据加载报错     | 将 `--workers` 设置为 `0`                |
| 训练速度慢       | 减少 `epochs`，先进行小轮数测试          |
| 想提升小目标效果 | 在显存允许时将 `--img 640` 提高到 `768`  |
| 验证结果不稳定   | 使用 `--augment` 开启 TTA 验证           |
| 漏检较多         | 可适当降低 `--conf` 或增加训练轮数       |
| 误检较多         | 可适当提高 `--conf` 或调整 `--iou-thres` |

#### 4. 推荐训练配置

本项目最终推荐配置如下：

| 任务     | 模型                          | 输入尺寸 | batch size | epoch   | 说明           |
| -------- | ----------------------------- | -------- | ---------- | ------- | -------------- |
| 图像分类 | ResNet-50                     | 224      | 16         | 30      | 基线模型       |
| 图像分类 | ResNet50 + CBAM               | 224      | 16 / 8     | 30 ~ 50 | 注意力改进     |
| 图像分类 | ResNet50 + CBAM + TTA         | 224      | 16 / 8     | 30 ~ 50 | 测试时增强     |
| 图像分类 | ResNet50 + CBAM + TTA + 384px | 384      | 8 / 4      | 20 ~ 30 | 最终微调       |
| 目标检测 | YOLOv5s                       | 640      | 8          | 100     | 基础检测模型   |
| 目标检测 | YOLOv5s + image weights       | 640      | 8          | 150     | 样本不均衡优化 |
| 目标检测 | YOLOv5s + CBAM + TTA          | 640      | 8          | 100     | 最终检测模型   |

## 四、运行命令及修改建议

本项目分为图像分类和目标检测两个任务，运行前需要确认数据集路径是否正确。

------

# 第一部分：图像分类任务运行命令

## 4.1 数据预处理：生成多标签 CSV

进入图像分类代码目录：

```
cd /项目所在文件夹/classification/code
```

运行 CSV 构建脚本：

```
python build_voc_multilabel_csv.py
```

该脚本主要完成以下工作：

1. 读取 `VOC2012/Annotations/` 中的 XML 标注文件；
2. 提取每张图像中包含的类别；
3. 将类别转换为长度为 20 的 0/1 多标签向量；
4. 生成训练集和验证集 CSV 文件。

生成结果建议放在：

```
classification/data/voc_multilabel_train.csv
classification/data/voc_multilabel_val.csv
```

CSV 示例：

```
image_path,aeroplane,bicycle,bird,boat,bottle,bus,car,cat,chair,cow,diningtable,dog,horse,motorbike,person,pottedplant,sheep,sofa,train,tvmonitor
D:/项目所在文件夹/classification/data/VOCdevkit/VOC2012/JPEGImages/2007_000033.jpg,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0
```

------

## 4.2 检查数据集

```
python check_voc_dataset.py
```

该命令用于检查：

1. 图片路径是否存在；
2. XML 标注是否完整；
3. CSV 文件是否生成成功；
4. 标签类别数量是否为 20；
5. 是否存在图片缺失或标签为空的问题。

检查结果可以保存到：

```
classification/check_outputs/
```

------

## 4.3 训练 ResNet-50 基线模型

```
python train_classifier_resnet50.py
```

建议训练参数：

```
model: ResNet-50
input_size: 224
batch_size: 16
epochs: 30
optimizer: Adam 或 SGD
loss: BCEWithLogitsLoss
metric: mAP / F1 / Precision / Recall
```

多标签分类任务不使用普通单标签分类中的 `CrossEntropyLoss`，而使用 `BCEWithLogitsLoss`。原因是 VOC2012 中一张图片可能同时包含多个类别，例如一张图片中可能同时出现 person、dog、chair，因此每个类别都需要独立判断是否存在。

------

## 4.4 训练 ResNet-50 + CBAM 改进模型

```
python train_resnet50_cbam.py
```

CBAM 注意力机制用于增强模型对重要通道和关键空间区域的关注能力。对于 PASCAL VOC2012 这类多目标、多类别图像，CBAM 可以帮助模型更好地关注目标区域，减少背景干扰。

------

## 4.5 使用 CBAM + TTA 微调模型

```
python train_resnet50_cbam_tta_finetune.py
```

TTA 是 Test Time Augmentation，即测试时增强。它会在验证或测试阶段对同一张图像进行多种变换，例如水平翻转、尺度变化等，然后综合多个预测结果，从而提升模型稳定性。

------

## 4.6 使用 384 输入尺寸进一步微调

```
python train_resnet50_cbam_img384_tta_finetune.py
```

该版本将输入图像尺寸从 224 提高到 384，可以保留更多图像细节，适合 VOC2012 中小目标较多、背景复杂的图像。

------

## 4.7 单张图片预测

普通 ResNet-50 模型预测：

```
python predict_single_image.py
```

CBAM 模型预测：

```
python predict_single_image_cbam.py
```

预测结果建议保存到：

```
classification/outputs/predictions/
```

------

# 第二部分：目标检测任务运行命令

## 4.8 数据预处理：转换为 YOLO 格式

目标检测任务需要将 VOC 的 XML 标注转换为 YOLO 格式。

YOLO 标签格式如下：

```
class_id x_center y_center width height
```

其中坐标均为归一化后的比例值，范围为 0 到 1。

运行

```
python voc2012_to_yolo.py
```

整理后的检测数据建议如下：

```
detection/data/
├─ images/
│  ├─ train/
│  └─ val/
├─ labels/
│  ├─ train/
│  └─ val/
└─ voc2012.yaml
```

`voc2012.yaml` 示例：

```
path: D:/Python/VOC/detection/data
train: images/train
val: images/val

nc: 20

names:
  [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
  ]
```

------

## 4.9 训练 YOLOv5s 模型

进入 YOLOv5 代码目录：

```
cd 项目所在目录
```

训练命令：

```
python train.py --data 数据所在目录/voc2012.yaml --weights yolov5s.pt --img 640 --epochs 100 --batch 8 --device 0 --workers 0 --project 日志保存目录 --name yolov5s_voc_640_ep100
```

参数说明：

| 参数        | 含义                               |
| ----------- | ---------------------------------- |
| `--data`    | 数据集配置文件路径                 |
| `--weights` | 预训练权重路径                     |
| `--img`     | 输入图像尺寸                       |
| `--epochs`  | 训练轮数                           |
| `--batch`   | 批大小                             |
| `--device`  | 使用的设备，`0` 表示第 1 张 GPU    |
| `--workers` | 数据加载线程数，Windows 建议设为 0 |
| `--project` | 训练结果保存位置                   |
| `--name`    | 本次实验名称                       |

------

## 4.10 验证 YOLOv5s 模型

```
python val.py --data 数据所在目录/voc2012.yaml --weights D:/Python/VOC/detection/runs/train/yolov5s_voc_640_ep100/weights/best.pt --img 640 --batch 16 --device 0 --workers 0 --project 日志保存目录/val --name yolov5s_voc_val
```

验证后会生成以下结果：

```
results.csv
confusion_matrix.png
PR_curve.png
F1_curve.png
P_curve.png
R_curve.png
val_batch0_labels.jpg
val_batch0_pred.jpg
```

------

## 4.11 修改建议

### 1. 路径修改建议

需要修改以下位置为你的项目路径：

```
build_voc_multilabel_csv.py
check_voc_dataset.py
voc_multilabel_dataset.py
train_classifier_resnet50.py
train_resnet50_cbam.py
voc2012.yaml
train.py 命令中的 --data
val.py 命令中的 --weights
detect.py 命令中的 --source
```

建议统一使用绝对路径，避免 PyCharm 或命令行运行时出现找不到文件的问题。

------

### 2. batch_size 修改建议

如果显存不足，可以降低 batch size：

```
batch_size: 16 → 8 → 4
```

YOLOv5 训练中：

```
--batch 8
```

如果显存不够，可以改为：

```
--batch 4
```

------

### 3. 图像尺寸修改建议

图像分类任务：

```
224：训练速度快，适合作为基线
384：保留更多细节，适合进一步提升精度
```

目标检测任务：

```
640：YOLOv5 常用输入尺寸，速度和精度较均衡
768：可能提升小目标检测效果，但训练更慢、显存占用更大
```

------

### 4. 模型选择建议

图像分类：

```
ResNet-50：作为基线模型，结构成熟，效果稳定
ResNet-50 + CBAM：作为改进模型，增强注意力机制
ResNet-50 + CBAM + TTA：作为最终优化模型
```

目标检测：

```
YOLOv5n：模型更小，速度快，但精度较低
YOLOv5s：速度和精度较均衡，适合 16GB 内存和 RTX 5060 Laptop GPU
YOLOv5m/l/x：模型更大，显存占用更高，不建议作为本项目主模型
```

## 五、实验结果展示

本项目实验结果主要从图像分类和目标检测两个方面展示。

------

# 5.1 图像分类实验结果

```
classification/experiments/
├─ resnet50/
│  ├─ train_loss_curve.png
│  ├─ val_mAP_curve.png
│  └─ classification_metrics.csv
│
├─ resnet50_cbam/
│  ├─ train_loss_curve.png
│  ├─ val_mAP_curve.png
│  └─ classification_metrics.csv
│
├─ resnet50_cbam_tta/
│  ├─ train_loss_curve.png
│  ├─ val_mAP_curve.png
│  └─ classification_metrics.csv
│
└─ resnet50_cbam_img384_tta/
   ├─ train_loss_curve.png
   ├─ val_mAP_curve.png
   └─ classification_metrics.csv
```

### 图像分类结果表格模板

| 序号 | 实验阶段   | 模型 / 方法                                | 改进内容                         | mAP    |
| ---- | ---------- | ------------------------------------------ | -------------------------------- | ------ |
| 1    | 基础实验   | ResNet18 baseline                          | 基础分类模型                     | 0.8124 |
| 2    | 主模型升级 | ResNet-50                                  | 更深层特征提取网络               | 0.8888 |
| 3    | 注意力改进 | ResNet50 + CBAM                            | 加入通道注意力和空间注意力       | 0.9172 |
| 4    | TTA 微调   | ResNet50 + CBAM + TTA                      | 测试时增强，提高预测稳定性       | 0.9196 |
| 5    | 最终策略   | ResNet50 + CBAM + TTA + 384px 高分辨率微调 | 提高输入分辨率，保留更多图像细节 | 0.9254 |

### 图像分类结果分析建议

可以从以下角度分析：

1. ResNet-50 作为基线模型，能够较好完成 VOC2012 多标签分类任务；
2. 加入 CBAM 后，模型对关键目标区域的关注能力增强；
3. TTA 能够提升预测稳定性，减少单次预测受图像变换影响的问题；
4. 将输入尺寸提升到 384 后，可以保留更多局部细节，但训练时间和显存占用也会增加；
5. 随机裁剪等增强方法不一定总是提升效果，因为 VOC 图像中目标可能位于边缘区域，裁剪可能导致目标信息丢失。

------

# 5.2 目标检测实验结果

YOLOv5 训练完成后，主要结果保存在：

```
detection/runs/train/yolov5s_voc_640_ep100/
```

常用结果文件包括：

| 文件                    | 作用                     |
| ----------------------- | ------------------------ |
| `weights/best.pt`       | 验证集表现最好的模型权重 |
| `weights/last.pt`       | 最后一轮训练权重         |
| `results.csv`           | 每一轮训练的指标记录     |
| `results.png`           | 训练过程曲线图           |
| `confusion_matrix.png`  | 混淆矩阵                 |
| `PR_curve.png`          | Precision-Recall 曲线    |
| `F1_curve.png`          | F1 曲线                  |
| `P_curve.png`           | Precision 曲线           |
| `R_curve.png`           | Recall 曲线              |
| `val_batch0_labels.jpg` | 验证集真实标签可视化     |
| `val_batch0_pred.jpg`   | 验证集预测结果可视化     |

### 目标检测结果表格模板

| 序号 | 实验方案                 | P / Precision | R / Recall | mAP@0.5 | mAP@0.5:0.95 |
| ---- | ------------------------ | ------------- | ---------- | ------- | ------------ |
| 1    | YOLOv5s 普通验证         | 0.773         | 0.677      | 0.728   | 0.499        |
| 2    | YOLOv5s + TTA            | 0.784         | 0.694      | 0.753   | 0.532        |
| 3    | TTA + NMS 调整，IoU=0.65 | 0.790         | 0.683      | 0.748   | 0.532        |
| 4    | 150 epoch + cos-lr       | 0.784         | 0.681      | 0.738   | 0.525        |
| 5    | YOLOv5s + CBAM + TTA     | 0.817         | 0.747      | 0.807   | 0.571        |

### 目标检测结果分析建议

可以从以下角度分析：

1. YOLOv5s 相比 YOLOv5n 具有更强的特征提取能力，因此 mAP 通常更高；
2. YOLOv5s 的参数量和显存占用仍然可控，适合本项目使用的 RTX 5060 Laptop GPU；
3. 输入尺寸从 640 提升到 768 后，可能改善小目标检测效果，但训练时间和显存占用增加；
4. 如果 Recall 偏低，说明模型仍存在漏检问题，可从数据增强、训练轮数、输入尺寸、置信度阈值等方面优化；
5. 如果 Precision 较高但 Recall 较低，说明模型预测较谨慎，误检少但漏检多；
6. 如果部分类别 mAP 较低，可能与该类别样本数量少、目标尺度小、遮挡严重或背景复杂有关。



## 六、项目总结

本项目围绕 PASCAL VOC2012 数据集完成了图像分类和目标检测两个核心任务。图像分类部分采用 ResNet-50 作为基线模型，并通过 CBAM 注意力机制、TTA 测试时增强和输入尺寸调整进行改进；目标检测部分采用 YOLOv5s 作为主要检测模型，并通过训练、验证和推理结果分析模型性能。

通过本项目，可以掌握 VOC 数据集的组织方式、多标签分类数据构建方法、YOLO 格式目标检测数据处理方法，以及深度学习模型训练、验证、推理和结果分析的完整流程。