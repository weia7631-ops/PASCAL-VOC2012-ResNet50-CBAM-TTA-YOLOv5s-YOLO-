import os
import copy
import csv
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torch.optim.lr_scheduler import StepLR

# 导入你现有的增强配置
from augmentation_configs import get_train_transform, get_val_transform

# ================= 配置区 =================
# 请根据你的实际路径修改
TRAIN_CSV = "./outputs/train_multilabel.csv"
VAL_CSV = "./outputs/val_multilabel.csv"
EXP_DIR = "./experiments"

# 任务差异化：可选 "resnet18" 或 "mobilenet_v2"
MODEL_NAME = "mobilenet_v2"
# 增强模式：baseline / flip / crop_flip / crop_flip_color
AUG_MODE = "crop_flip_color"

IMAGE_SIZE = 224
BATCH_SIZE = 32  # 3060建议尝试32，若显存溢出再改回16
EPOCHS = 15  # 稍微增加轮数以配合学习率衰减
LR = 1e-4
NUM_WORKERS = 4  # 核心改动：Windows下开启多线程加速
SEED = 42

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


# ================= 工具函数 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VOCMultiLabelDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        labels = torch.tensor(row[VOC_CLASSES].values.astype(np.float32))
        if self.transform:
            image = self.transform(image)
        return image, labels


def build_model(model_name="resnet18", num_classes=20):
    if model_name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "mobilenet_v2":
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


def compute_map(y_true, y_score):
    ap_list = [average_precision_score(y_true[:, i], y_score[:, i])
               for i in range(y_true.shape[1]) if len(np.unique(y_true[:, i])) > 1]
    return float(np.mean(ap_list)) if ap_list else 0.0


# ================= 训练与验证 =================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    all_targets, all_probs = [], []
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        outputs = model(images)
        all_targets.append(targets.cpu().numpy())
        all_probs.append(torch.sigmoid(outputs).cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_probs, axis=0)
    return compute_map(y_true, y_score)


# ================= 主程序 =================
def main():
    set_seed(SEED)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_name = f"{MODEL_NAME}_{AUG_MODE}_bs{BATCH_SIZE}"
    run_dir = Path(EXP_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 数据加载 (开启多线程与Pin Memory)
    train_loader = DataLoader(
        VOCMultiLabelDataset(TRAIN_CSV, get_train_transform(AUG_MODE)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        VOCMultiLabelDataset(VAL_CSV, get_val_transform()),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True
    )

    model = build_model(MODEL_NAME).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)  # 每5轮学习率减半

    best_map = 0.0
    history = []

    print(f"开始训练: {run_name} | 设备: {device}")
    torch.cuda.reset_peak_memory_stats()  # 重置显存统计

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_map = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        duration = time.time() - t0
        print(f"Epoch {epoch}/{EPOCHS} | Loss: {train_loss:.4f} | mAP: {val_map:.4f} | Time: {duration:.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_mAP": val_map})

        if val_map > best_map:
            best_map = val_map
            torch.save(model.state_dict(), run_dir / "best_model.pth")

    # 算力适配记录
    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\n训练结束。最高显存占用: {peak_mem:.2f} GB")

    # 保存日志
    pd.DataFrame(history).to_csv(run_dir / "epoch_log.csv", index=False)
    print(f"日志与模型已保存在: {run_dir}")


if __name__ == "__main__":
    main()