import os
import copy
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import average_precision_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

# 导入增强配置（确保该文件在 D:\CV 目录下）
from augmentation_configs import get_train_transform, get_val_transform

# ================= 1. 配置区 =================
# 路径适配你的 D:\CV 目录
TRAIN_CSV = "./outputs/train_multilabel.csv"
VAL_CSV = "./outputs/val_multilabel.csv"
EXP_DIR = "./experiments"
# 成员 2 核心配置
MODEL_NAME = "resnet50"  # 相比成员 1 的 ResNet18 实现了架构差异化
AUG_MODE = "crop_flip_color"  # 使用完整增强方案
BATCH_SIZE = 128  # 3060 显存较大，建议 32，若 OOM 则改回 16
EPOCHS = 50  # 成员 2 任务：增加训练轮数
PATIENCE = 10  # 早停机制：连续 7 轮 mIoU 不提升则停止
LR = 1e-4
NUM_WORKERS = 4  # 解决数据加载缓慢瓶颈
SEED = 42
IMAGE_SIZE = 320
VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


# ================= 2. 数据与工具 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VOCMultiLabelDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        labels = torch.tensor(row[VOC_CLASSES].values.astype(np.float32))
        if self.transform: image = self.transform(image)
        return image, labels


def build_model(model_name="resnet50", num_classes=20):
    # 加载预训练的 ResNet50
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    # 修改全连接层以适配 20 类多标签分类
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def compute_map(y_true, y_score):
    ap_list = [average_precision_score(y_true[:, i], y_score[:, i])
               for i in range(y_true.shape[1]) if len(np.unique(y_true[:, i])) > 1]
    return float(np.mean(ap_list)) if ap_list else 0.0


# ================= 3. 主训练流程 =================
def main():
    set_seed(SEED)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{MODEL_NAME}_{AUG_MODE}_member2_run"
    run_dir = Path(EXP_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 数据加载
    train_loader = DataLoader(VOCMultiLabelDataset(TRAIN_CSV, get_train_transform(AUG_MODE)),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(VOCMultiLabelDataset(VAL_CSV, get_val_transform()),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = build_model(MODEL_NAME).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    # 学习率调度：当指标不再提升时降低学习率
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    best_map = 0.0
    counter = 0
    history = []

    print(f"成员 2 启动：ResNet50 分类实验 | 设备: {device}")
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        from tqdm import tqdm
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        all_targets, all_probs = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                outputs = model(images)
                all_targets.append(targets.cpu().numpy())
                all_probs.append(torch.sigmoid(outputs).cpu().numpy())

        y_true, y_score = np.concatenate(all_targets), np.concatenate(all_probs)
        current_map = compute_map(y_true, y_score)
        avg_train_loss = train_loss / len(train_loader.dataset)

        print(f"Epoch {epoch} | Loss: {avg_train_loss:.4f} | mAP: {current_map:.4f}")
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_mAP": current_map})

        scheduler.step(current_map)

        # 早停与模型保存 [cite: 26]
        if current_map > best_map:
            best_map = current_map
            counter = 0
            torch.save(model.state_dict(), run_dir / "best_resnet50.pth")
            print(f">>> 发现更优模型 (mAP: {best_map:.4f})，已保存")
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f">>> 触发早停机制，训练在第 {epoch} 轮停止，避免后期轻微过拟合 [cite: 20, 26]")
                break

    # 4. 自动生成实验图表 [cite: 31, 91]
    df_hist = pd.DataFrame(history)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(df_hist['epoch'], df_hist['train_loss'], label='Train Loss')
    plt.title('Training Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(df_hist['epoch'], df_hist['val_mAP'], label='Val mAP', color='green')
    plt.axhline(y=0.8, color='red', linestyle='--', label='Baseline 80%')
    plt.title('Validation mAP (Target > 80%)')
    plt.legend()

    curve_path = run_dir / "training_curves_resnet50.png"
    plt.savefig(curve_path)

    peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(f"\n实验完成！")
    print(f"峰值显存占用: {peak_mem:.2f} GB")
    print(f"训练曲线已保存至: {curve_path}")


if __name__ == "__main__":
    main()