import os
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import average_precision_score
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models

from augmentation_configs import get_train_transform, get_val_transform


# ================= 1. 配置区 =================
# 建议在 VOC 项目根目录下运行：python train_resnet50_cbam_ready.py
TRAIN_CSV = "./outputs/train_multilabel.csv"
VAL_CSV = "./outputs/val_multilabel.csv"
EXP_DIR = "./experiments"

MODEL_NAME = "resnet50_cbam"
AUG_MODE = "flip"          # 优先使用标签安全增强，避免 RandomResizedCrop 破坏多标签一致性
IMAGE_SIZE = 320           # 提高输入分辨率，改善小目标漏检
BATCH_SIZE = 32            # 不建议盲目开到 128/512，大 batch 可能降低泛化；显存足够可尝试 64
EPOCHS = 50
PATIENCE = 7
NUM_WORKERS = 4
SEED = 42

# 分组学习率：预训练 backbone 小学习率，新加 CBAM 与分类头大学习率
BACKBONE_LR = 1e-5
HEAD_LR = 1e-4
WEIGHT_DECAY = 1e-4

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


# ================= 2. 工具函数 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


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


def compute_map(y_true, y_score):
    ap_list = []
    for i in range(y_true.shape[1]):
        # 某个类别如果验证集中全为 0 或全为 1，AP 无意义，跳过
        if len(np.unique(y_true[:, i])) > 1:
            ap_list.append(average_precision_score(y_true[:, i], y_score[:, i]))
    return float(np.mean(ap_list)) if ap_list else 0.0


# ================= 3. CBAM 注意力模块 =================
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.channel_attention(x) * x
        x = self.spatial_attention(x) * x
        return x


class ResNet50CBAM(nn.Module):
    def __init__(self, num_classes=20):
        super().__init__()
        base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        # 在最高层语义特征后加入 CBAM：兼顾通道重要性与空间区域重要性
        self.attn = CBAM(2048)
        self.avgpool = base.avgpool
        self.fc = nn.Linear(base.fc.in_features, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def build_model(model_name="resnet50_cbam", num_classes=20):
    if model_name != "resnet50_cbam":
        raise ValueError(f"Unsupported model: {model_name}")
    return ResNet50CBAM(num_classes=num_classes)


def build_optimizer(model):
    backbone_params = []
    new_params = []

    for name, param in model.named_parameters():
        if name.startswith("attn") or name.startswith("fc"):
            new_params.append(param)
        else:
            backbone_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": new_params, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )


# ================= 4. 主训练流程 =================
def main():
    set_seed(SEED)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"启动实验：{MODEL_NAME} | 设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    run_name = f"{MODEL_NAME}_{AUG_MODE}_img{IMAGE_SIZE}_bs{BATCH_SIZE}"
    run_dir = Path(EXP_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = VOCMultiLabelDataset(
        TRAIN_CSV,
        get_train_transform(AUG_MODE, image_size=IMAGE_SIZE),
    )
    val_dataset = VOCMultiLabelDataset(
        VAL_CSV,
        get_val_transform(image_size=IMAGE_SIZE),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = build_model(MODEL_NAME, num_classes=len(VOC_CLASSES)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=3,
        factor=0.5,
    )

    best_map = 0.0
    counter = 0
    history = []

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        train_loss = 0.0

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)

        model.eval()
        all_targets, all_probs = [], []
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                outputs = model(images)
                all_targets.append(targets.cpu().numpy())
                all_probs.append(torch.sigmoid(outputs).cpu().numpy())

        y_true = np.concatenate(all_targets, axis=0)
        y_score = np.concatenate(all_probs, axis=0)
        current_map = compute_map(y_true, y_score)
        avg_train_loss = train_loss / len(train_loader.dataset)
        duration = time.time() - t0

        current_lr_backbone = optimizer.param_groups[0]["lr"]
        current_lr_head = optimizer.param_groups[1]["lr"]
        print(
            f"Epoch {epoch:02d} | Loss: {avg_train_loss:.4f} | "
            f"mAP: {current_map:.4f} | "
            f"LR(backbone/head): {current_lr_backbone:.1e}/{current_lr_head:.1e} | "
            f"Time: {duration:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_mAP": current_map,
            "lr_backbone": current_lr_backbone,
            "lr_head": current_lr_head,
            "time_sec": duration,
        })

        scheduler.step(current_map)

        if current_map > best_map:
            best_map = current_map
            counter = 0
            torch.save(model.state_dict(), run_dir / "best_resnet50_cbam.pth")
            print(f">>> 发现更优模型 (mAP: {best_map:.4f})，已保存")
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f">>> 触发早停机制，训练在第 {epoch} 轮停止")
                break

    df_hist = pd.DataFrame(history)
    df_hist.to_csv(run_dir / "epoch_log.csv", index=False)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(df_hist["epoch"], df_hist["train_loss"], label="Train Loss")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(df_hist["epoch"], df_hist["val_mAP"], label="Val mAP")
    plt.axhline(y=0.8, linestyle="--", label="Baseline 80%")
    plt.axhline(y=0.8888, linestyle=":", label="Previous best 0.8888")
    plt.title("Validation mAP")
    plt.xlabel("Epoch")
    plt.legend()

    curve_path = run_dir / "training_curves_resnet50_cbam.png"
    plt.tight_layout()
    plt.savefig(curve_path, dpi=200)
    plt.close()

    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"峰值显存占用: {peak_mem:.2f} GB")

    print("\n实验完成！")
    print(f"最佳 mAP: {best_map:.4f}")
    print(f"结果目录: {run_dir}")
    print(f"训练曲线: {curve_path}")


if __name__ == "__main__":
    main()
