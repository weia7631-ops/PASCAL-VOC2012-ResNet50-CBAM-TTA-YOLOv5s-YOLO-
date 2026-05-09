import os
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

from augmentation_configs import get_train_transform, get_val_transform

# ================= 1. Config =================
TRAIN_CSV = "./outputs/train_multilabel.csv"
VAL_CSV = "./outputs/val_multilabel.csv"
EXP_DIR = "./experiments"

MODEL_NAME = "resnet50_cbam"
AUG_MODE = "crop_flip_color"
IMAGE_SIZE = 384
BATCH_SIZE = 32
EPOCHS = 10              # 384 fine-tuning: short run is enough
PATIENCE = 4
SEED = 42
NUM_WORKERS = 4
USE_AMP = True           # mixed precision; safe on CUDA and saves memory

# Load your current best CBAM checkpoint. The first existing path will be used.
RESUME_CANDIDATES = [
    # Best checkpoint after TTA + low-lr fine-tuning, expected around mAP 0.9196.
    "./experiments/resnet50_cbam_flip_img320_bs32_tta_finetune/best_resnet50_cbam_tta_map9196.pth",
    "./experiments/resnet50_cbam_flip_img320_bs32_tta_finetune/best_resnet50_cbam_tta_finetune.pth",

    # Fallbacks from previous CBAM run, expected around mAP 0.9172.
    "./experiments/resnet50_cbam_flip_img320_bs32/best_resnet50_cbam_map9172.pth",
    "./experiments/resnet50_cbam_flip_img320_bs32/best_resnet50_cbam.pth",
]

# New output directory. This avoids overwriting your current 0.9172 result.
RUN_NAME = f"{MODEL_NAME}_{AUG_MODE}_img{IMAGE_SIZE}_bs{BATCH_SIZE}_tta_finetune_from9196"

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


# ================= 2. Utilities =================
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

    def _fix_path_if_needed(self, img_path: str) -> str:
        """Support both Linux paths and old Windows paths stored in CSV files."""
        if os.path.exists(img_path):
            return img_path
        img_name = img_path.replace("\\", "/").split("/")[-1]
        local_path = f"./VOC2012/JPEGImages/{img_name}"
        if os.path.exists(local_path):
            return local_path
        return img_path

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self._fix_path_if_needed(str(row["image_path"]))
        image = Image.open(img_path).convert("RGB")
        labels = torch.tensor(row[VOC_CLASSES].values.astype(np.float32))
        if self.transform:
            image = self.transform(image)
        return image, labels


def compute_map(y_true, y_score):
    ap_list = []
    for i in range(y_true.shape[1]):
        if len(np.unique(y_true[:, i])) > 1:
            ap_list.append(average_precision_score(y_true[:, i], y_score[:, i]))
    return float(np.mean(ap_list)) if ap_list else 0.0


# ================= 3. CBAM Model =================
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
        return self.fc(x)


def build_model(num_classes=20):
    return ResNet50CBAM(num_classes=num_classes)


def find_resume_path():
    for path in RESUME_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


# ================= 4. Train / Eval =================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp=True):
    model.train()
    running_loss = 0.0

    from tqdm import tqdm
    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device, use_tta=False):
    model.eval()
    all_targets, all_probs = [], []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        probs = torch.sigmoid(model(images))

        if use_tta:
            # Horizontal flip TTA. Width dimension is dim=3 for NCHW tensor.
            images_flip = torch.flip(images, dims=[3])
            probs_flip = torch.sigmoid(model(images_flip))
            probs = (probs + probs_flip) / 2.0

        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_score = np.concatenate(all_probs, axis=0)
    return compute_map(y_true, y_score)


def make_optimizer(model):
    backbone_params, new_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("attn") or name.startswith("fc"):
            new_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 2e-6},
            {"params": new_params, "lr": 2e-5},
        ],
        weight_decay=1e-4,
    )
    return optimizer


# ================= 5. Main =================
def main():
    set_seed(SEED)
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = Path(EXP_DIR) / RUN_NAME
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Config: image_size={IMAGE_SIZE}, batch_size={BATCH_SIZE}, aug={AUG_MODE}, epochs={EPOCHS}")
    print("Target: try to improve over previous best TTA mAP = 0.9196 without overwriting old checkpoints.")


    train_loader = DataLoader(
        VOCMultiLabelDataset(TRAIN_CSV, get_train_transform(AUG_MODE, image_size=IMAGE_SIZE)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        VOCMultiLabelDataset(VAL_CSV, get_val_transform(image_size=IMAGE_SIZE)),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = build_model(num_classes=len(VOC_CLASSES)).to(device)

    resume_path = find_resume_path()
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state, strict=True)
        print(f"Loaded checkpoint: {resume_path}")
    else:
        print("WARNING: No previous CBAM checkpoint found. Training from ImageNet-pretrained ResNet50 + new CBAM.")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    best_map_tta = evaluate(model, val_loader, device, use_tta=True)
    best_map_plain = evaluate(model, val_loader, device, use_tta=False)
    print(f"Initial val mAP: {best_map_plain:.4f} | Initial val mAP(TTA): {best_map_tta:.4f}")

    history = []
    counter = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, use_amp=USE_AMP)
        val_map_plain = evaluate(model, val_loader, device, use_tta=False)
        val_map_tta = evaluate(model, val_loader, device, use_tta=True)
        scheduler.step(val_map_tta)

        elapsed = time.time() - t0
        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_new = optimizer.param_groups[1]["lr"]

        print(
            f"Epoch {epoch}/{EPOCHS} | Loss: {train_loss:.4f} | "
            f"mAP: {val_map_plain:.4f} | mAP(TTA): {val_map_tta:.4f} | "
            f"lr: {lr_backbone:.1e}/{lr_new:.1e} | time: {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mAP": val_map_plain,
            "val_mAP_TTA": val_map_tta,
            "lr_backbone": lr_backbone,
            "lr_new": lr_new,
        })

        if val_map_tta > best_map_tta:
            best_map_tta = val_map_tta
            counter = 0
            torch.save(model.state_dict(), run_dir / "best_resnet50_cbam_img384_tta_finetune.pth")
            print(f">>> New best TTA mAP: {best_map_tta:.4f}, saved.")
        else:
            counter += 1
            if counter >= PATIENCE:
                print(f">>> Early stopping at epoch {epoch}. Best TTA mAP: {best_map_tta:.4f}")
                break

    df_hist = pd.DataFrame(history)
    df_hist.to_csv(run_dir / "epoch_log_img384_tta_finetune.csv", index=False)

    if len(df_hist) > 0:
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(df_hist["epoch"], df_hist["train_loss"], label="Train Loss")
        plt.title("Training Loss")
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(df_hist["epoch"], df_hist["val_mAP"], label="Val mAP")
        plt.plot(df_hist["epoch"], df_hist["val_mAP_TTA"], label="Val mAP(TTA)")
        plt.axhline(y=0.9196, linestyle="--", label="Previous best 0.9196")
        plt.title("Validation mAP")
        plt.legend()
        plt.tight_layout()
        plt.savefig(run_dir / "training_curves_resnet50_cbam_img384_tta_finetune.png", dpi=200)

    if device.type == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"Peak memory: {peak_mem:.2f} GB")

    print(f"Done. Best TTA mAP: {best_map_tta:.4f}")
    print(f"Outputs saved to: {run_dir}")


if __name__ == "__main__":
    main()
