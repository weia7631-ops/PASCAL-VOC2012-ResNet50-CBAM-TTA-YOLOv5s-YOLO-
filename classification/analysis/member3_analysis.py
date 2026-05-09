import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader

# ================= 1. 配置区 (承接成员2的输出) =================
VAL_CSV = "./outputs/val_multilabel.csv"
WEIGHTS_PATH = "./experiments/resnet50_crop_flip_color_member2_run/best_resnet50.pth"
OUTPUT_DIR = "./check_outputs"

IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= 2. 数据与模型加载 =================
class VOCValDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        #img_path = row["image_path"]
        #image = Image.open(img_path).convert("RGB")
        img_path = row["image_path"]

        # 兼容 Windows 路径：D:\Python\CV\VOC\VOC2012\JPEGImages\2011_000990.jpg
        img_name = img_path.replace("\\", "/").split("/")[-1]
        img_path = f"./VOC2012/JPEGImages/{img_name}"
        image = Image.open(img_path).convert("RGB")
        
        labels = torch.tensor(row[VOC_CLASSES].values.astype(np.float32))
        if self.transform:
            tensor_img = self.transform(image)
        return tensor_img, labels, img_path


val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def load_trained_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(VOC_CLASSES))
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
    model = model.to(DEVICE)
    model.eval()
    return model


# ================= 3. Grad-CAM 实现 =================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)

        score = output[0, class_idx]
        score.backward()

        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        cam = torch.relu(cam)
        cam = cam.cpu().numpy()

        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
        return cam


def denormalize(tensor):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose((1, 2, 0))
    img = std * img + mean
    return np.clip(img, 0, 1)


# ================= 4. 分析功能 1：错误样本分析 =================
def analyze_error_samples(model, dataset, num_samples=3):
    print("\n--- 开始寻找错误样本 ---")
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    errors_found = 0

    plt.figure(figsize=(15, 6))  # 稍微增加一点高度

    with torch.no_grad():
        for tensor_img, labels, img_path in loader:
            tensor_img, labels = tensor_img.to(DEVICE), labels.to(DEVICE)
            output = model(tensor_img)
            probs = torch.sigmoid(output)[0].cpu().numpy()
            gt = labels[0].cpu().numpy()

            preds = (probs > 0.5).astype(int)

            if not np.array_equal(preds, gt):
                img_show = denormalize(tensor_img[0])

                gt_classes = [VOC_CLASSES[i] for i, val in enumerate(gt) if val == 1]
                pred_classes = [f"{VOC_CLASSES[i]}({probs[i]:.2f})" for i, val in enumerate(preds) if val == 1]

                plt.subplot(1, num_samples, errors_found + 1)
                plt.imshow(img_show)
                # pad=20 把文字往上推离图片
                plt.title(f"GT: {', '.join(gt_classes)}\nPred: {', '.join(pred_classes) if pred_classes else 'None'}",
                          color='red', fontsize=11, pad=20)
                plt.axis("off")

                errors_found += 1
                if errors_found >= num_samples:
                    break

    save_path = os.path.join(OUTPUT_DIR, "error_samples_analysis.png")

    # 核心修复 1：强制整个布局顶部留出 15% 的空白区域给多行标题
    plt.tight_layout(rect=[0, 0, 1, 0.85])
    # 核心修复 2：保存时强制外围加宽 0.3 英寸的纯白边距，防止贴顶
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    print(f"错误样本分析图已保存至: {save_path}")


# ================= 5. 分析功能 2：Grad-CAM 可解释性分析 =================
def run_grad_cam(model, dataset):
    print("\n--- 开始生成 Grad-CAM ---")
    target_layer = model.layer4[-1]
    cam_extractor = GradCAM(model, target_layer)

    target_img_tensor = None
    target_class_idx = VOC_CLASSES.index("dog")

    for tensor_img, labels, img_path in dataset:
        if labels[target_class_idx] == 1:
            target_img_tensor = tensor_img.unsqueeze(0).to(DEVICE)
            break

    if target_img_tensor is None:
        print("未找到指定类别的图像，使用第一张图像。")
        target_img_tensor = dataset[0][0].unsqueeze(0).to(DEVICE)
        target_class_idx = torch.argmax(dataset[0][1]).item()

    cam_map = cam_extractor.generate(target_img_tensor, target_class_idx)

    img_show = denormalize(target_img_tensor[0])
    img_show_uint8 = np.uint8(255 * img_show)

    cam_resized = cv2.resize(cam_map, (IMAGE_SIZE, IMAGE_SIZE))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(img_show_uint8, 0.5, heatmap, 0.5, 0)

    plt.figure(figsize=(12, 4.5))

    plt.subplot(1, 3, 1)
    plt.imshow(img_show)
    plt.title("Original Image", pad=15)  # 标题上推
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(cam_resized, cmap='jet')
    plt.title(f"CAM for '{VOC_CLASSES[target_class_idx]}'", pad=15)  # 标题上推
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title("Overlay Heatmap", pad=15)  # 标题上推
    plt.axis("off")

    save_path = os.path.join(OUTPUT_DIR, "grad_cam_analysis.png")

    # 核心修复同上
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.3)
    print(f"Grad-CAM 结果已保存至: {save_path}")


# ================= 6. 主执行 =================
def main():
    print("加载模型与数据集...")
    model = load_trained_model()
    dataset = VOCValDataset(VAL_CSV, transform=val_transform)

    analyze_error_samples(model, dataset)
    run_grad_cam(model, dataset)

    print("\n可视化与分析任务已全部完成！可以直接放入 PPT。")


if __name__ == "__main__":
    main()