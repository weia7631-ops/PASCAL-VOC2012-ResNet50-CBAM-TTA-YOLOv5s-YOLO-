import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont


VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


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
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x



class ResNet50CBAM(nn.Module):
    def __init__(self, num_classes=20):
        super().__init__()

        base = models.resnet50(weights=None)

        # 保持和训练时保存的权重命名一致：
        # conv1 / bn1 / relu / maxpool / layer1-4
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

        # 注意这里必须叫 attn，不要叫 cbam
        # 因为你的权重里是 attn.channel_attention...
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

def load_state_dict_safely(weights_path):
    ckpt = torch.load(weights_path, map_location="cpu")

    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        new_state_dict[k] = v

    return new_state_dict


def build_model(weights_path, device):
    model = ResNet50CBAM(num_classes=len(VOC_CLASSES))
    state_dict = load_state_dict_safely(weights_path)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print("\n权重加载失败，说明当前脚本里的 CBAM 结构和训练时保存的结构不完全一致。")
        print("请把下面的报错信息发给我，我帮你改成完全匹配版本。\n")
        raise e

    model.to(device)
    model.eval()
    return model


def get_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def predict(model, image, device, img_size=384, threshold=0.5, use_tta=True):
    transform = get_transform(img_size)

    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)[0]

        if use_tta:
            flipped = image.transpose(Image.FLIP_LEFT_RIGHT)
            x_flip = transform(flipped).unsqueeze(0).to(device)
            logits_flip = model(x_flip)
            probs_flip = torch.sigmoid(logits_flip)[0]
            probs = (probs + probs_flip) / 2

    probs_np = probs.cpu().numpy()

    pred_items = []
    for i, p in enumerate(probs_np):
        if p >= threshold:
            pred_items.append((VOC_CLASSES[i], float(p)))

    if len(pred_items) == 0:
        top_ids = probs_np.argsort()[-5:][::-1]
        pred_items = [(VOC_CLASSES[i], float(probs_np[i])) for i in top_ids]

    pred_items = sorted(pred_items, key=lambda x: x[1], reverse=True)
    return pred_items



def draw_result(image, pred_items, out_path):
    # 转成 RGBA，才能支持透明度
    img = image.copy().convert("RGBA")

    # 单独做一层透明覆盖层
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 28)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        font = ImageFont.load_default()
        font_small = ImageFont.load_default()

    lines = ["Classification Result"]
    for cls, prob in pred_items:
        lines.append(f"{cls}: {prob:.2f}")

    x, y = 20, 20
    line_h = 36
    box_w = 520
    box_h = line_h * len(lines) + 24

    # 画半透明黑底，最后一个数 160 是透明度
    # 数值越小越透明，推荐 100~180
    draw.rounded_rectangle(
        [x - 10, y - 10, x + box_w, y + box_h],
        radius=12,
        fill=(0, 0, 0, 140)
    )

    # 写文字
    draw.text((x, y), lines[0], fill=(255, 255, 255, 255), font=font)
    for idx, line in enumerate(lines[1:], start=1):
        draw.text((x, y + idx * line_h), line, fill=(0, 255, 160, 255), font=font_small)

    # 叠加到原图
    result = Image.alpha_composite(img, overlay).convert("RGB")
    result.save(out_path)
    print(f"\n结果图已保存：{out_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="输入图片路径")
    parser.add_argument("--weights", required=True, help="CBAM 权重路径")
    parser.add_argument("--out", default="classification_cbam_result.jpg", help="输出图片路径")
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-tta", action="store_true", help="关闭 TTA")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    image = Image.open(args.image).convert("RGB")
    model = build_model(args.weights, device)

    pred_items = predict(
        model,
        image,
        device,
        img_size=args.img_size,
        threshold=args.threshold,
        use_tta=not args.no_tta,
    )

    print("\n预测结果：")
    for cls, prob in pred_items:
        print(f"{cls}: {prob:.4f}")

    draw_result(image, pred_items, args.out)


if __name__ == "__main__":
    main()
