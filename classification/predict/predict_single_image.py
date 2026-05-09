import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def build_model(weights_path, device):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(VOC_CLASSES))

    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    return model


def predict_image(model, image_path, device, image_size=224, threshold=0.5):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.sigmoid(output)[0].cpu().numpy()

    pred_items = []
    for i, p in enumerate(probs):
        if p >= threshold:
            pred_items.append((VOC_CLASSES[i], float(p)))

    # 如果没有类别超过阈值，则显示 Top-5
    if len(pred_items) == 0:
        top_ids = probs.argsort()[-5:][::-1]
        pred_items = [(VOC_CLASSES[i], float(probs[i])) for i in top_ids]

    return image, pred_items


def draw_result(image, pred_items, save_path):
    img = image.copy()
    draw = ImageDraw.Draw(img)

    # 默认字体即可，英文类别名不会乱码
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except:
        font = ImageFont.load_default()

    lines = ["Classification Result:"]
    for cls, prob in pred_items:
        lines.append(f"{cls}: {prob:.2f}")

    text = "\n".join(lines)

    # 画一个半透明背景条
    x, y = 20, 20
    line_height = 36
    box_w = 430
    box_h = line_height * len(lines) + 20

    draw.rectangle([x - 10, y - 10, x + box_w, y + box_h], fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)

    img.save(save_path)
    print(f"预测结果图已保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument("--weights", type=str, required=True, help="ResNet50 权重路径，如 best_resnet50.pth")
    parser.add_argument("--out", type=str, default="classification_result.jpg", help="输出图片路径")
    parser.add_argument("--threshold", type=float, default=0.5, help="多标签分类阈值")
    parser.add_argument("--img-size", type=int, default=224, help="输入尺寸")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(args.weights, device)
    image, pred_items = predict_image(
        model,
        args.image,
        device,
        image_size=args.img_size,
        threshold=args.threshold
    )

    print("预测类别：")
    for cls, prob in pred_items:
        print(f"{cls}: {prob:.4f}")

    draw_result(image, pred_items, args.out)


if __name__ == "__main__":
    main()
