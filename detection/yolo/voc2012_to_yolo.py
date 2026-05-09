import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

VOC_ROOT = Path(r"D:\Python\VOC\VOC2012")
OUT_ROOT = Path(r"D:\Python\VOC\VOC2012_YOLO")

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]


def convert_box(size, box):
    w, h = size
    xmin, xmax, ymin, ymax = box

    x_center = ((xmin + xmax) / 2.0) / w
    y_center = ((ymin + ymax) / 2.0) / h
    bw = (xmax - xmin) / w
    bh = (ymax - ymin) / h

    return x_center, y_center, bw, bh


def convert_one(xml_path, out_txt_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    lines = []
    for obj in root.iter("object"):
        cls = obj.find("name").text.strip()
        difficult_tag = obj.find("difficult")
        difficult = int(difficult_tag.text) if difficult_tag is not None else 0

        if cls not in VOC_CLASSES:
            continue

        # YOLOv5 官方 VOC 转换脚本默认跳过 difficult=1
        if difficult == 1:
            continue

        xmlbox = obj.find("bndbox")
        xmin = float(xmlbox.find("xmin").text)
        xmax = float(xmlbox.find("xmax").text)
        ymin = float(xmlbox.find("ymin").text)
        ymax = float(xmlbox.find("ymax").text)

        x, y, bw, bh = convert_box((w, h), (xmin, xmax, ymin, ymax))
        cls_id = VOC_CLASSES.index(cls)
        lines.append(f"{cls_id} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}")

    out_txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def process_split(split_name):
    split_file = VOC_ROOT / "ImageSets" / "Main" / f"{split_name}.txt"
    with open(split_file, "r", encoding="utf-8") as f:
        image_ids = [x.strip() for x in f.readlines() if x.strip()]

    img_out_dir = OUT_ROOT / "images" / split_name
    label_out_dir = OUT_ROOT / "labels" / split_name
    img_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)

    for image_id in image_ids:
        src_img = VOC_ROOT / "JPEGImages" / f"{image_id}.jpg"
        src_xml = VOC_ROOT / "Annotations" / f"{image_id}.xml"

        dst_img = img_out_dir / f"{image_id}.jpg"
        dst_txt = label_out_dir / f"{image_id}.txt"

        if not src_img.exists() or not src_xml.exists():
            print(f"跳过缺失样本: {image_id}")
            continue

        shutil.copy2(src_img, dst_img)
        convert_one(src_xml, dst_txt)

    print(f"{split_name} 完成，共 {len(image_ids)} 张")


def write_yaml():
    yaml_path = OUT_ROOT / "voc2012.yaml"
    text = f"""path: {OUT_ROOT.as_posix()}
train: images/train
val: images/val

nc: 20
names:
  0: aeroplane
  1: bicycle
  2: bird
  3: boat
  4: bottle
  5: bus
  6: car
  7: cat
  8: chair
  9: cow
  10: diningtable
  11: dog
  12: horse
  13: motorbike
  14: person
  15: pottedplant
  16: sheep
  17: sofa
  18: train
  19: tvmonitor
"""
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"已生成: {yaml_path}")


if __name__ == "__main__":
    process_split("train")
    process_split("val")
    write_yaml()
    print("VOC2012 -> YOLO 格式转换完成")