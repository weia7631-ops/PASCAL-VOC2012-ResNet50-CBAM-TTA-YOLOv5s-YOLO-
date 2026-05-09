import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

try:
    from PIL import Image
except ImportError:
    Image = None

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]
CLASS_TO_IDX = {c: i for i, c in enumerate(VOC_CLASSES)}


def parse_xml(xml_path: Path, keep_difficult: bool = True) -> Tuple[Dict, List[str]]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    filename = root.findtext('filename', default='')
    size_node = root.find('size')
    width = int(size_node.findtext('width', default='0')) if size_node is not None else 0
    height = int(size_node.findtext('height', default='0')) if size_node is not None else 0

    classes = []
    for obj in root.findall('object'):
        name = obj.findtext('name', default='').strip()
        difficult = int(obj.findtext('difficult', default='0'))
        if (not keep_difficult) and difficult == 1:
            continue
        if name in CLASS_TO_IDX:
            classes.append(name)

    classes = sorted(set(classes))
    info = {
        'filename': filename,
        'width': width,
        'height': height,
        'num_objects': len(classes),
    }
    return info, classes


def read_split_ids(split_file: Path) -> List[str]:
    ids = []
    with open(split_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(line.split()[0])
    return ids


def verify_image(img_path: Path) -> Tuple[bool, str]:
    if not img_path.exists():
        return False, 'missing image'
    if Image is None:
        return True, ''
    try:
        with Image.open(img_path) as im:
            im.verify()
        return True, ''
    except Exception as e:
        return False, f'broken image: {e}'


def build_one_split(voc_root: Path, split: str, out_dir: Path, keep_difficult: bool, verify_images: bool) -> Dict:
    split_file = voc_root / 'ImageSets' / 'Main' / f'{split}.txt'
    if not split_file.exists():
        raise FileNotFoundError(f'Split file not found: {split_file}')

    ids = read_split_ids(split_file)
    images_dir = voc_root / 'JPEGImages'
    ann_dir = voc_root / 'Annotations'

    csv_path = out_dir / f'{split}_multilabel.csv'
    skipped = []
    class_freq = {c: 0 for c in VOC_CLASSES}
    multilabel_count = 0

    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        header = [
            'image_id', 'image_path', 'annotation_path', 'width', 'height',
            'num_labels', 'class_list'
        ] + VOC_CLASSES
        writer.writerow(header)

        for image_id in ids:
            xml_path = ann_dir / f'{image_id}.xml'
            jpg_path = images_dir / f'{image_id}.jpg'
            png_path = images_dir / f'{image_id}.png'
            img_path = jpg_path if jpg_path.exists() else png_path

            if not xml_path.exists():
                skipped.append({'image_id': image_id, 'reason': 'missing annotation'})
                continue

            try:
                info, classes = parse_xml(xml_path, keep_difficult=keep_difficult)
            except Exception as e:
                skipped.append({'image_id': image_id, 'reason': f'xml parse error: {e}'})
                continue

            if verify_images:
                ok, reason = verify_image(img_path)
                if not ok:
                    skipped.append({'image_id': image_id, 'reason': reason})
                    continue

            if len(classes) == 0:
                skipped.append({'image_id': image_id, 'reason': 'no valid class after filtering'})
                continue

            target = [0] * len(VOC_CLASSES)
            for c in classes:
                target[CLASS_TO_IDX[c]] = 1
                class_freq[c] += 1
            if sum(target) > 1:
                multilabel_count += 1

            writer.writerow([
                image_id,
                str(img_path.resolve()),
                str(xml_path.resolve()),
                info['width'],
                info['height'],
                sum(target),
                ' '.join(classes),
                *target,
            ])

    summary = {
        'split': split,
        'num_ids_in_split_file': len(ids),
        'num_valid_samples': len(ids) - len(skipped),
        'num_skipped': len(skipped),
        'num_multilabel_samples': multilabel_count,
        'class_frequency': class_freq,
        'csv_path': str(csv_path.resolve()),
        'skipped_samples_path': str((out_dir / f'{split}_skipped.json').resolve())
    }

    with open(out_dir / f'{split}_skipped.json', 'w', encoding='utf-8') as f:
        json.dump(skipped, f, ensure_ascii=False, indent=2)

    return summary


def main():
    parser = argparse.ArgumentParser(description='Build VOC2012 multi-label classification CSV from XML annotations.')
    parser.add_argument('--voc_root', type=str, required=True, help='Path to VOC2012, e.g. D:/VOCdevkit/VOC2012')
    parser.add_argument('--out_dir', type=str, default='outputs', help='Output directory')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'], help='Splits to process')
    parser.add_argument('--drop_difficult', action='store_true', help='Drop objects with difficult=1')
    parser.add_argument('--verify_images', action='store_true', help='Open each image to verify integrity')
    args = parser.parse_args()

    voc_root = Path(args.voc_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summary = {}
    for split in args.splits:
        summary = build_one_split(
            voc_root=voc_root,
            split=split,
            out_dir=out_dir,
            keep_difficult=not args.drop_difficult,
            verify_images=args.verify_images,
        )
        all_summary[split] = summary
        print(f"[{split}] valid={summary['num_valid_samples']}, skipped={summary['num_skipped']}, multilabel={summary['num_multilabel_samples']}")

    with open(out_dir / 'build_summary.json', 'w', encoding='utf-8') as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print(f'\nDone. Outputs saved to: {out_dir.resolve()}')


if __name__ == '__main__':
    main()
