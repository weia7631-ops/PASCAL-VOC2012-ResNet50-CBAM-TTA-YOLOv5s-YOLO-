import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]
CLASS_TO_IDX = {c: i for i, c in enumerate(VOC_CLASSES)}


def parse_xml_labels(xml_path: Path) -> List[str]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    labels = []
    for obj in root.findall('object'):
        name = obj.findtext('name', default='').strip()
        if name in CLASS_TO_IDX:
            labels.append(name)
    return sorted(set(labels))


def read_csv(csv_path: Path) -> List[Dict]:
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check_csv_integrity(rows: List[Dict]) -> Dict:
    missing_images = []
    missing_ann = []
    duplicates = []
    seen = set()
    class_freq = Counter()
    num_labels_counter = Counter()
    combo_counter = Counter()

    for row in rows:
        image_id = row['image_id']
        if image_id in seen:
            duplicates.append(image_id)
        seen.add(image_id)

        img_path = Path(row['image_path'])
        ann_path = Path(row['annotation_path'])
        if not img_path.exists():
            missing_images.append(image_id)
        if not ann_path.exists():
            missing_ann.append(image_id)

        labels = [c for c in VOC_CLASSES if int(row[c]) == 1]
        for c in labels:
            class_freq[c] += 1
        num_labels_counter[len(labels)] += 1
        combo_counter['|'.join(labels)] += 1

    return {
        'num_samples': len(rows),
        'num_duplicates': len(duplicates),
        'duplicates': duplicates[:50],
        'missing_images': missing_images[:50],
        'missing_annotations': missing_ann[:50],
        'class_frequency': dict(class_freq),
        'num_labels_distribution': dict(num_labels_counter),
        'top_10_label_combinations': combo_counter.most_common(10),
    }


def read_main_class_file(path: Path) -> Dict[str, int]:
    mapping = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = int(parts[1])
    return mapping


def cross_check_with_main(voc_root: Path, split: str) -> Dict:
    main_dir = voc_root / 'ImageSets' / 'Main'
    mismatches = defaultdict(list)
    summary = {}

    for cls in VOC_CLASSES:
        class_file = main_dir / f'{cls}_{split}.txt'
        if not class_file.exists():
            continue
        official_map = read_main_class_file(class_file)
        total_checked = 0
        mismatch_count = 0
        ignore_count = 0

        for image_id, official_value in official_map.items():
            xml_path = voc_root / 'Annotations' / f'{image_id}.xml'
            if not xml_path.exists():
                continue
            labels = parse_xml_labels(xml_path)
            xml_has_cls = 1 if cls in labels else -1

            if official_value == 0:
                ignore_count += 1
                continue
            total_checked += 1
            if xml_has_cls != official_value:
                mismatch_count += 1
                mismatches[cls].append({
                    'image_id': image_id,
                    'official': official_value,
                    'xml': xml_has_cls,
                })

        summary[cls] = {
            'checked_non_ambiguous': total_checked,
            'ignored_ambiguous': ignore_count,
            'mismatch_count': mismatch_count,
        }

    return {
        'summary_by_class': summary,
        'mismatch_examples': {k: v[:20] for k, v in mismatches.items()}
    }


def main():
    parser = argparse.ArgumentParser(description='Check VOC multi-label CSV and cross-check labels with ImageSets/Main class files.')
    parser.add_argument('--voc_root', type=str, required=True, help='Path to VOC2012')
    parser.add_argument('--csv_dir', type=str, required=True, help='Directory containing train_multilabel.csv / val_multilabel.csv')
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--out_dir', type=str, default='outputs_check')
    args = parser.parse_args()

    voc_root = Path(args.voc_root)
    csv_dir = Path(args.csv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    final_report = {}
    for split in args.splits:
        csv_path = csv_dir / f'{split}_multilabel.csv'
        rows = read_csv(csv_path)
        integrity = check_csv_integrity(rows)
        cross = cross_check_with_main(voc_root, split)
        final_report[split] = {
            'csv_integrity': integrity,
            'cross_check_with_main': cross,
        }
        print(f'[{split}] samples={integrity["num_samples"]}, duplicates={integrity["num_duplicates"]}')

    with open(out_dir / 'dataset_check_report.json', 'w', encoding='utf-8') as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    # Also save a compact txt report for easy screenshot/report writing
    txt_path = out_dir / 'dataset_check_report.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        for split, report in final_report.items():
            integ = report['csv_integrity']
            f.write(f'===== {split.upper()} =====\n')
            f.write(f"samples: {integ['num_samples']}\n")
            f.write(f"duplicates: {integ['num_duplicates']}\n")
            f.write(f"missing_images: {len(integ['missing_images'])}\n")
            f.write(f"missing_annotations: {len(integ['missing_annotations'])}\n")
            f.write('class_frequency:\n')
            for cls in VOC_CLASSES:
                f.write(f'  {cls}: {integ["class_frequency"].get(cls, 0)}\n')
            f.write('num_labels_distribution:\n')
            for k, v in sorted(integ['num_labels_distribution'].items(), key=lambda x: int(x[0])):
                f.write(f'  {k}: {v}\n')
            f.write('cross_check mismatches by class:\n')
            for cls in VOC_CLASSES:
                item = report['cross_check_with_main']['summary_by_class'].get(cls)
                if item:
                    f.write(f'  {cls}: {item["mismatch_count"]}/{item["checked_non_ambiguous"]}\n')
            f.write('\n')

    print(f'\nSaved report to: {txt_path.resolve()}')


if __name__ == '__main__':
    main()
