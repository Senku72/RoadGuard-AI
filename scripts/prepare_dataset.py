"""RDD2022 Pascal VOC XML to YOLO dataset preparation and validation script.

Supports official RDD2022 archives (https://github.com/sekilab/RoadDamageDetector)
across country folders (Japan, India, Czech, Norway, United_States, China_MotorBike,
China_Drone), converting D00, D10, D20, and D40 annotations to Ultralytics YOLO format.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

CLASS_MAP = {
    "D00": 0,  # Longitudinal Crack
    "D10": 1,  # Transverse Crack
    "D20": 2,  # Alligator Crack
    "D40": 3,  # Pothole
}
CLASS_NAMES = ["D00", "D10", "D20", "D40"]
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def find_matching_image(xml_path: Path, filename_hint: str | None) -> Path | None:
    """Locate the road image corresponding to a Pascal VOC XML annotation file."""
    stem = xml_path.stem
    candidate_dirs = [
        xml_path.parent,
        xml_path.parent.parent / "images",
        xml_path.parent.parent / "JPEGImages",
        xml_path.parent.parent.parent / "images",
        xml_path.parent.parent.parent / "JPEGImages",
    ]
    for directory in candidate_dirs:
        if not directory.is_dir():
            continue
        if filename_hint:
            direct = directory / Path(filename_hint).name
            if direct.is_file():
                return direct
        for ext in IMAGE_EXTENSIONS:
            cand = directory / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def parse_voc_xml(
    xml_path: Path,
    image_path: Path,
) -> tuple[list[str], Counter[str], int]:
    """Parse a Pascal VOC XML annotation file into normalized YOLO label lines."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    width = 0
    height = 0
    size_node = root.find("size")
    if size_node is not None:
        try:
            width = int(float(size_node.findtext("width", "0")))
            height = int(float(size_node.findtext("height", "0")))
        except ValueError:
            width, height = 0, 0

    if width <= 0 or height <= 0:
        with Image.open(image_path) as img:
            width, height = img.size

    yolo_lines: list[str] = []
    class_counts: Counter[str] = Counter()
    ignored_objects = 0

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().upper()
        if raw_name not in CLASS_MAP:
            ignored_objects += 1
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            ignored_objects += 1
            continue

        try:
            xmin = float(bndbox.findtext("xmin", "0"))
            ymin = float(bndbox.findtext("ymin", "0"))
            xmax = float(bndbox.findtext("xmax", "0"))
            ymax = float(bndbox.findtext("ymax", "0"))
        except ValueError:
            ignored_objects += 1
            continue

        # Clamp bounding coordinates to valid image bounds
        xmin = max(0.0, min(xmin, float(width)))
        xmax = max(0.0, min(xmax, float(width)))
        ymin = max(0.0, min(ymin, float(height)))
        ymax = max(0.0, min(ymax, float(height)))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w <= 1.0 or box_h <= 1.0:
            ignored_objects += 1
            continue

        x_center = ((xmin + xmax) / 2.0) / float(width)
        y_center = ((ymin + ymax) / 2.0) / float(height)
        norm_w = box_w / float(width)
        norm_h = box_h / float(height)

        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        norm_w = min(max(norm_w, 0.0), 1.0)
        norm_h = min(max(norm_h, 0.0), 1.0)

        cls_id = CLASS_MAP[raw_name]
        yolo_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
        class_counts[raw_name] += 1

    return yolo_lines, class_counts, ignored_objects


def validate_prepared_split(split_dir: Path) -> dict[str, Any]:
    """Validate images and YOLO label files in a prepared train or val split."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    image_files = sorted(
        [p for p in images_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    )

    valid_images = 0
    invalid_images = 0
    invalid_labels = 0
    box_count = 0

    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                img.verify()
            valid_images += 1
        except Exception:
            invalid_images += 1
            continue

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            invalid_labels += 1
            continue

        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                invalid_labels += 1
                continue
            try:
                cls_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                invalid_labels += 1
                continue
            if cls_id not in {0, 1, 2, 3} or any(not (0.0 <= c <= 1.0) for c in coords):
                invalid_labels += 1
                continue
            box_count += 1

    return {
        "valid_images": valid_images,
        "invalid_images": invalid_images,
        "invalid_labels": invalid_labels,
        "total_boxes": box_count,
    }


def _infer_prefix(xml_path: Path, raw_dir: Path) -> str:
    """Create a collision-free prefix from the country/subset directory name."""
    try:
        rel_parts = xml_path.relative_to(raw_dir).parts
        if len(rel_parts) > 1:
            return rel_parts[0].replace(" ", "_")
    except ValueError:
        pass
    return "RDD"


def prepare_dataset(
    raw_dir: Path,
    output_dir: Path,
    val_split: float = 0.2,
    seed: int = 42,
    include_empty: bool = False,
    countries: list[str] | None = None,
    use_symlink: bool = False,
) -> dict[str, Any]:
    """Convert raw RDD2022 Pascal VOC annotations into YOLO train/val splits."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory does not exist: {raw_dir}. "
            "Download RDD2022 archives from https://github.com/sekilab/RoadDamageDetector "
            "and extract them into dataset/raw/ first."
        )

    xml_files = sorted(raw_dir.rglob("*.xml"))
    if countries:
        allowed_countries = {c.strip().lower() for c in countries if c.strip()}
        xml_files = [
            p
            for p in xml_files
            if any(part.lower() in allowed_countries for part in p.relative_to(raw_dir).parts)
        ]

    if not xml_files:
        raise FileNotFoundError(
            f"No Pascal VOC .xml annotation files found under {raw_dir}."
        )

    samples: list[dict[str, Any]] = []
    missing_images = 0
    corrupted_images = 0
    ignored_objects_total = 0
    skipped_empty_samples = 0
    total_class_counts: Counter[str] = Counter()

    for xml_path in xml_files:
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue

        filename_hint = root.findtext("filename")
        img_path = find_matching_image(xml_path, filename_hint)
        if img_path is None:
            missing_images += 1
            continue

        try:
            with Image.open(img_path) as probe:
                probe.verify()
        except Exception:
            corrupted_images += 1
            continue

        yolo_lines, cls_counts, ignored_cnt = parse_voc_xml(xml_path, img_path)
        ignored_objects_total += ignored_cnt

        if not yolo_lines and not include_empty:
            skipped_empty_samples += 1
            continue

        total_class_counts.update(cls_counts)
        prefix = _infer_prefix(xml_path, raw_dir)
        unique_stem = f"{prefix}_{xml_path.stem}"

        samples.append(
            {
                "stem": unique_stem,
                "image_path": img_path,
                "yolo_lines": yolo_lines,
                "country": prefix,
            }
        )

    if not samples:
        raise RuntimeError(
            "No valid RDD2022 image/annotation pairs remained after filtering for "
            "D00, D10, D20, and D40."
        )

    rng = random.Random(seed)
    rng.shuffle(samples)

    val_count = max(1, int(round(len(samples) * val_split))) if len(samples) > 1 else 0
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]

    for split_name, split_items in [("train", train_samples), ("val", val_samples)]:
        img_out_dir = output_dir / split_name / "images"
        lbl_out_dir = output_dir / split_name / "labels"
        if img_out_dir.exists():
            shutil.rmtree(img_out_dir)
        if lbl_out_dir.exists():
            shutil.rmtree(lbl_out_dir)
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for item in split_items:
            src_img: Path = item["image_path"]
            dest_img = img_out_dir / f"{item['stem']}{src_img.suffix.lower()}"
            dest_lbl = lbl_out_dir / f"{item['stem']}.txt"

            if use_symlink:
                dest_img.symlink_to(src_img.resolve())
            else:
                shutil.copy2(src_img, dest_img)

            dest_lbl.write_text("\n".join(item["yolo_lines"]), encoding="utf-8")

    dataset_yaml = {
        "path": str(output_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "nc": len(CLASS_NAMES),
        "names": {idx: name for idx, name in enumerate(CLASS_NAMES)},
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    train_val_check = {
        "train": validate_prepared_split(output_dir / "train"),
        "val": validate_prepared_split(output_dir / "val"),
    }

    summary = {
        "raw_dir": str(raw_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "dataset_yaml": str(yaml_path.resolve()),
        "total_xml_scanned": len(xml_files),
        "total_valid_samples": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "missing_images": missing_images,
        "corrupted_images": corrupted_images,
        "skipped_empty_samples": skipped_empty_samples,
        "ignored_non_target_objects": ignored_objects_total,
        "class_instance_counts": dict(total_class_counts),
        "validation": train_val_check,
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert RDD2022 Pascal VOC XML annotations into YOLO format."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("dataset/raw"),
        help="Directory containing extracted RDD2022 country folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dataset"),
        help="Destination YOLO dataset root directory (writes train/, val/, dataset.yaml).",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation split ratio between 0.05 and 0.5 (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting.",
    )
    parser.add_argument(
        "--countries",
        nargs="*",
        default=None,
        help="Optional list of country subfolders to include (e.g. India Japan Czech).",
    )
    parser.add_argument(
        "--include-empty",
        action="store_true",
        help="Include images that have zero D00/D10/D20/D40 objects as negative samples.",
    )
    parser.add_argument(
        "--symlink",
        action="store_true",
        help="Symlink images instead of copying to save disk space.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate an already prepared dataset/ directory without rewriting files.",
    )

    args = parser.parse_args()

    if args.verify_only:
        report = {
            "train": validate_prepared_split(args.output_dir / "train"),
            "val": validate_prepared_split(args.output_dir / "val"),
        }
        print(json.dumps(report, indent=2))
        return

    if not (0.05 <= args.val_split <= 0.5):
        parser.error("--val-split must be between 0.05 and 0.5")

    summary = prepare_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        val_split=args.val_split,
        seed=args.seed,
        include_empty=args.include_empty,
        countries=args.countries,
        use_symlink=args.symlink,
    )
    print("RDD2022 dataset preparation complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
