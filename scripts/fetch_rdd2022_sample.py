"""Fetch a balanced real RDD2022 sample subset and export CSV, JSON, XLSX, and YOLO splits.

Uses the official RDD2022 schema (D00, D10, D20, D40) and writes:
- dataset/raw/<country>/train/{images, annotations/xmls}
- dataset/train/ and dataset/val/ via scripts/prepare_dataset.py
- dataset/roadguard_rdd2022_dataset.csv
- dataset/roadguard_rdd2022_dataset.json
- dataset/roadguard_rdd2022_dataset.xlsx
"""

from __future__ import annotations

import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import openpyxl
import requests
from openpyxl.styles import Font, PatternFill

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DAMAGE_CLASSES
from modules.severity import assess_severity
from scripts.prepare_dataset import CLASS_MAP, prepare_dataset

CATEGORY_TO_CODE = {
    "longitudinal_crack": "D00",
    "transverse_crack": "D10",
    "alligator_crack": "D20",
    "pothole": "D40",
}


def _build_voc_xml(
    country: str,
    filename: str,
    width: int,
    height: int,
    objects: list[tuple[str, float, float, float, float]],
) -> str:
    root = ET.Element("annotation")
    ET.SubElement(root, "folder").text = country
    ET.SubElement(root, "filename").text = filename

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(width)
    ET.SubElement(size, "height").text = str(height)
    ET.SubElement(size, "depth").text = "3"

    for code, xmin, ymin, xmax, ymax in objects:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = code
        ET.SubElement(obj, "pose").text = "Unspecified"
        ET.SubElement(obj, "truncated").text = "0"
        ET.SubElement(obj, "difficult").text = "0"
        bnd = ET.SubElement(obj, "bndbox")
        ET.SubElement(bnd, "xmin").text = str(int(round(xmin)))
        ET.SubElement(bnd, "ymin").text = str(int(round(ymin)))
        ET.SubElement(bnd, "xmax").text = str(int(round(xmax)))
        ET.SubElement(bnd, "ymax").text = str(int(round(ymax)))

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")


def fetch_balanced_rdd2022_samples(
    raw_dir: Path,
    target_per_class: int = 10,
) -> list[dict[str, Any]]:
    """Fetch balanced real RDD2022 annotated images across D00, D10, D20, and D40."""
    class_quotas = {code: 0 for code in ("D00", "D10", "D20", "D40")}
    collected: list[dict[str, Any]] = []
    seen_srcs: set[str] = set()

    # Sample across offsets in train/validation splits to gather diverse countries & classes
    offsets = [0, 100, 300, 800, 1500, 3000, 5000, 8000, 11000, 14000, 17000]
    for split in ("train", "validation"):
        for offset in offsets:
            if all(cnt >= target_per_class for cnt in class_quotas.values()):
                break
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset=dronefreak/RDD2022&config=default&split={split}"
                f"&offset={offset}&length=100"
            )
            resp = requests.get(url, timeout=25)
            if not resp.ok:
                continue
            rows = resp.json().get("rows", [])
            for entry in rows:
                row = entry.get("row", {})
                objs = row.get("objects", {})
                cats = objs.get("category") or []
                bboxes = objs.get("bbox") or []
                img_meta = row.get("image") or {}
                img_src = img_meta.get("src")
                img_w = int(img_meta.get("width") or 0)
                img_h = int(img_meta.get("height") or 0)
                if not img_src or img_src in seen_srcs or not cats or img_w <= 0 or img_h <= 0:
                    continue

                parsed_objs: list[tuple[str, float, float, float, float]] = []
                for cat, box in zip(cats, bboxes):
                    code = CATEGORY_TO_CODE.get(str(cat).strip().lower())
                    if not code or len(box) != 4:
                        continue
                    x, y, w, h = [float(v) for v in box]
                    x1 = max(0.0, min(x, float(img_w)))
                    y1 = max(0.0, min(y, float(img_h)))
                    x2 = max(x1 + 1.0, min(x + w, float(img_w)))
                    y2 = max(y1 + 1.0, min(y + h, float(img_h)))
                    parsed_objs.append((code, x1, y1, x2, y2))

                if not parsed_objs:
                    continue

                # Prioritize samples that help fill underrepresented classes
                needed = any(class_quotas[obj[0]] < target_per_class for obj in parsed_objs)
                if not needed:
                    continue

                seen_srcs.add(img_src)
                country = str(row.get("country") or "Unknown").replace(" ", "_")
                idx = len(collected) + 1
                stem = f"RDD2022_{country}_{idx:04d}"
                filename = f"{stem}.jpg"

                img_dir = raw_dir / country / "train" / "images"
                xml_dir = raw_dir / country / "train" / "annotations" / "xmls"
                img_dir.mkdir(parents=True, exist_ok=True)
                xml_dir.mkdir(parents=True, exist_ok=True)

                img_bytes = requests.get(img_src, timeout=25).content
                (img_dir / filename).write_bytes(img_bytes)
                xml_str = _build_voc_xml(country, filename, img_w, img_h, parsed_objs)
                (xml_dir / f"{stem}.xml").write_text(xml_str, encoding="utf-8")

                for obj in parsed_objs:
                    class_quotas[obj[0]] += 1

                collected.append(
                    {
                        "sample_id": f"RDD-{idx:04d}",
                        "country": country,
                        "stem": f"{country}_{stem}",
                        "filename": filename,
                        "width": img_w,
                        "height": img_h,
                        "objects": parsed_objs,
                    }
                )

                if all(cnt >= target_per_class for cnt in class_quotas.values()):
                    break

    return collected


def export_tabular_datasets(dataset_dir: Path, samples: list[dict[str, Any]]) -> dict[str, str]:
    """Export curated RDD2022 annotations and heuristic severities to CSV, JSON, and XLSX."""
    train_images = {p.stem for p in (dataset_dir / "train" / "images").glob("*")}
    val_images = {p.stem for p in (dataset_dir / "val" / "images").glob("*")}

    rows: list[dict[str, Any]] = []
    for sample in samples:
        stem = sample["stem"]
        split = "train" if stem in train_images else ("val" if stem in val_images else "unknown")
        img_w = sample["width"]
        img_h = sample["height"]
        img_area = max(float(img_w * img_h), 1.0)

        det_dicts = [
            {
                "class_code": code,
                "confidence": 1.0,
                "bbox": [x1, y1, x2, y2],
            }
            for code, x1, y1, x2, y2 in sample["objects"]
        ]
        sev_info = assess_severity(det_dicts, img_w, img_h)

        for code, x1, y1, x2, y2 in sample["objects"]:
            box_w = x2 - x1
            box_h = y2 - y1
            area_pct = round(((box_w * box_h) / img_area) * 100.0, 2)
            rows.append(
                {
                    "sample_id": sample["sample_id"],
                    "split": split,
                    "country": sample["country"],
                    "image_filename": f"{stem}.jpg",
                    "image_width": img_w,
                    "image_height": img_h,
                    "damage_code": code,
                    "damage_name": DAMAGE_CLASSES[code]["name"],
                    "class_id": CLASS_MAP[code],
                    "bbox_x1": round(x1, 1),
                    "bbox_y1": round(y1, 1),
                    "bbox_x2": round(x2, 1),
                    "bbox_y2": round(y2, 1),
                    "yolo_x_center": round(((x1 + x2) / 2.0) / img_w, 6),
                    "yolo_y_center": round(((y1 + y2) / 2.0) / img_h, 6),
                    "yolo_width": round(box_w / img_w, 6),
                    "yolo_height": round(box_h / img_h, 6),
                    "box_area_pct": area_pct,
                    "image_severity": sev_info["severity"],
                }
            )

    fieldnames = list(rows[0].keys()) if rows else []

    csv_path = dataset_dir / "roadguard_rdd2022_dataset.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = dataset_dir / "roadguard_rdd2022_dataset.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    xlsx_path = dataset_dir / "roadguard_rdd2022_dataset.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "RDD2022_Annotations"
    ws.append(fieldnames)

    hdr_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    hdr_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(fieldnames) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = hdr_fill
        cell.font = hdr_font

    for row in rows:
        ws.append([row[col] for col in fieldnames])

    for col in ws.columns:
        max_len = max(len(str(c.value or "")) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 34)

    wb.save(xlsx_path)

    return {
        "csv": str(csv_path),
        "json": str(json_path),
        "xlsx": str(xlsx_path),
        "row_count": len(rows),
    }


def main() -> None:
    dataset_dir = PROJECT_ROOT / "dataset"
    raw_dir = dataset_dir / "raw"
    samples = fetch_balanced_rdd2022_samples(raw_dir=raw_dir, target_per_class=12)
    summary = prepare_dataset(raw_dir=raw_dir, output_dir=dataset_dir, val_split=0.2, seed=42)
    exports = export_tabular_datasets(dataset_dir, samples)
    print(json.dumps({"samples": len(samples), "summary": summary, "exports": exports}, indent=2))


if __name__ == "__main__":
    main()
