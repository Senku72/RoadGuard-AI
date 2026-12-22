"""YOLOv8 road damage detection engine with strict trained-weights verification."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any

from config import CLASS_ID_TO_CODE, DAMAGE_CLASSES
from modules.image_processing import render_annotated_image
from modules.severity import assess_severity

_MODEL_LOCK = threading.Lock()
_CACHED_MODEL: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "model": None,
}

EXPECTED_CLASS_CODES = {"D00", "D10", "D20", "D40"}


def _normalize_class_code(raw_name: str, class_id: int) -> str | None:
    """Map model output label or class index to canonical RDD2022 code."""
    cleaned = re.sub(r"[_-]+", " ", str(raw_name).strip().upper())
    cleaned = re.sub(r"\s+", " ", cleaned)
    for code in EXPECTED_CLASS_CODES:
        if cleaned == code or cleaned.startswith(f"{code} "):
            return code
    alias_map = {
        "LONGITUDINAL CRACK": "D00",
        "TRANSVERSE CRACK": "D10",
        "ALLIGATOR CRACK": "D20",
        "POTHOLE": "D40",
    }
    if cleaned in alias_map:
        return alias_map[cleaned]
    if class_id in CLASS_ID_TO_CODE and cleaned in {"0", "1", "2", "3"}:
        return CLASS_ID_TO_CODE[class_id]
    return None


def _extract_model_classes(names_obj: Any) -> dict[int, str]:
    """Normalize Ultralytics model.names into an integer-keyed mapping."""
    if isinstance(names_obj, dict):
        return {int(k): str(v) for k, v in names_obj.items()}
    if isinstance(names_obj, (list, tuple)):
        return {idx: str(val) for idx, val in enumerate(names_obj)}
    return {}


def inspect_model_status(model_path: Path) -> dict[str, Any]:
    """Check whether trained RDD2022 weights exist and contain the expected road classes.

    Generic COCO weights are explicitly rejected so uncalibrated predictions are never served.
    """
    resolved = Path(model_path).resolve()
    if not resolved.is_file():
        return {
            "configured": False,
            "status": "model-not-configured",
            "model_path": str(resolved),
            "message": (
                "Trained RDD2022 weights were not found at models/best.pt. "
                "Prepare the RDD2022 dataset with scripts/prepare_dataset.py and train "
                "the model with scripts/train_model.py before running inference."
            ),
            "expected_classes": sorted(EXPECTED_CLASS_CODES),
            "loaded_classes": [],
        }

    try:
        model = _get_or_load_model(resolved)
    except Exception as exc:
        return {
            "configured": False,
            "status": "model-load-error",
            "model_path": str(resolved),
            "message": f"Failed to load weights at models/best.pt: {exc}",
            "expected_classes": sorted(EXPECTED_CLASS_CODES),
            "loaded_classes": [],
        }

    raw_names = _extract_model_classes(getattr(model, "names", {}))
    mapped_codes = {
        code
        for cls_id, raw_name in raw_names.items()
        if (code := _normalize_class_code(raw_name, cls_id)) is not None
    }

    # Reject generic COCO weights (80 classes like person, bicycle, car) or unrelated models
    if len(raw_names) > 10 or not mapped_codes:
        return {
            "configured": False,
            "status": "model-not-configured",
            "model_path": str(resolved),
            "message": (
                "The weights file at models/best.pt does not match the RDD2022 road damage "
                "schema (D00, D10, D20, D40). Generic COCO weights cannot be used as a "
                "trained road damage detector."
            ),
            "expected_classes": sorted(EXPECTED_CLASS_CODES),
            "loaded_classes": list(raw_names.values())[:10],
        }

    return {
        "configured": True,
        "status": "ready",
        "model_path": str(resolved),
        "message": "Trained RDD2022 YOLOv8 model loaded and ready for inference.",
        "expected_classes": sorted(EXPECTED_CLASS_CODES),
        "loaded_classes": sorted(mapped_codes),
        "file_size_mb": round(resolved.stat().st_size / (1024 * 1024), 2),
    }


def _get_or_load_model(model_path: Path):
    """Thread-safe cached YOLO model loader keyed by resolved path and mtime."""
    resolved = Path(model_path).resolve()
    mtime = resolved.stat().st_mtime
    with _MODEL_LOCK:
        if (
            _CACHED_MODEL["model"] is not None
            and _CACHED_MODEL["path"] == str(resolved)
            and _CACHED_MODEL["mtime"] == mtime
        ):
            return _CACHED_MODEL["model"]

        from ultralytics import YOLO

        model = YOLO(str(resolved))
        _CACHED_MODEL["path"] = str(resolved)
        _CACHED_MODEL["mtime"] = mtime
        _CACHED_MODEL["model"] = model
        return model


def run_road_damage_detection(
    image_path: Path,
    image_rel_path: str,
    image_width: int,
    image_height: int,
    model_path: Path,
    annotated_dir: Path,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Run YOLOv8 inference on a road image and compute severity + annotated output."""
    status = inspect_model_status(model_path)
    if not status["configured"]:
        return {
            "success": False,
            "model_status": status,
            "error": status["message"],
        }

    model = _get_or_load_model(Path(model_path))
    raw_names = _extract_model_classes(getattr(model, "names", {}))

    start_time = time.perf_counter()
    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    detections: list[dict[str, Any]] = []
    if results:
        result = results[0]
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
                cls_id = int(cls_val)
                raw_label = raw_names.get(cls_id, str(cls_id))
                code = _normalize_class_code(raw_label, cls_id)
                if code is None:
                    continue
                meta = DAMAGE_CLASSES[code]
                bbox_rounded = [round(float(v), 2) for v in coords[:4]]
                detections.append(
                    {
                        "class_code": code,
                        "class_name": meta["name"],
                        "class_label": meta["label"],
                        "color_hex": meta["color_hex"],
                        "confidence": round(float(conf_val), 4),
                        "confidence_pct": round(float(conf_val) * 100.0, 1),
                        "bbox": bbox_rounded,
                    }
                )

    # Sort detections by descending confidence for clarity
    detections.sort(key=lambda item: item["confidence"], reverse=True)

    annotated_info = render_annotated_image(
        source_path=image_path,
        detections=detections,
        annotated_dir=annotated_dir,
    )
    assessment = assess_severity(detections, image_width, image_height)

    return {
        "success": True,
        "model_status": status,
        "original_image_path": image_rel_path,
        "annotated_image_path": annotated_info["rel_path"],
        "annotated_filename": annotated_info["filename"],
        "image_width": image_width,
        "image_height": image_height,
        "detections": detections,
        "total_detections": len(detections),
        "processing_time_ms": elapsed_ms,
        "assessment": assessment,
    }
