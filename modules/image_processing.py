"""Secure image validation, normalization, and bounding-box annotation rendering."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import DAMAGE_CLASSES
from modules.helpers import allowed_file


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, size, or integrity checks."""


def validate_and_save_upload(
    file_storage: FileStorage | None,
    originals_dir: Path,
    allowed_extensions: set[str],
    min_dim: int = 64,
    max_dim: int = 8192,
) -> dict[str, Any]:
    """Validate an uploaded road image via Pillow and persist a clean copy."""
    if file_storage is None or not file_storage.filename:
        raise ImageValidationError("Please select an image file to upload.")

    safe_original_name = secure_filename(file_storage.filename)
    if not allowed_file(safe_original_name, allowed_extensions):
        raise ImageValidationError(
            "Unsupported file type. Allowed formats: JPG, JPEG, PNG."
        )

    ext = safe_original_name.rsplit(".", 1)[1].lower()
    originals_dir.mkdir(parents=True, exist_ok=True)

    # Verify image signature before invoking PIL (prevents Ultralytics' PIL patch from attempting pi-heif auto-install)
    file_storage.stream.seek(0)
    header = file_storage.stream.read(16)
    is_jpeg_sig = header.startswith(b"\xff\xd8\xff")
    is_png_sig = header.startswith(b"\x89PNG\r\n\x1a\n")
    if not (is_jpeg_sig or is_png_sig):
        raise ImageValidationError(
            "Uploaded file is corrupted or is not a valid JPG/PNG image."
        )

    # First pass: verify image header & payload integrity
    file_storage.stream.seek(0)
    try:
        with Image.open(file_storage.stream, formats=["JPEG", "PNG"]) as probe:
            probe.verify()
    except Exception as exc:
        raise ImageValidationError(
            "Uploaded file is corrupted or is not a valid JPG/PNG image."
        ) from exc

    # Second pass: decode pixels, normalize EXIF orientation, enforce dimensions
    file_storage.stream.seek(0)
    try:
        with Image.open(file_storage.stream, formats=["JPEG", "PNG"]) as img:
            if img.format not in {"JPEG", "PNG"}:
                raise ImageValidationError(
                    "Invalid image encoding. Only JPEG and PNG images are accepted."
                )
            normalized = ImageOps.exif_transpose(img)
            width, height = normalized.size
            if width < min_dim or height < min_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are too small. Minimum is {min_dim}x{min_dim} px."
                )
            if width > max_dim or height > max_dim:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed {max_dim}x{max_dim} px."
                )

            if ext in {"jpg", "jpeg"}:
                save_format = "JPEG"
                out_ext = "jpg"
                converted = normalized.convert("RGB")
            else:
                save_format = "PNG"
                out_ext = "png"
                converted = normalized.convert("RGB")

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            filename = f"road_{timestamp}_{uuid.uuid4().hex[:8]}.{out_ext}"
            dest_path = originals_dir / filename
            converted.save(dest_path, format=save_format, quality=94)
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError(f"Failed to process uploaded image: {exc}") from exc

    return {
        "filename": filename,
        "original_filename": safe_original_name,
        "abs_path": dest_path,
        "rel_path": f"uploads/originals/{filename}",
        "width": width,
        "height": height,
    }


def render_annotated_image(
    source_path: Path,
    detections: list[dict[str, Any]],
    annotated_dir: Path,
) -> dict[str, Any]:
    """Render clean bounding boxes and class/confidence badges onto an uploaded road image."""
    annotated_dir.mkdir(parents=True, exist_ok=True)

    # Read safely on Windows Unicode paths via numpy + cv2.imdecode
    raw_bytes = np.fromfile(str(source_path), dtype=np.uint8)
    image = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageValidationError("Unable to decode image for annotation rendering.")

    img_h, img_w = image.shape[:2]
    scale_factor = max(min(img_w, img_h) / 720.0, 0.75)
    box_thickness = max(2, int(round(2.5 * scale_factor)))
    font_scale = max(0.5, 0.58 * scale_factor)
    font_thickness = max(1, int(round(1.6 * scale_factor)))

    overlay = image.copy()

    for det in detections:
        code = det.get("class_code", "D00")
        conf = float(det.get("confidence", 0.0))
        x1, y1, x2, y2 = [int(round(v)) for v in det.get("bbox", [0, 0, 0, 0])]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        meta = DAMAGE_CLASSES.get(code, {})
        color = meta.get("color_bgr", (255, 229, 0))
        short_name = meta.get("short_name", code)

        # Subtle semi-transparent interior fill
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

    cv2.addWeighted(overlay, 0.14, image, 0.86, 0, image)

    for det in detections:
        code = det.get("class_code", "D00")
        conf = float(det.get("confidence", 0.0))
        x1, y1, x2, y2 = [int(round(v)) for v in det.get("bbox", [0, 0, 0, 0])]
        x1 = max(0, min(x1, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        x2 = max(x1 + 1, min(x2, img_w))
        y2 = max(y1 + 1, min(y2, img_h))

        meta = DAMAGE_CLASSES.get(code, {})
        color = meta.get("color_bgr", (255, 229, 0))
        short_name = meta.get("short_name", code)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, box_thickness)

        label_text = f"{code} {short_name} {conf * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        pad_x = 8
        pad_y = 6
        label_h = text_h + baseline + pad_y * 2
        label_w = text_w + pad_x * 2

        label_top = y1 - label_h
        if label_top < 0:
            label_top = min(y1 + 2, max(0, img_h - label_h))
        label_left = min(x1, max(0, img_w - label_w))

        cv2.rectangle(
            image,
            (label_left, label_top),
            (label_left + label_w, label_top + label_h),
            color,
            -1,
        )
        # Choose dark text on bright colors (cyan/amber) and white text on magenta/coral
        text_color = (15, 23, 42) if code in {"D00", "D10"} else (255, 255, 255)
        cv2.putText(
            image,
            label_text,
            (label_left + pad_x, label_top + text_h + pad_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            font_thickness,
            cv2.LINE_AA,
        )

    out_name = f"annotated_{source_path.stem}.jpg"
    out_path = annotated_dir / out_name
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not success:
        raise ImageValidationError("Failed to encode annotated road damage image.")
    out_path.write_bytes(encoded.tobytes())

    return {
        "filename": out_name,
        "abs_path": out_path,
        "rel_path": f"uploads/annotated/{out_name}",
    }
