"""Application configuration and domain constants for RoadGuard AI."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _resolve_path(raw_path: str | Path, default_path: Path) -> Path:
    """Resolve a path relative to BASE_DIR if not already absolute."""
    if not raw_path:
        return default_path
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate).resolve()


def _resolve_database_uri(raw_uri: str | None, instance_dir: Path) -> str:
    """Normalize SQLite URIs so relative database paths resolve reliably."""
    default_db = instance_dir / "roadguard.db"
    if not raw_uri:
        return f"sqlite:///{default_db.as_posix()}"
    if raw_uri.startswith("sqlite:///") and not raw_uri.startswith("sqlite:////"):
        rel_part = raw_uri.removeprefix("sqlite:///")
        rel_path = Path(rel_part)
        if not rel_path.is_absolute():
            return f"sqlite:///{(BASE_DIR / rel_path).resolve().as_posix()}"
    return raw_uri


DAMAGE_CLASSES = {
    "D00": {
        "id": 0,
        "code": "D00",
        "name": "Longitudinal Crack",
        "label": "D00 - Longitudinal Crack",
        "short_name": "Longitudinal",
        "description": "Cracking running parallel to the pavement centerline or traffic lane.",
        "severity_weight": 1.2,
        "color_hex": "#00E5FF",
        "color_bgr": (255, 229, 0),
        "maintenance": (
            "Clean crack channels with compressed air and apply hot-pour rubberized "
            "bituminous sealant; verify adjacent edge drainage."
        ),
    },
    "D10": {
        "id": 1,
        "code": "D10",
        "name": "Transverse Crack",
        "label": "D10 - Transverse Crack",
        "short_name": "Transverse",
        "description": "Cracking oriented perpendicular to traffic flow, often linked to thermal shrinkage.",
        "severity_weight": 1.5,
        "color_hex": "#FFB300",
        "color_bgr": (0, 179, 255),
        "maintenance": (
            "Perform route-and-seal waterproofing across transverse joints to prevent "
            "subgrade moisture penetration and edge spalling."
        ),
    },
    "D20": {
        "id": 2,
        "code": "D20",
        "name": "Alligator Crack",
        "label": "D20 - Alligator Crack",
        "short_name": "Alligator",
        "description": "Interconnected fatigue cracking pattern indicating asphalt structural stress.",
        "severity_weight": 2.5,
        "color_hex": "#D946EF",
        "color_bgr": (239, 70, 217),
        "maintenance": (
            "Schedule localized mill-and-fill or full-depth asphalt patching and inspect "
            "road base compaction and drainage."
        ),
    },
    "D40": {
        "id": 3,
        "code": "D40",
        "name": "Pothole",
        "label": "D40 - Pothole",
        "short_name": "Pothole",
        "description": "Localized pavement cavity caused by surface disintegration and traffic wear.",
        "severity_weight": 3.0,
        "color_hex": "#FF4D6D",
        "color_bgr": (109, 77, 255),
        "maintenance": (
            "Prioritize field patching: square-cut cavity edges, remove loose debris, "
            "apply tack coat, and compact hot-mix or high-performance cold-mix asphalt."
        ),
    },
}

CLASS_ID_TO_CODE = {meta["id"]: code for code, meta in DAMAGE_CLASSES.items()}
VALID_SEVERITIES = ("LOW", "MEDIUM", "HIGH")
VALID_STATUSES = ("Pending", "In Progress", "Resolved")


class Config:
    """Central Flask configuration."""

    SECRET_KEY = os.getenv("SECRET_KEY", "roadguard-ai-dev-secret-key-change-in-prod")
    INSTANCE_DIR = BASE_DIR / "instance"
    SQLALCHEMY_DATABASE_URI = _resolve_database_uri(
        os.getenv("DATABASE_URL"), INSTANCE_DIR
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        "connect_args": {"check_same_thread": False},
    }

    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
    ORIGINALS_FOLDER = UPLOAD_FOLDER / "originals"
    ANNOTATED_FOLDER = UPLOAD_FOLDER / "annotated"
    SESSIONS_FOLDER = INSTANCE_DIR / "sessions"
    GENERATED_REPORTS_FOLDER = BASE_DIR / "generated_reports"
    DATASET_DIR = BASE_DIR / "dataset"
    MODELS_DIR = BASE_DIR / "models"
    MODEL_PATH = _resolve_path(
        os.getenv("MODEL_PATH", "models/best.pt"), BASE_DIR / "models" / "best.pt"
    )

    ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "10")) * 1024 * 1024
    MIN_IMAGE_DIMENSION = 64
    MAX_IMAGE_DIMENSION = 8192

    DETECTION_CONF_THRESHOLD = float(os.getenv("DETECTION_CONF_THRESHOLD", "0.25"))
    DETECTION_IOU_THRESHOLD = float(os.getenv("DETECTION_IOU_THRESHOLD", "0.45"))

    MAP_DEFAULT_LAT = float(os.getenv("MAP_DEFAULT_LAT", "23.0225"))
    MAP_DEFAULT_LNG = float(os.getenv("MAP_DEFAULT_LNG", "72.5714"))
    MAP_DEFAULT_ZOOM = int(os.getenv("MAP_DEFAULT_ZOOM", "12"))

    DAMAGE_CLASSES = DAMAGE_CLASSES
    VALID_SEVERITIES = VALID_SEVERITIES
    VALID_STATUSES = VALID_STATUSES
