"""Utility helpers for ID generation, validation, filesystem paths, and session state."""

from __future__ import annotations

import json
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def ensure_directories(app) -> None:
    """Ensure all application runtime directories exist."""
    dirs = [
        app.config["INSTANCE_DIR"],
        app.config["UPLOAD_FOLDER"],
        app.config["ORIGINALS_FOLDER"],
        app.config["ANNOTATED_FOLDER"],
        app.config["SESSIONS_FOLDER"],
        app.config["GENERATED_REPORTS_FOLDER"],
        app.config["DATASET_DIR"],
        app.config["MODELS_DIR"],
    ]
    for directory in dirs:
        Path(directory).mkdir(parents=True, exist_ok=True)


def generate_report_id() -> str:
    """Generate a unique human-readable report ID like RG-20261222-A4F9C1."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    random_part = secrets.token_hex(3).upper()
    return f"RG-{date_part}-{random_part}"


def allowed_file(filename: str, allowed_extensions: set[str]) -> bool:
    """Check whether filename has an allowed image extension."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower().strip()
    return ext in allowed_extensions


def parse_optional_float(
    raw_value: str | None,
    min_value: float,
    max_value: float,
    field_label: str,
) -> tuple[float | None, str | None]:
    """Parse an optional numeric coordinate without inventing defaults."""
    if raw_value is None:
        return None, None
    cleaned = str(raw_value).strip()
    if not cleaned:
        return None, None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None, f"{field_label} must be a valid decimal number."
    if not (min_value <= parsed <= max_value):
        return None, f"{field_label} must be between {min_value} and {max_value}."
    return round(parsed, 6), None


def safe_static_relpath(relpath: str | None, static_root: Path) -> Path | None:
    """Resolve a relative path inside static/ safely, rejecting traversal attempts."""
    if not relpath:
        return None
    normalized = relpath.replace("\\", "/").lstrip("/")
    candidate = (static_root / normalized).resolve()
    try:
        candidate.relative_to(static_root.resolve())
    except ValueError:
        return None
    return candidate


def save_detection_session(sessions_dir: Path, payload: dict[str, Any]) -> str:
    """Persist an AI detection run payload on disk and return its UUID token."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    run_id = payload.get("run_id") or str(uuid.uuid4())
    payload["run_id"] = run_id
    payload.setdefault("created_at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    target = sessions_dir / f"{run_id}.json"
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return run_id


def load_detection_session(sessions_dir: Path, run_id: str | None) -> dict[str, Any] | None:
    """Load a persisted detection run payload by strict UUID validation."""
    if not run_id:
        return None
    try:
        valid_uuid = str(uuid.UUID(str(run_id).strip()))
    except ValueError:
        return None
    target = sessions_dir / f"{valid_uuid}.json"
    if not target.is_file():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_recent_sessions(sessions_dir: Path, limit: int = 8) -> list[dict[str, Any]]:
    """Return most recent persisted detection sessions sorted newest first."""
    if not sessions_dir.exists():
        return []
    files = sorted(
        sessions_dir.glob("*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    results: list[dict[str, Any]] = []
    for path in files[:limit]:
        try:
            results.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return results
