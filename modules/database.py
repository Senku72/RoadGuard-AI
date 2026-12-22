"""SQLAlchemy database models and initialization for RoadGuard AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import event
from sqlalchemy.engine import Engine

db = SQLAlchemy()


def utc_now() -> datetime:
    """Return a naive UTC timestamp compatible with SQLite DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    """Ensure SQLite enforces foreign key constraints on every connection."""
    module_name = type(dbapi_connection).__module__
    if "sqlite3" in module_name:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


class Report(db.Model):
    """Road damage complaint report submitted by citizens or operators."""

    __tablename__ = "reports"

    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(db.String(32), unique=True, nullable=False, index=True)
    reporter_name = db.Column(db.String(120), nullable=False)
    road_name = db.Column(db.String(200), nullable=False)
    locality = db.Column(db.String(150), nullable=False)
    city = db.Column(db.String(100), nullable=False)
    state = db.Column(db.String(100), nullable=False)
    latitude = db.Column(db.Float, nullable=True)
    longitude = db.Column(db.Float, nullable=True)
    description = db.Column(db.Text, nullable=True)
    damage_category = db.Column(db.String(120), nullable=False, default="Unassessed")
    severity = db.Column(db.String(20), nullable=False, default="LOW", index=True)
    status = db.Column(db.String(30), nullable=False, default="Pending", index=True)
    image_path = db.Column(db.String(500), nullable=True)
    annotated_image_path = db.Column(db.String(500), nullable=True)
    confidence_score = db.Column(db.Float, nullable=True)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now, index=True)

    detections = db.relationship(
        "Detection",
        back_populates="report",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="Detection.id.asc()",
    )
    remarks = db.relationship(
        "AdminRemark",
        back_populates="report",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="AdminRemark.created_at.desc()",
    )

    @property
    def has_valid_coordinates(self) -> bool:
        """Return True when both latitude and longitude are present and in bounds."""
        if self.latitude is None or self.longitude is None:
            return False
        return -90.0 <= self.latitude <= 90.0 and -180.0 <= self.longitude <= 180.0

    @property
    def display_image_path(self) -> str | None:
        """Prefer annotated image if available, otherwise original uploaded image."""
        return self.annotated_image_path or self.image_path

    def to_map_dict(self) -> dict:
        """Serialize minimal fields needed for interactive map markers."""
        return {
            "report_id": self.report_id,
            "road_name": self.road_name,
            "locality": self.locality,
            "city": self.city,
            "state": self.state,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "damage_category": self.damage_category,
            "severity": self.severity,
            "status": self.status,
            "detection_count": len(self.detections),
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M"),
        }


class Detection(db.Model):
    """Individual YOLO road damage bounding-box detection linked to a report."""

    __tablename__ = "detections"

    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(
        db.String(32),
        db.ForeignKey("reports.report_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    damage_class = db.Column(db.String(64), nullable=False, index=True)
    confidence = db.Column(db.Float, nullable=False)
    bounding_box = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    report = db.relationship("Report", back_populates="detections")

    @property
    def bbox_list(self) -> list[float]:
        """Decode stored JSON bounding box coordinates safely."""
        try:
            coords = json.loads(self.bounding_box)
            return [float(c) for c in coords] if isinstance(coords, list) else []
        except (ValueError, TypeError):
            return []


class AdminRemark(db.Model):
    """Administrative inspection or repair remarks attached to a report."""

    __tablename__ = "admin_remarks"

    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(
        db.String(32),
        db.ForeignKey("reports.report_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    remark = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=utc_now)

    report = db.relationship("Report", back_populates="remarks")


def init_db(app) -> None:
    """Create required instance directories and initialize SQLite tables."""
    app.config["INSTANCE_DIR"].mkdir(parents=True, exist_ok=True)
    db.init_app(app)
    with app.app_context():
        db.create_all()
