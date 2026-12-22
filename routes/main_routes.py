"""Main landing and damage assessment routes for RoadGuard AI."""

from __future__ import annotations

from flask import Blueprint, current_app, flash, render_template, request, session

from config import DAMAGE_CLASSES
from modules.database import Detection, Report
from modules.detection import inspect_model_status
from modules.helpers import list_recent_sessions, load_detection_session
from modules.severity import assess_severity

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def index():
    """Render the RoadGuard AI landing page with live system metrics."""
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])
    total_reports = Report.query.count()
    total_detections = Detection.query.count()
    resolved_reports = Report.query.filter_by(status="Resolved").count()
    high_severity_reports = Report.query.filter_by(severity="HIGH").count()

    return render_template(
        "index.html",
        active_page="home",
        model_status=model_status,
        damage_classes=DAMAGE_CLASSES,
        stats={
            "total_reports": total_reports,
            "total_detections": total_detections,
            "resolved_reports": resolved_reports,
            "high_severity_reports": high_severity_reports,
        },
    )


@main_bp.route("/assessment")
@main_bp.route("/assessment/<run_id>")
def assessment(run_id: str | None = None):
    """Render detailed explainable damage assessment for a detection run or saved report."""
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])
    report_id_param = request.args.get("report_id", "").strip()

    assessment_data = None
    source_type = None

    if report_id_param:
        report = Report.query.filter_by(report_id=report_id_param).first()
        if report is None:
            flash(f"Report '{report_id_param}' was not found.", "warning")
        else:
            det_list = [
                {
                    "class_code": det.damage_class.split(" ")[0].strip().upper(),
                    "class_name": DAMAGE_CLASSES.get(
                        det.damage_class.split(" ")[0].strip().upper(), {}
                    ).get("name", det.damage_class),
                    "class_label": DAMAGE_CLASSES.get(
                        det.damage_class.split(" ")[0].strip().upper(), {}
                    ).get("label", det.damage_class),
                    "color_hex": DAMAGE_CLASSES.get(
                        det.damage_class.split(" ")[0].strip().upper(), {}
                    ).get("color_hex", "#38BDF8"),
                    "confidence": det.confidence,
                    "confidence_pct": round(det.confidence * 100.0, 1),
                    "bbox": det.bbox_list or [0, 0, 0, 0],
                }
                for det in report.detections
            ]
            computed = assess_severity(det_list, 640, 640)
            if not det_list:
                computed["severity"] = report.severity
                computed["primary_category"] = report.damage_category
            assessment_data = {
                "report_id": report.report_id,
                "road_name": report.road_name,
                "locality": f"{report.locality}, {report.city}",
                "original_image_path": report.image_path,
                "annotated_image_path": report.annotated_image_path,
                "detections": det_list,
                "total_detections": len(det_list),
                "processing_time_ms": None,
                "assessment": computed,
            }
            source_type = "report"

    if assessment_data is None:
        target_run_id = run_id or session.get("last_run_id")
        if target_run_id:
            loaded = load_detection_session(
                current_app.config["SESSIONS_FOLDER"], target_run_id
            )
            if loaded is not None:
                assessment_data = loaded
                source_type = "run"
            elif run_id:
                flash("Requested detection session was not found or expired.", "warning")

    recent_runs = list_recent_sessions(current_app.config["SESSIONS_FOLDER"], limit=5)

    return render_template(
        "assessment.html",
        active_page="assessment",
        model_status=model_status,
        assessment_data=assessment_data,
        source_type=source_type,
        recent_runs=recent_runs,
        damage_classes=DAMAGE_CLASSES,
    )
