"""Admin analytics dashboard routes backed strictly by live SQLite aggregations."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import Any

from flask import Blueprint, current_app, jsonify, render_template, request
from sqlalchemy import or_

from config import DAMAGE_CLASSES, VALID_SEVERITIES
from modules.database import Detection, Report
from modules.detection import inspect_model_status

admin_bp = Blueprint("admin", __name__)


def _parse_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str.strip(), "%Y-%m-%d")
    except ValueError:
        return None


def _compute_dashboard_payload(
    search_q: str = "",
    severity_filter: str = "",
    start_date: str = "",
    end_date: str = "",
) -> dict[str, Any]:
    """Query SQLite reports and detections to build real-time dashboard metrics."""
    query = Report.query

    if search_q:
        like_expr = f"%{search_q}%"
        query = query.filter(
            or_(
                Report.report_id.ilike(like_expr),
                Report.road_name.ilike(like_expr),
                Report.locality.ilike(like_expr),
                Report.city.ilike(like_expr),
                Report.reporter_name.ilike(like_expr),
            )
        )
    if severity_filter in VALID_SEVERITIES:
        query = query.filter(Report.severity == severity_filter)

    parsed_start = _parse_date(start_date)
    parsed_end = _parse_date(end_date)
    if parsed_start is not None:
        query = query.filter(Report.created_at >= parsed_start)
    if parsed_end is not None:
        query = query.filter(Report.created_at < parsed_end + timedelta(days=1))

    reports = query.order_by(Report.created_at.desc()).all()
    report_ids = [r.report_id for r in reports]

    detections = (
        Detection.query.filter(Detection.report_id.in_(report_ids)).all()
        if report_ids
        else []
    )

    total_reports = len(reports)
    total_detections = len(detections)
    high_severity = sum(1 for r in reports if r.severity == "HIGH")
    pending_reports = sum(1 for r in reports if r.status == "Pending")
    in_progress_reports = sum(1 for r in reports if r.status == "In Progress")
    resolved_reports = sum(1 for r in reports if r.status == "Resolved")

    # 1. Damage category distribution (per class across detections, or manual categories)
    class_counter: Counter[str] = Counter()
    for code in DAMAGE_CLASSES:
        class_counter[DAMAGE_CLASSES[code]["label"]] = 0

    for det in detections:
        code = det.damage_class.split(" ")[0].strip().upper()
        if code in DAMAGE_CLASSES:
            class_counter[DAMAGE_CLASSES[code]["label"]] += 1
        else:
            class_counter[det.damage_class] += 1

    # Also capture reports submitted without YOLO detections so manual category reports show up cleanly
    for r in reports:
        if not r.detections:
            cat = r.damage_category or "Unassessed"
            class_counter[cat] += 1

    # 2. Severity distribution
    sev_counts = {
        "LOW": sum(1 for r in reports if r.severity == "LOW"),
        "MEDIUM": sum(1 for r in reports if r.severity == "MEDIUM"),
        "HIGH": high_severity,
    }

    # 3. Status distribution
    status_counts = {
        "Pending": pending_reports,
        "In Progress": in_progress_reports,
        "Resolved": resolved_reports,
    }

    # 4. Monthly reports
    monthly_counts: dict[str, int] = defaultdict(int)
    for r in sorted(reports, key=lambda item: item.created_at):
        month_key = r.created_at.strftime("%Y-%m")
        monthly_counts[month_key] += 1

    # 5. Daily damage trends (reports + detections + high severity)
    daily_reports: dict[str, int] = defaultdict(int)
    daily_high: dict[str, int] = defaultdict(int)
    daily_detections: dict[str, int] = defaultdict(int)

    for r in sorted(reports, key=lambda item: item.created_at):
        day_key = r.created_at.strftime("%Y-%m-%d")
        daily_reports[day_key] += 1
        if r.severity == "HIGH":
            daily_high[day_key] += 1
        daily_detections[day_key] += len(r.detections)

    trend_days = sorted(daily_reports.keys())

    recent_reports = [
        {
            "report_id": r.report_id,
            "reporter_name": r.reporter_name,
            "road_name": r.road_name,
            "locality": r.locality,
            "city": r.city,
            "damage_category": r.damage_category,
            "severity": r.severity,
            "status": r.status,
            "detection_count": len(r.detections),
            "created_at": r.created_at.strftime("%Y-%m-%d %H:%M"),
        }
        for r in reports[:10]
    ]

    return {
        "kpis": {
            "total_reports": total_reports,
            "total_detections": total_detections,
            "high_severity": high_severity,
            "pending_reports": pending_reports,
            "in_progress_reports": in_progress_reports,
            "resolved_reports": resolved_reports,
        },
        "charts": {
            "category_distribution": {
                "labels": list(class_counter.keys()),
                "values": list(class_counter.values()),
            },
            "severity_distribution": {
                "labels": list(sev_counts.keys()),
                "values": list(sev_counts.values()),
            },
            "status_distribution": {
                "labels": list(status_counts.keys()),
                "values": list(status_counts.values()),
            },
            "monthly_reports": {
                "labels": list(monthly_counts.keys()),
                "values": list(monthly_counts.values()),
            },
            "damage_trends": {
                "labels": trend_days,
                "reports": [daily_reports[d] for d in trend_days],
                "high_severity": [daily_high[d] for d in trend_days],
                "detections": [daily_detections[d] for d in trend_days],
            },
        },
        "recent_reports": recent_reports,
    }


@admin_bp.route("/dashboard")
def dashboard():
    """Render the real-time SQLite Admin Analytics Dashboard."""
    search_q = request.args.get("q", "").strip()
    severity_filter = request.args.get("severity", "").strip().upper()
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()

    payload = _compute_dashboard_payload(
        search_q=search_q,
        severity_filter=severity_filter,
        start_date=start_date,
        end_date=end_date,
    )
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        model_status=model_status,
        dashboard_data=payload,
        search_q=search_q,
        severity_filter=severity_filter,
        start_date=start_date,
        end_date=end_date,
        valid_severities=VALID_SEVERITIES,
    )


@admin_bp.route("/api/dashboard/stats")
def api_dashboard_stats():
    """Return live SQLite KPIs and Chart.js dataset arrays."""
    search_q = request.args.get("q", "").strip()
    severity_filter = request.args.get("severity", "").strip().upper()
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()

    payload = _compute_dashboard_payload(
        search_q=search_q,
        severity_filter=severity_filter,
        start_date=start_date,
        end_date=end_date,
    )
    return jsonify(payload), 200
