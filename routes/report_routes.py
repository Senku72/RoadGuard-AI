"""Report submission, management, remarks, and PDF download routes."""

from __future__ import annotations

import json
from pathlib import Path

from flask import (
    Blueprint,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from sqlalchemy import or_

from config import DAMAGE_CLASSES, VALID_SEVERITIES, VALID_STATUSES
from modules.database import AdminRemark, Detection, Report, db
from modules.detection import inspect_model_status, run_road_damage_detection
from modules.helpers import (
    generate_report_id,
    list_recent_sessions,
    load_detection_session,
    parse_optional_float,
)
from modules.image_processing import ImageValidationError, validate_and_save_upload
from modules.report_generator import generate_report_pdf
from modules.severity import ASSESSMENT_DISCLAIMER, SEVERITY_PROFILES

report_bp = Blueprint("reports", __name__)


@report_bp.route("/submit-report", methods=["GET", "POST"])
def submit_report():
    """Handle road damage report creation with optional attached AI detection results."""
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])
    recent_runs = list_recent_sessions(current_app.config["SESSIONS_FOLDER"], limit=5)

    if request.method == "GET":
        run_id = request.args.get("run_id") or session.get("last_run_id")
        attached_run = (
            load_detection_session(current_app.config["SESSIONS_FOLDER"], run_id)
            if run_id
            else None
        )
        submitted_id = request.args.get("submitted", "").strip()
        submitted_report = (
            Report.query.filter_by(report_id=submitted_id).first()
            if submitted_id
            else None
        )
        prefill_lat = request.args.get("lat", "").strip()
        prefill_lng = request.args.get("lng", "").strip()
        return render_template(
            "submit_report.html",
            active_page="submit_report",
            model_status=model_status,
            attached_run=attached_run,
            recent_runs=recent_runs,
            damage_classes=DAMAGE_CLASSES,
            valid_severities=VALID_SEVERITIES,
            prefill_lat=prefill_lat,
            prefill_lng=prefill_lng,
            form_data={},
            submitted_report=submitted_report,
        )

    # POST submission
    form_data = {
        "reporter_name": request.form.get("reporter_name", "").strip(),
        "road_name": request.form.get("road_name", "").strip(),
        "locality": request.form.get("locality", "").strip(),
        "city": request.form.get("city", "").strip(),
        "state": request.form.get("state", "").strip(),
        "description": request.form.get("description", "").strip(),
        "latitude": request.form.get("latitude", "").strip(),
        "longitude": request.form.get("longitude", "").strip(),
        "manual_category": request.form.get("manual_category", "").strip(),
        "manual_severity": request.form.get("manual_severity", "MEDIUM").strip().upper(),
        "run_id": request.form.get("run_id", "").strip(),
    }

    errors: list[str] = []
    required_fields = [
        ("reporter_name", "Reporter name"),
        ("road_name", "Road name"),
        ("locality", "Locality"),
        ("city", "City"),
        ("state", "State"),
    ]
    for key, label in required_fields:
        if not form_data[key]:
            errors.append(f"{label} is required.")

    lat_val, lat_err = parse_optional_float(form_data["latitude"], -90.0, 90.0, "Latitude")
    lng_val, lng_err = parse_optional_float(form_data["longitude"], -180.0, 180.0, "Longitude")
    if lat_err:
        errors.append(lat_err)
    if lng_err:
        errors.append(lng_err)
    if (lat_val is None) != (lng_val is None) and not lat_err and not lng_err:
        errors.append("Provide both latitude and longitude together, or leave both blank.")

    attached_run = (
        load_detection_session(current_app.config["SESSIONS_FOLDER"], form_data["run_id"])
        if form_data["run_id"]
        else None
    )

    uploaded_file = request.files.get("image")
    has_new_upload = bool(uploaded_file and uploaded_file.filename)

    if not has_new_upload and attached_run is None:
        errors.append("Please upload a road damage photograph or attach an AI detection run.")

    if errors:
        for err in errors:
            flash(err, "danger")
        return (
            render_template(
                "submit_report.html",
                active_page="submit_report",
                model_status=model_status,
                attached_run=attached_run,
                recent_runs=recent_runs,
                damage_classes=DAMAGE_CLASSES,
                valid_severities=VALID_SEVERITIES,
                prefill_lat=form_data["latitude"],
                prefill_lng=form_data["longitude"],
                form_data=form_data,
                submitted_report=None,
            ),
            400,
        )

    image_rel_path: str | None = None
    annotated_rel_path: str | None = None
    detections_to_save: list[dict] = []
    damage_category = form_data["manual_category"] or "Unassessed"
    severity = (
        form_data["manual_severity"]
        if form_data["manual_severity"] in VALID_SEVERITIES
        else "MEDIUM"
    )
    mean_confidence: float | None = None

    if has_new_upload:
        try:
            saved = validate_and_save_upload(
                file_storage=uploaded_file,
                originals_dir=current_app.config["ORIGINALS_FOLDER"],
                allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
                min_dim=current_app.config["MIN_IMAGE_DIMENSION"],
                max_dim=current_app.config["MAX_IMAGE_DIMENSION"],
            )
            image_rel_path = saved["rel_path"]
        except ImageValidationError as exc:
            flash(str(exc), "danger")
            return (
                render_template(
                    "submit_report.html",
                    active_page="submit_report",
                    model_status=model_status,
                    attached_run=attached_run,
                    recent_runs=recent_runs,
                    damage_classes=DAMAGE_CLASSES,
                    valid_severities=VALID_SEVERITIES,
                    prefill_lat=form_data["latitude"],
                    prefill_lng=form_data["longitude"],
                    form_data=form_data,
                    submitted_report=None,
                ),
                400,
            )

        if model_status["configured"]:
            ai_res = run_road_damage_detection(
                image_path=saved["abs_path"],
                image_rel_path=saved["rel_path"],
                image_width=saved["width"],
                image_height=saved["height"],
                model_path=current_app.config["MODEL_PATH"],
                annotated_dir=current_app.config["ANNOTATED_FOLDER"],
                conf_threshold=current_app.config["DETECTION_CONF_THRESHOLD"],
                iou_threshold=current_app.config["DETECTION_IOU_THRESHOLD"],
            )
            if ai_res.get("success"):
                annotated_rel_path = ai_res["annotated_image_path"]
                detections_to_save = ai_res["detections"]
                assessment = ai_res["assessment"]
                damage_category = assessment["primary_category"]
                severity = assessment["severity"]
                mean_confidence = (
                    assessment["mean_confidence"] if detections_to_save else None
                )
    elif attached_run is not None:
        image_rel_path = attached_run.get("original_image_path")
        annotated_rel_path = attached_run.get("annotated_image_path")
        detections_to_save = attached_run.get("detections", [])
        assessment = attached_run.get("assessment", {})
        damage_category = assessment.get("primary_category", damage_category)
        severity = assessment.get("severity", severity)
        if detections_to_save:
            mean_confidence = assessment.get("mean_confidence")

    report_id = generate_report_id()
    while Report.query.filter_by(report_id=report_id).first() is not None:
        report_id = generate_report_id()

    try:
        report = Report(
            report_id=report_id,
            reporter_name=form_data["reporter_name"],
            road_name=form_data["road_name"],
            locality=form_data["locality"],
            city=form_data["city"],
            state=form_data["state"],
            latitude=lat_val,
            longitude=lng_val,
            description=form_data["description"] or None,
            damage_category=damage_category,
            severity=severity,
            status="Pending",
            image_path=image_rel_path,
            annotated_image_path=annotated_rel_path,
            confidence_score=mean_confidence,
        )
        db.session.add(report)
        db.session.flush()

        for det in detections_to_save:
            db.session.add(
                Detection(
                    report_id=report.report_id,
                    damage_class=det["class_label"],
                    confidence=float(det["confidence"]),
                    bounding_box=json.dumps(det["bbox"]),
                )
            )

        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        flash(f"Failed to save report in database: {exc}", "danger")
        return (
            render_template(
                "submit_report.html",
                active_page="submit_report",
                model_status=model_status,
                attached_run=attached_run,
                recent_runs=recent_runs,
                damage_classes=DAMAGE_CLASSES,
                valid_severities=VALID_SEVERITIES,
                prefill_lat=form_data["latitude"],
                prefill_lng=form_data["longitude"],
                form_data=form_data,
                submitted_report=None,
            ),
            500,
        )

    session.pop("last_run_id", None)
    flash(f"Road damage report submitted successfully! Tracking ID: {report.report_id}", "success")
    return redirect(url_for("reports.submit_report", submitted=report.report_id))


@report_bp.route("/reports")
def manage_reports():
    """List and filter all submitted road damage reports."""
    search_q = request.args.get("q", "").strip()
    severity_filter = request.args.get("severity", "").strip().upper()
    status_filter = request.args.get("status", "").strip()

    query = Report.query

    if search_q:
        like_expr = f"%{search_q}%"
        query = query.filter(
            or_(
                Report.report_id.ilike(like_expr),
                Report.road_name.ilike(like_expr),
                Report.locality.ilike(like_expr),
                Report.city.ilike(like_expr),
            )
        )
    if severity_filter in VALID_SEVERITIES:
        query = query.filter(Report.severity == severity_filter)
    if status_filter in VALID_STATUSES:
        query = query.filter(Report.status == status_filter)

    reports = query.order_by(Report.created_at.desc()).all()

    return render_template(
        "reports.html",
        active_page="reports",
        reports=reports,
        search_q=search_q,
        severity_filter=severity_filter,
        status_filter=status_filter,
        valid_severities=VALID_SEVERITIES,
        valid_statuses=VALID_STATUSES,
    )


@report_bp.route("/reports/<report_id>")
def report_details(report_id: str):
    """Display full details, images, detections, remarks, and admin controls for a report."""
    report = Report.query.filter_by(report_id=report_id).first_or_404()
    sev_key = (report.severity or "LOW").upper()
    sev_profile = SEVERITY_PROFILES.get(sev_key, SEVERITY_PROFILES["LOW"])

    detected_codes = []
    for det in report.detections:
        code = det.damage_class.split(" ")[0].strip().upper()
        if code in DAMAGE_CLASSES and code not in detected_codes:
            detected_codes.append(code)
    class_recommendations = [
        f"{DAMAGE_CLASSES[c]['label']}: {DAMAGE_CLASSES[c]['maintenance']}"
        for c in detected_codes
    ]
    recommended_action = sev_profile["action"]
    if class_recommendations:
        recommended_action = f"{recommended_action} " + " ".join(class_recommendations)

    return render_template(
        "report_details.html",
        active_page="reports",
        report=report,
        sev_profile=sev_profile,
        recommended_action=recommended_action,
        disclaimer=ASSESSMENT_DISCLAIMER,
        valid_statuses=VALID_STATUSES,
        damage_classes=DAMAGE_CLASSES,
    )


@report_bp.route("/reports/<report_id>/update", methods=["POST"])
def update_report_status(report_id: str):
    """Update report status and optionally attach an administrative remark."""
    report = Report.query.filter_by(report_id=report_id).first_or_404()
    new_status = request.form.get("status", "").strip()
    remark_text = request.form.get("remark", "").strip()

    if new_status not in VALID_STATUSES:
        flash("Invalid status value selected.", "danger")
        return redirect(url_for("reports.report_details", report_id=report_id))

    try:
        report.status = new_status
        if remark_text:
            db.session.add(AdminRemark(report_id=report.report_id, remark=remark_text))
        db.session.commit()
        flash(f"Report {report.report_id} updated to '{new_status}'.", "success")
    except Exception as exc:
        db.session.rollback()
        flash(f"Could not update report status: {exc}", "danger")

    return redirect(url_for("reports.report_details", report_id=report_id))


@report_bp.route("/reports/<report_id>/remark", methods=["POST"])
def add_report_remark(report_id: str):
    """Append an administrative remark to an existing road damage report."""
    report = Report.query.filter_by(report_id=report_id).first_or_404()
    remark_text = request.form.get("remark", "").strip()
    if not remark_text:
        flash("Remark text cannot be empty.", "warning")
        return redirect(url_for("reports.report_details", report_id=report_id))

    try:
        db.session.add(AdminRemark(report_id=report.report_id, remark=remark_text))
        db.session.commit()
        flash("Administrative remark recorded.", "success")
    except Exception as exc:
        db.session.rollback()
        flash(f"Could not save administrative remark: {exc}", "danger")

    return redirect(url_for("reports.report_details", report_id=report_id))


@report_bp.route("/reports/<report_id>/pdf")
def download_report_pdf(report_id: str):
    """Generate and stream the ReportLab PDF damage assessment report."""
    report = Report.query.filter_by(report_id=report_id).first_or_404()
    static_root = Path(current_app.config["UPLOAD_FOLDER"]).parent
    pdf_path = generate_report_pdf(
        report=report,
        output_dir=current_app.config["GENERATED_REPORTS_FOLDER"],
        static_root=static_root,
    )
    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=pdf_path.name,
        mimetype="application/pdf",
    )
