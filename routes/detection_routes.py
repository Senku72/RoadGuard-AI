"""AI road damage detection routes for image upload, YOLO inference, and downloads."""

from __future__ import annotations

from flask import (
    Blueprint,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from config import DAMAGE_CLASSES
from modules.detection import inspect_model_status, run_road_damage_detection
from modules.helpers import (
    load_detection_session,
    safe_static_relpath,
    save_detection_session,
)
from modules.image_processing import ImageValidationError, validate_and_save_upload

detection_bp = Blueprint("detection", __name__)


@detection_bp.route("/detection")
def detection_page():
    """Render the drag-and-drop AI road damage detection workspace."""
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])
    run_id = request.args.get("run_id")
    if request.args.get("new") == "1":
        latest_run = None
    else:
        target_id = run_id or session.get("last_run_id")
        latest_run = (
            load_detection_session(current_app.config["SESSIONS_FOLDER"], target_id)
            if target_id
            else None
        )

    return render_template(
        "detection.html",
        active_page="detection",
        model_status=model_status,
        latest_run=latest_run,
        damage_classes=DAMAGE_CLASSES,
        max_upload_mb=current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024),
    )


@detection_bp.route("/api/detect", methods=["POST"])
def api_detect():
    """Handle road image upload, run trained YOLOv8 inference, and return JSON results."""
    model_status = inspect_model_status(current_app.config["MODEL_PATH"])
    if not model_status["configured"]:
        return (
            jsonify(
                {
                    "success": False,
                    "status": model_status["status"],
                    "error": model_status["message"],
                    "model_status": model_status,
                }
            ),
            503,
        )

    uploaded_file = request.files.get("image")
    try:
        saved = validate_and_save_upload(
            file_storage=uploaded_file,
            originals_dir=current_app.config["ORIGINALS_FOLDER"],
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            min_dim=current_app.config["MIN_IMAGE_DIMENSION"],
            max_dim=current_app.config["MAX_IMAGE_DIMENSION"],
        )
    except ImageValidationError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400

    result = run_road_damage_detection(
        image_path=saved["abs_path"],
        image_rel_path=saved["rel_path"],
        image_width=saved["width"],
        image_height=saved["height"],
        model_path=current_app.config["MODEL_PATH"],
        annotated_dir=current_app.config["ANNOTATED_FOLDER"],
        conf_threshold=current_app.config["DETECTION_CONF_THRESHOLD"],
        iou_threshold=current_app.config["DETECTION_IOU_THRESHOLD"],
    )

    if not result.get("success"):
        status_code = 503 if not result.get("model_status", {}).get("configured") else 500
        return jsonify(result), status_code

    result["original_filename"] = saved["original_filename"]
    run_id = save_detection_session(current_app.config["SESSIONS_FOLDER"], result)
    session["last_run_id"] = run_id

    response_payload = {
        **result,
        "run_id": run_id,
        "original_image_url": url_for("static", filename=result["original_image_path"]),
        "annotated_image_url": url_for("static", filename=result["annotated_image_path"]),
        "download_url": url_for("detection.download_annotated", run_id=run_id),
        "assessment_url": url_for("main.assessment", run_id=run_id),
        "submit_report_url": url_for("reports.submit_report", run_id=run_id),
    }
    return jsonify(response_payload), 200


@detection_bp.route("/detection/download/<run_id>")
def download_annotated(run_id: str):
    """Stream the annotated detection image for a completed detection session."""
    run_data = load_detection_session(current_app.config["SESSIONS_FOLDER"], run_id)
    if not run_data or not run_data.get("annotated_image_path"):
        flash("Annotated image for that detection run could not be found.", "warning")
        return redirect(url_for("detection.detection_page"))

    from pathlib import Path

    static_root = Path(current_app.config["UPLOAD_FOLDER"]).parent
    abs_path = safe_static_relpath(run_data["annotated_image_path"], static_root)
    if not abs_path or not abs_path.is_file():
        flash("Annotated image file is missing from storage.", "warning")
        return redirect(url_for("detection.detection_page"))

    return send_file(
        abs_path,
        as_attachment=True,
        download_name=f"roadguard_annotated_{run_id[:8]}.jpg",
        mimetype="image/jpeg",
    )
