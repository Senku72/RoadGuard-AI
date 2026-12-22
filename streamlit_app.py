"""RoadGuard AI — Streamlit Cloud & Interactive Web App Entrypoint.

Shares the exact same backend modules, YOLOv8 RDD2022 weights (models/best.pt),
SQLite database (instance/roadguard.db), and ReportLab PDF generator as app.py.
"""

from __future__ import annotations

import csv
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

import folium
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

from app import create_app
from config import DAMAGE_CLASSES, VALID_SEVERITIES, VALID_STATUSES
from modules.database import AdminRemark, Detection, Report, db
from modules.detection import inspect_model_status, run_road_damage_detection
from modules.helpers import generate_report_id, parse_optional_float, safe_static_relpath
from modules.report_generator import generate_report_pdf
from modules.severity import ASSESSMENT_DISCLAIMER, SEVERITY_PROFILES, assess_severity

st.set_page_config(
    page_title="RoadGuard AI — Detect. Report. Repair.",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_flask_app():
    """Initialize and cache the Flask application context for shared SQLite access."""
    return create_app()


flask_app = get_flask_app()
STATIC_ROOT = Path(flask_app.config["UPLOAD_FOLDER"]).parent


def _save_uploaded_st_image(uploaded_file) -> dict[str, Any]:
    """Validate and persist a Streamlit UploadedFile cleanly to static/uploads/originals."""
    import uuid
    from datetime import datetime, timezone

    ext = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if ext not in flask_app.config["ALLOWED_EXTENSIONS"]:
        raise ValueError("Unsupported file type. Allowed formats: JPG, JPEG, PNG.")

    uploaded_file.seek(0)
    with Image.open(uploaded_file) as img:
        normalized = ImageOps.exif_transpose(img).convert("RGB")
        width, height = normalized.size
        out_ext = "jpg" if ext in {"jpg", "jpeg"} else "png"
        fmt = "JPEG" if out_ext == "jpg" else "PNG"
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"road_{ts}_{uuid.uuid4().hex[:8]}.{out_ext}"
        dest_path = Path(flask_app.config["ORIGINALS_FOLDER"]) / filename
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        normalized.save(dest_path, format=fmt, quality=94)

    return {
        "filename": filename,
        "abs_path": dest_path,
        "rel_path": f"uploads/originals/{filename}",
        "width": width,
        "height": height,
    }


def main() -> None:
    model_status = inspect_model_status(flask_app.config["MODEL_PATH"])

    with st.sidebar:
        logo_path = STATIC_ROOT / "images" / "logo.svg"
        if logo_path.is_file():
            st.markdown("### 🛣️ ROADGUARD AI")
        else:
            st.markdown("### ROADGUARD AI")
        st.caption("Detect. Report. Repair.")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "AI Damage Detection",
                "Damage Assessment",
                "Submit Report",
                "Admin Dashboard",
                "Interactive Damage Map",
                "Report Management & PDF",
                "RDD2022 Dataset Explorer",
            ],
        )
        st.divider()
        if model_status["configured"]:
            st.success("YOLOv8 RDD2022 Ready")
            st.caption(f"Classes: {', '.join(model_status['loaded_classes'])}")
        else:
            st.warning(f"Model Status: {model_status['status']}")
            st.caption(model_status["message"])

    if page == "Overview":
        _render_overview(model_status)
    elif page == "AI Damage Detection":
        _render_detection(model_status)
    elif page == "Damage Assessment":
        _render_assessment()
    elif page == "Submit Report":
        _render_submit_report(model_status)
    elif page == "Admin Dashboard":
        _render_dashboard()
    elif page == "Interactive Damage Map":
        _render_map()
    elif page == "Report Management & PDF":
        _render_reports()
    elif page == "RDD2022 Dataset Explorer":
        _render_dataset_explorer()


def _render_overview(model_status: dict[str, Any]) -> None:
    st.title("Making Roads Safer with Artificial Intelligence")
    st.write(
        "RoadGuard AI detects potholes and pavement cracks from road imagery using YOLOv8 "
        "fine-tuned on RDD2022, computes explainable repair severity, maps verified GPS coordinates, "
        "and generates ReportLab PDF briefs."
    )

    hero_img = STATIC_ROOT / "images" / "hero-road.jpg"
    if hero_img.is_file():
        st.image(str(hero_img), use_container_width=True)

    with flask_app.app_context():
        total_reports = Report.query.count()
        total_detections = Detection.query.count()
        resolved_reports = Report.query.filter_by(status="Resolved").count()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("AI Model Status", "Ready" if model_status["configured"] else "Not Configured")
    c2.metric("Logged Reports", total_reports)
    c3.metric("Saved Detections", total_detections)
    c4.metric("Resolved Reports", resolved_reports)

    st.subheader("Supported RDD2022 Damage Classes")
    cols = st.columns(4)
    for idx, (code, meta) in enumerate(DAMAGE_CLASSES.items()):
        with cols[idx]:
            st.info(f"**{code} — {meta['name']}**\n\n{meta['description']}")


def _render_detection(model_status: dict[str, Any]) -> None:
    st.header("AI Road Damage Detection")
    if not model_status["configured"]:
        st.error(model_status["message"])
        return

    uploaded = st.file_uploader("Upload Road Surface Photograph (JPG / PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        st.image(uploaded, caption="Uploaded Road Image Preview", width=420)
        if st.button("Run AI Detection", type="primary"):
            with st.spinner("Running YOLOv8 RDD2022 inference..."):
                saved = _save_uploaded_st_image(uploaded)
                res = run_road_damage_detection(
                    image_path=saved["abs_path"],
                    image_rel_path=saved["rel_path"],
                    image_width=saved["width"],
                    image_height=saved["height"],
                    model_path=flask_app.config["MODEL_PATH"],
                    annotated_dir=flask_app.config["ANNOTATED_FOLDER"],
                    conf_threshold=flask_app.config["DETECTION_CONF_THRESHOLD"],
                    iou_threshold=flask_app.config["DETECTION_IOU_THRESHOLD"],
                )
            if res.get("success"):
                st.session_state["last_st_detection"] = res
            else:
                st.error(res.get("error", "Detection failed."))

    last_res = st.session_state.get("last_st_detection")
    if last_res:
        assess = last_res["assessment"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detections", last_res["total_detections"])
        m2.metric("Inference Time", f"{last_res['processing_time_ms']} ms")
        mean_pct = f"{assess['mean_confidence'] * 100:.1f}%" if last_res["detections"] else "0.0%"
        m3.metric("Mean Confidence", mean_pct)
        m4.metric("Severity", assess["severity"])

        col_a, col_b = st.columns(2)
        orig_abs = safe_static_relpath(last_res["original_image_path"], STATIC_ROOT)
        ann_abs = safe_static_relpath(last_res["annotated_image_path"], STATIC_ROOT)
        if orig_abs and orig_abs.is_file():
            col_a.image(str(orig_abs), caption="Original Image", use_container_width=True)
        if ann_abs and ann_abs.is_file():
            col_b.image(str(ann_abs), caption="AI Annotated Image", use_container_width=True)
            col_b.download_button(
                "Download Annotated Image",
                data=ann_abs.read_bytes(),
                file_name=last_res["annotated_filename"],
                mime="image/jpeg",
            )

        if last_res["detections"]:
            st.subheader("Detected Bounding Boxes")
            st.dataframe(
                [
                    {
                        "Class": d["class_label"],
                        "Confidence (%)": d["confidence_pct"],
                        "Bounding Box [x1, y1, x2, y2]": str(d["bbox"]),
                    }
                    for d in last_res["detections"]
                ],
                use_container_width=True,
            )


def _render_assessment() -> None:
    st.header("Explainable Damage Assessment")
    last_res = st.session_state.get("last_st_detection")
    if not last_res:
        st.info("Run AI Damage Detection first to inspect detailed severity metrics.")
        return

    info = last_res["assessment"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Damage Category", info["primary_category"])
    c2.metric("Detections", last_res["total_detections"])
    c3.metric("Heuristic Score", f"{info['severity_score']} / 100")
    c4.metric("Severity Level", info["severity"])

    st.subheader(f"Repair Priority: {info['repair_priority']}")
    st.write(info["suggested_action"])
    for factor in info["explanation_factors"]:
        st.markdown(f"- {factor}")
    st.warning(info["disclaimer"])


def _render_submit_report(model_status: dict[str, Any]) -> None:
    st.header("Submit Road Damage Report")
    last_res = st.session_state.get("last_st_detection")
    attach_ai = False
    if last_res:
        attach_ai = st.checkbox(
            f"Attach latest AI detection ({last_res['assessment']['primary_category']}, {last_res['total_detections']} detections)",
            value=True,
        )

    with st.form("submit_report_form"):
        c1, c2 = st.columns(2)
        reporter_name = c1.text_input("Reporter Name *")
        road_name = c2.text_input("Road Name *")
        c3, c4, c5 = st.columns(3)
        locality = c3.text_input("Locality *")
        city = c4.text_input("City *", value="Ahmedabad")
        state = c5.text_input("State *", value="Gujarat")
        c6, c7 = st.columns(2)
        lat_raw = c6.text_input("Latitude (Optional)", placeholder="e.g., 23.0225")
        lng_raw = c7.text_input("Longitude (Optional)", placeholder="e.g., 72.5714")
        description = st.text_area("Damage Description")
        uploaded = st.file_uploader("Upload Road Photograph (optional if AI run attached)", type=["jpg", "jpeg", "png"])
        manual_cat = st.selectbox("Fallback Damage Category", ["Auto / Unassessed"] + [m["label"] for m in DAMAGE_CLASSES.values()])
        manual_sev = st.selectbox("Fallback Severity", list(VALID_SEVERITIES), index=1)
        submitted = st.form_submit_button("Submit Damage Report", type="primary")

    if submitted:
        if not all([reporter_name.strip(), road_name.strip(), locality.strip(), city.strip(), state.strip()]):
            st.error("All required text fields must be filled.")
            return

        lat_val, lat_err = parse_optional_float(lat_raw, -90.0, 90.0, "Latitude")
        lng_val, lng_err = parse_optional_float(lng_raw, -180.0, 180.0, "Longitude")
        if lat_err or lng_err or ((lat_val is None) != (lng_val is None)):
            st.error(lat_err or lng_err or "Provide both latitude and longitude together, or leave both blank.")
            return

        if uploaded is None and not attach_ai:
            st.error("Please upload a road photograph or attach an AI detection run.")
            return

        image_rel, ann_rel = None, None
        dets_to_save, conf_score = [], None
        category, severity = manual_cat, manual_sev

        if uploaded is not None:
            saved = _save_uploaded_st_image(uploaded)
            image_rel = saved["rel_path"]
            if model_status["configured"]:
                ai_res = run_road_damage_detection(
                    image_path=saved["abs_path"],
                    image_rel_path=saved["rel_path"],
                    image_width=saved["width"],
                    image_height=saved["height"],
                    model_path=flask_app.config["MODEL_PATH"],
                    annotated_dir=flask_app.config["ANNOTATED_FOLDER"],
                    conf_threshold=flask_app.config["DETECTION_CONF_THRESHOLD"],
                    iou_threshold=flask_app.config["DETECTION_IOU_THRESHOLD"],
                )
                if ai_res.get("success"):
                    ann_rel = ai_res["annotated_image_path"]
                    dets_to_save = ai_res["detections"]
                    category = ai_res["assessment"]["primary_category"]
                    severity = ai_res["assessment"]["severity"]
                    conf_score = ai_res["assessment"]["mean_confidence"] if dets_to_save else None
        elif attach_ai and last_res:
            image_rel = last_res.get("original_image_path")
            ann_rel = last_res.get("annotated_image_path")
            dets_to_save = last_res.get("detections", [])
            category = last_res["assessment"]["primary_category"]
            severity = last_res["assessment"]["severity"]
            conf_score = last_res["assessment"]["mean_confidence"] if dets_to_save else None

        with flask_app.app_context():
            rep_id = generate_report_id()
            report = Report(
                report_id=rep_id,
                reporter_name=reporter_name.strip(),
                road_name=road_name.strip(),
                locality=locality.strip(),
                city=city.strip(),
                state=state.strip(),
                latitude=lat_val,
                longitude=lng_val,
                description=description.strip() or None,
                damage_category=category,
                severity=severity,
                status="Pending",
                image_path=image_rel,
                annotated_image_path=ann_rel,
                confidence_score=conf_score,
            )
            db.session.add(report)
            db.session.flush()
            for d in dets_to_save:
                db.session.add(
                    Detection(
                        report_id=rep_id,
                        damage_class=d["class_label"],
                        confidence=float(d["confidence"]),
                        bounding_box=json.dumps(d["bbox"]),
                    )
                )
            db.session.commit()
        st.success(f"Report submitted successfully! Tracking ID: **{rep_id}**")


def _render_dashboard() -> None:
    st.header("Admin Analytics Dashboard")
    with flask_app.app_context():
        reports = Report.query.order_by(Report.created_at.desc()).all()
        detections = Detection.query.all()

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Total Reports", len(reports))
        k2.metric("Detections", len(detections))
        k3.metric("High Severity", sum(1 for r in reports if r.severity == "HIGH"))
        k4.metric("Pending", sum(1 for r in reports if r.status == "Pending"))
        k5.metric("In Progress", sum(1 for r in reports if r.status == "In Progress"))
        k6.metric("Resolved", sum(1 for r in reports if r.status == "Resolved"))

        sev_counts = Counter(r.severity for r in reports)
        status_counts = Counter(r.status for r in reports)
        cat_counts = Counter(d.damage_class for d in detections)
        for r in reports:
            if not r.detections:
                cat_counts[r.damage_category] += 1

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Damage Category Distribution")
            if cat_counts:
                st.bar_chart(dict(cat_counts))
            else:
                st.info("No category records yet.")
        with col2:
            st.subheader("Severity & Status Breakdown")
            if sev_counts:
                st.bar_chart({"Severity": dict(sev_counts), "Status": dict(status_counts)})
            else:
                st.info("No report records yet.")

        st.subheader("Recent Reports (SQLite)")
        if reports:
            st.dataframe(
                [
                    {
                        "Report ID": r.report_id,
                        "Road": r.road_name,
                        "Locality": f"{r.locality}, {r.city}",
                        "Category": r.damage_category,
                        "Severity": r.severity,
                        "Status": r.status,
                        "Created": r.created_at.strftime("%Y-%m-%d %H:%M"),
                    }
                    for r in reports[:15]
                ],
                use_container_width=True,
            )


def _render_map() -> None:
    st.header("Interactive Damage Map (Ahmedabad, Gujarat)")
    center_lat = flask_app.config["MAP_DEFAULT_LAT"]
    center_lng = flask_app.config["MAP_DEFAULT_LNG"]
    zoom = flask_app.config["MAP_DEFAULT_ZOOM"]

    with flask_app.app_context():
        all_reports = Report.query.all()
        mapped = [r for r in all_reports if r.has_valid_coordinates]

    st.caption(f"Plotted {len(mapped)} / {len(all_reports)} reports with verified GPS coordinates.")

    fmap = folium.Map(location=[center_lat, center_lng], zoom_start=zoom, tiles="OpenStreetMap")
    color_map = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}
    for r in mapped:
        popup = (
            f"<b>{html.escape(r.report_id)}</b><br>"
            f"Road: {html.escape(r.road_name)}<br>"
            f"Category: {html.escape(r.damage_category)}<br>"
            f"Severity: {html.escape(r.severity)}<br>"
            f"Status: {html.escape(r.status)}"
        )
        folium.Marker(
            [r.latitude, r.longitude],
            popup=folium.Popup(popup, max_width=260),
            icon=folium.Icon(color=color_map.get(r.severity, "blue")),
        ).add_to(fmap)

    components.html(fmap._repr_html_(), height=520)


def _render_reports() -> None:
    st.header("Report Management & PDF Generation")
    with flask_app.app_context():
        reports = Report.query.order_by(Report.created_at.desc()).all()
        if not reports:
            st.info("No reports stored in SQLite yet.")
            return

        selected_id = st.selectbox("Select Report ID", [r.report_id for r in reports])
        rep = Report.query.filter_by(report_id=selected_id).first()
        if not rep:
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Severity", rep.severity)
        c2.metric("Status", rep.status)
        c3.metric("Category", rep.damage_category)
        c4.metric("Detections", len(rep.detections))

        st.write(f"**Reporter:** {rep.reporter_name} | **Location:** {rep.road_name}, {rep.locality}, {rep.city}, {rep.state}")
        if rep.description:
            st.write(f"**Description:** {rep.description}")

        img_rel = rep.annotated_image_path or rep.image_path
        img_abs = safe_static_relpath(img_rel, STATIC_ROOT)
        if img_abs and img_abs.is_file():
            st.image(str(img_abs), caption="Road Inspection Photograph", width=440)

        col_u, col_p = st.columns(2)
        with col_u:
            new_status = st.selectbox("Update Status", list(VALID_STATUSES), index=list(VALID_STATUSES).index(rep.status) if rep.status in VALID_STATUSES else 0)
            remark_txt = st.text_input("Administrative Remark")
            if st.button("Save Status Update"):
                rep.status = new_status
                if remark_txt.strip():
                    db.session.add(AdminRemark(report_id=rep.report_id, remark=remark_txt.strip()))
                db.session.commit()
                st.success(f"Updated {rep.report_id} to {new_status}")
                st.rerun()

        with col_p:
            pdf_path = generate_report_pdf(
                rep,
                flask_app.config["GENERATED_REPORTS_FOLDER"],
                STATIC_ROOT,
            )
            st.download_button(
                "Download ReportLab PDF Brief",
                data=pdf_path.read_bytes(),
                file_name=pdf_path.name,
                mime="application/pdf",
                type="primary",
            )


def _render_dataset_explorer() -> None:
    st.header("Curated RDD2022 Road Damage Dataset")
    csv_path = Path(flask_app.config["DATASET_DIR"]) / "roadguard_rdd2022_dataset.csv"
    if not csv_path.is_file():
        st.warning("Dataset CSV not found in dataset/roadguard_rdd2022_dataset.csv.")
        return

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Annotated Boxes", len(rows))
    c2.metric("Distinct Road Images", len({r["image_filename"] for r in rows}))
    c3.metric("Classes", "D00, D10, D20, D40")

    st.dataframe(rows, use_container_width=True)
    st.download_button(
        "Download Dataset CSV",
        data=csv_path.read_bytes(),
        file_name=csv_path.name,
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
