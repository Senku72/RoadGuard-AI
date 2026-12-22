"""End-to-end tests for RoadGuard AI (Flask routes, SQLite, YOLO pipeline, PDF, Map, Training)."""

from __future__ import annotations

import io
import os
import re
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from config import Config
from modules.database import AdminRemark, Detection, Report, db
from modules.detection import _normalize_class_code, inspect_model_status
from modules.severity import assess_severity
from scripts.prepare_dataset import prepare_dataset
from scripts.train_model import train_model


def _make_sample_road_image_bytes(width: int = 320, height: int = 240) -> bytes:
    """Create a real in-memory JPEG image resembling dark asphalt with a crack/pothole patch."""
    img = Image.new("RGB", (width, height), color=(48, 52, 60))
    draw = ImageDraw.Draw(img)
    draw.ellipse([110, 90, 200, 160], fill=(22, 24, 28), outline=(90, 95, 105), width=2)
    draw.line([(40, 20), (140, 220)], fill=(18, 20, 24), width=4)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _extract_csrf(html_text: str) -> str:
    match = re.search(r'name="csrf-token"\s+content="([^"]+)"', html_text)
    if not match:
        match = re.search(r'name="csrf_token"\s+value="([^"]+)"', html_text)
    assert match, "CSRF token not found in HTML response"
    return match.group(1)


@pytest.fixture()
def app_ctx(tmp_path):
    """Create an isolated Flask app + SQLite DB + storage directories for testing."""

    class TestConfig(Config):
        TESTING = True
        INSTANCE_DIR = tmp_path / "instance"
        SQLALCHEMY_DATABASE_URI = f"sqlite:///{(tmp_path / 'instance' / 'test_roadguard.db').as_posix()}"
        UPLOAD_FOLDER = tmp_path / "static" / "uploads"
        ORIGINALS_FOLDER = tmp_path / "static" / "uploads" / "originals"
        ANNOTATED_FOLDER = tmp_path / "static" / "uploads" / "annotated"
        SESSIONS_FOLDER = tmp_path / "instance" / "sessions"
        GENERATED_REPORTS_FOLDER = tmp_path / "generated_reports"
        DATASET_DIR = tmp_path / "dataset"
        MODELS_DIR = tmp_path / "models"
        MODEL_PATH = tmp_path / "models" / "best.pt"

    app = create_app(TestConfig)
    yield app


@pytest.fixture()
def client(app_ctx):
    return app_ctx.test_client()


def test_all_pages_render_cleanly(client):
    """Verify all main GET routes return HTTP 200 without errors."""
    routes = [
        "/",
        "/detection",
        "/assessment",
        "/submit-report",
        "/dashboard",
        "/map",
        "/reports",
    ]
    for path in routes:
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} returned {resp.status_code}"


def test_model_not_configured_never_fabricates_predictions(client):
    """When models/best.pt is absent, /detection shows unconfigured state and /api/detect returns 503."""
    page_resp = client.get("/detection")
    assert b"model-not-configured" in page_resp.data
    csrf_token = _extract_csrf(page_resp.data.decode("utf-8"))

    img_bytes = _make_sample_road_image_bytes()
    api_resp = client.post(
        "/api/detect",
        headers={"X-CSRFToken": csrf_token},
        data={"image": (io.BytesIO(img_bytes), "road_sample.jpg")},
        content_type="multipart/form-data",
    )
    assert api_resp.status_code == 503
    payload = api_resp.get_json()
    assert payload["success"] is False
    assert payload["status"] == "model-not-configured"


def test_generic_coco_model_rejected(tmp_path):
    """Verify generic 80-class COCO-style weights are rejected as non-RDD2022 weights."""
    from ultralytics import YOLO

    # Build a small fresh YOLO architecture with 80 classes (COCO default) without needing network
    model = YOLO("yolov8n.yaml")
    coco_like_path = tmp_path / "coco_fake_best.pt"
    model.save(str(coco_like_path))

    status = inspect_model_status(coco_like_path)
    assert status["configured"] is False
    assert status["status"] == "model-not-configured"

    assert _normalize_class_code("longitudinal_crack", 0) == "D00"
    assert _normalize_class_code("transverse_crack", 1) == "D10"
    assert _normalize_class_code("alligator_crack", 2) == "D20"
    assert _normalize_class_code("pothole", 3) == "D40"


def test_severity_heuristic_levels_and_disclaimer():
    """Verify explainable heuristic produces LOW/MEDIUM/HIGH + non-certification disclaimer."""
    low_res = assess_severity(
        [{"class_code": "D00", "confidence": 0.72, "bbox": [10, 10, 40, 60]}],
        640,
        640,
    )
    assert low_res["severity"] == "LOW"
    assert "ordinary photographs" in low_res["disclaimer"].lower()

    high_res = assess_severity(
        [
            {"class_code": "D40", "confidence": 0.91, "bbox": [40, 40, 300, 300]},
            {"class_code": "D40", "confidence": 0.85, "bbox": [310, 80, 520, 290]},
        ],
        640,
        640,
    )
    assert high_res["severity"] == "HIGH"
    assert high_res["repair_priority"].startswith("Urgent")


def test_voc_dataset_preparation_and_yolo_training_and_inference(app_ctx, tmp_path):
    """Full ML lifecycle test: VOC XML -> YOLO -> dataset.yaml -> YOLOv8 train -> Flask /api/detect -> annotated image."""
    raw_india_imgs = tmp_path / "raw" / "India" / "train" / "images"
    raw_india_xmls = tmp_path / "raw" / "India" / "train" / "annotations" / "xmls"
    raw_india_imgs.mkdir(parents=True)
    raw_india_xmls.mkdir(parents=True)

    # Create 6 tiny valid VOC samples spanning D00, D10, D20, D40
    classes = ["D00", "D10", "D20", "D40", "D40", "D00"]
    for idx, cls_name in enumerate(classes):
        stem = f"India_{idx:04d}"
        img_file = raw_india_imgs / f"{stem}.jpg"
        img_file.write_bytes(_make_sample_road_image_bytes(320, 240))
        xml_content = f"""<annotation>
  <folder>India</folder>
  <filename>{stem}.jpg</filename>
  <size><width>320</width><height>240</height><depth>3</depth></size>
  <object>
    <name>{cls_name}</name>
    <bndbox><xmin>80</xmin><ymin>60</ymin><xmax>210</xmax><ymax>170</ymax></bndbox>
  </object>
  <object>
    <name>Repair</name>
    <bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox>
  </object>
</annotation>"""
        (raw_india_xmls / f"{stem}.xml").write_text(xml_content, encoding="utf-8")

    prepared_dir = tmp_path / "prepared_yolo"
    summary = prepare_dataset(
        raw_dir=tmp_path / "raw",
        output_dir=prepared_dir,
        val_split=0.2,
        seed=42,
    )
    assert summary["total_valid_samples"] == 6
    assert summary["ignored_non_target_objects"] == 6
    assert (prepared_dir / "dataset.yaml").is_file()
    assert summary["validation"]["train"]["invalid_labels"] == 0
    assert summary["validation"]["val"]["invalid_labels"] == 0

    # Train 1 epoch of a lightweight 4-class YOLOv8n model on the prepared dataset
    from ultralytics import YOLO
    import yaml

    # Create a custom 4-class YOLOv8n YAML configuration so no external download is needed
    custom_yaml_cfg = {
        "nc": 4,
        "scales": {"n": [0.33, 0.25, 1024]},
        "backbone": [
            [-1, 1, "Conv", [64, 3, 2]],
            [-1, 1, "Conv", [128, 3, 2]],
            [-1, 3, "C2f", [128, True]],
            [-1, 1, "Conv", [256, 3, 2]],
            [-1, 6, "C2f", [256, True]],
            [-1, 1, "Conv", [512, 3, 2]],
            [-1, 6, "C2f", [512, True]],
            [-1, 1, "Conv", [1024, 3, 2]],
            [-1, 3, "C2f", [1024, True]],
            [-1, 1, "SPPF", [1024, 5]],
        ],
        "head": [
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 6], 1, "Concat", [1]],
            [-1, 3, "C2f", [512]],
            [-1, 1, "nn.Upsample", [None, 2, "nearest"]],
            [[-1, 4], 1, "Concat", [1]],
            [-1, 3, "C2f", [256]],
            [-1, 1, "Conv", [256, 3, 2]],
            [[-1, 12], 1, "Concat", [1]],
            [-1, 3, "C2f", [512]],
            [-1, 1, "Conv", [512, 3, 2]],
            [[-1, 9], 1, "Concat", [1]],
            [-1, 3, "C2f", [1024]],
            [[15, 18, 21], 1, "Detect", ["nc"]],
        ],
    }
    # Train using scripts/train_model.py directly on the prepared dataset
    arch_yaml = tmp_path / "yolov8n_rdd4.yaml"
    arch_yaml.write_text(yaml.safe_dump(custom_yaml_cfg), encoding="utf-8")

    dest_model = app_ctx.config["MODEL_PATH"]
    train_summary = train_model(
        data_yaml=prepared_dir / "dataset.yaml",
        weights=str(arch_yaml),
        epochs=1,
        batch=2,
        imgsz=160,
        device="cpu",
        output_best_path=dest_model,
        project_dir=tmp_path / "runs",
        run_name="test_rdd",
        workers=0,
    )
    assert dest_model.is_file()
    assert (dest_model.parent / "training_metrics.json").is_file()
    assert train_summary["dataset"]["train_count"] >= 1

    status = inspect_model_status(dest_model)
    assert status["configured"] is True
    assert status["loaded_classes"] == ["D00", "D10", "D20", "D40"]

    # Use very low threshold in test config so untrained 1-epoch random weights emit boxes to test full box/annotation/UI flow
    app_ctx.config["DETECTION_CONF_THRESHOLD"] = 0.0001
    client = app_ctx.test_client()
    page = client.get("/detection")
    assert b"Model Ready" in page.data
    csrf_token = _extract_csrf(page.data.decode("utf-8"))

    # Invalid file upload rejected cleanly
    bad_resp = client.post(
        "/api/detect",
        headers={"X-CSRFToken": csrf_token},
        data={"image": (io.BytesIO(b"not-an-image"), "bad.jpg")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400

    detect_resp = client.post(
        "/api/detect",
        headers={"X-CSRFToken": csrf_token},
        data={"image": (io.BytesIO(_make_sample_road_image_bytes(320, 240)), "test_road.jpg")},
        content_type="multipart/form-data",
    )
    assert detect_resp.status_code == 200
    detect_json = detect_resp.get_json()
    assert detect_json["success"] is True
    assert detect_json["processing_time_ms"] >= 0
    assert detect_json["annotated_image_path"].startswith("uploads/annotated/")
    assert (app_ctx.config["ANNOTATED_FOLDER"] / detect_json["annotated_filename"]).is_file()

    run_id = detect_json["run_id"]
    assess_resp = client.get(f"/assessment/{run_id}")
    assert assess_resp.status_code == 200
    assert b"Methodology Scope Notice" in assess_resp.data

    dl_resp = client.get(f"/detection/download/{run_id}")
    assert dl_resp.status_code == 200
    assert dl_resp.mimetype == "image/jpeg"

    # Attach AI run directly into Submit Damage Report flow
    submit_page = client.get(f"/submit-report?run_id={run_id}")
    submit_csrf = _extract_csrf(submit_page.data.decode("utf-8"))
    attach_resp = client.post(
        "/submit-report",
        data={
            "csrf_token": submit_csrf,
            "run_id": run_id,
            "reporter_name": "AI Flow Tester",
            "road_name": "132 Feet Ring Road",
            "locality": "Satellite",
            "city": "Ahmedabad",
            "state": "Gujarat",
            "latitude": "23.0258",
            "longitude": "72.5290",
            "description": "Submitted via attached AI detection run.",
        },
        follow_redirects=True,
    )
    assert attach_resp.status_code == 200
    assert b"Damage Report Registered Successfully" in attach_resp.data


def test_validation_and_search_filters(client):
    """Verify partial coordinate error handling and report search/filter routes."""
    form_page = client.get("/submit-report")
    csrf_token = _extract_csrf(form_page.data.decode("utf-8"))

    # Providing latitude without longitude must return 400 validation error
    bad_coord_resp = client.post(
        "/submit-report",
        data={
            "csrf_token": csrf_token,
            "reporter_name": "Validator",
            "road_name": "Test Road",
            "locality": "Paldi",
            "city": "Ahmedabad",
            "state": "Gujarat",
            "latitude": "23.01",
            "longitude": "",
            "image": (io.BytesIO(_make_sample_road_image_bytes()), "road.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert bad_coord_resp.status_code == 400
    assert b"Provide both latitude and longitude together" in bad_coord_resp.data

    # Filter endpoints respond cleanly
    assert client.get("/reports?q=RG-&severity=HIGH&status=Pending").status_code == 200
    assert client.get("/api/dashboard/stats?severity=HIGH&start_date=2026-01-01&end_date=2026-12-31").status_code == 200


def test_report_submission_dashboard_map_status_and_pdf(app_ctx, client):
    """Test report submission, SQLite storage, dashboard KPIs, map API, status updates, and PDF export."""
    form_page = client.get("/submit-report")
    csrf_token = _extract_csrf(form_page.data.decode("utf-8"))

    # Submit a report with valid Ahmedabad coordinates
    resp = client.post(
        "/submit-report",
        data={
            "csrf_token": csrf_token,
            "reporter_name": "Test Inspector",
            "road_name": "CG Road",
            "locality": "Navrangpura",
            "city": "Ahmedabad",
            "state": "Gujarat",
            "latitude": "23.0300",
            "longitude": "72.5600",
            "description": "Severe pothole near junction",
            "manual_category": "D40 - Pothole",
            "manual_severity": "HIGH",
            "image": (io.BytesIO(_make_sample_road_image_bytes()), "cg_road.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"Damage Report Registered Successfully" in resp.data

    with app_ctx.app_context():
        report = Report.query.first()
        assert report is not None
        assert report.severity == "HIGH"
        assert report.status == "Pending"
        assert report.has_valid_coordinates is True
        report_id = report.report_id

        # Also add a detection row and a report without coordinates to ensure map omits unlocated ones
        db.session.add(
            Detection(
                report_id=report_id,
                damage_class="D40 - Pothole",
                confidence=0.89,
                bounding_box="[45, 50, 180, 160]",
            )
        )
        db.session.add(
            Report(
                report_id="RG-TEST-NOCOORDS",
                reporter_name="Citizen Two",
                road_name="Ashram Road",
                locality="Usmanpura",
                city="Ahmedabad",
                state="Gujarat",
                latitude=None,
                longitude=None,
                damage_category="D00 - Longitudinal Crack",
                severity="LOW",
                status="Resolved",
            )
        )
        db.session.commit()

    # Dashboard API checks real SQLite counts
    dash_resp = client.get("/api/dashboard/stats")
    assert dash_resp.status_code == 200
    dash_data = dash_resp.get_json()
    assert dash_data["kpis"]["total_reports"] == 2
    assert dash_data["kpis"]["total_detections"] == 1
    assert dash_data["kpis"]["high_severity"] == 1
    assert dash_data["kpis"]["pending_reports"] == 1
    assert dash_data["kpis"]["resolved_reports"] == 1

    # Map API only emits reports with valid coordinates (never inventing missing coords)
    map_resp = client.get("/api/map/reports")
    assert map_resp.status_code == 200
    map_data = map_resp.get_json()
    assert map_data["total_reports"] == 2
    assert map_data["mapped_reports"] == 1
    assert map_data["reports"][0]["report_id"] == report_id

    # Folium HTML export
    folium_resp = client.get("/map/folium-export")
    assert folium_resp.status_code == 200
    assert b"leaflet" in folium_resp.data.lower()

    # Admin status update + remark
    detail_resp = client.get(f"/reports/{report_id}")
    assert detail_resp.status_code == 200
    detail_csrf = _extract_csrf(detail_resp.data.decode("utf-8"))

    upd_resp = client.post(
        f"/reports/{report_id}/update",
        data={
            "csrf_token": detail_csrf,
            "status": "In Progress",
            "remark": "Hot-mix asphalt crew scheduled for tonight.",
        },
        follow_redirects=True,
    )
    assert upd_resp.status_code == 200
    assert b"Hot-mix asphalt crew scheduled for tonight." in upd_resp.data

    with app_ctx.app_context():
        refreshed = Report.query.filter_by(report_id=report_id).first()
        assert refreshed.status == "In Progress"
        assert len(refreshed.remarks) == 1

    # PDF generation download
    pdf_resp = client.get(f"/reports/{report_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF-")
