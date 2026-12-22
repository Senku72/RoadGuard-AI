"""Generate the official RoadGuard AI Internship Project Report PDF using ReportLab."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

NAVY_DARK = colors.HexColor("#0B1220")
NAVY_MID = colors.HexColor("#132038")
ELECTRIC_BLUE = colors.HexColor("#0EA5E9")
SLATE_LIGHT = colors.HexColor("#F8FAFC")
SLATE_BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")


def _draw_footer(canvas, doc) -> None:
    canvas.saveState()
    page_w, page_h = A4
    if doc.page > 1:
        canvas.setFillColor(NAVY_DARK)
        canvas.rect(0, page_h - 1.15 * cm, page_w, 1.15 * cm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(
            1.5 * cm,
            page_h - 0.78 * cm,
            "ROADGUARD AI — AI-Powered Road Damage Detection & Reporting System",
        )
    canvas.setStrokeColor(SLATE_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(1.5 * cm, 1.3 * cm, page_w - 1.5 * cm, 1.3 * cm)
    canvas.setFillColor(TEXT_MUTED)
    canvas.setFont("Helvetica", 8)
    canvas.drawString(
        1.5 * cm,
        0.85 * cm,
        "Silver Oak College of Engineering & Technology | CSRBOX - IBM SkillsBuild Internship Project",
    )
    canvas.drawRightString(page_w - 1.5 * cm, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _make_screenshot_block(
    image_path: Path,
    caption: str,
    usable_width: float,
    caption_style: ParagraphStyle,
    max_height_cm: float = 9.0,
) -> Table:
    with PILImage.open(image_path) as pil_img:
        orig_w, orig_h = pil_img.size
    max_w = usable_width - 0.5 * cm
    max_h = max_height_cm * cm
    scale = min(max_w / max(orig_w, 1), max_h / max(orig_h, 1))
    flow_img = Image(str(image_path), width=orig_w * scale, height=orig_h * scale)
    tbl = Table([[flow_img], [Paragraph(caption, caption_style)]], colWidths=[usable_width])
    tbl.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 0), (-1, -1), SLATE_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, SLATE_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def build_project_report(
    output_pdf: Path,
    screenshots: list[tuple[Path, str]],
) -> Path:
    """Create the internship submission project report PDF."""
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.8 * cm,
        title="RoadGuard AI - Project Report",
        author="Gangadiya Sumit Mukeshbhai",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleWhite",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.white,
    )
    subtitle_style = ParagraphStyle(
        "SubtitleCyan",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#BAE6FD"),
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=NAVY_DARK,
        spaceBefore=7,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "BodyDark",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.0,
        leading=12.5,
        textColor=TEXT_DARK,
    )
    label_style = ParagraphStyle(
        "LabelBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=TEXT_MUTED,
    )
    hdr_white = ParagraphStyle(
        "HdrWhite",
        parent=label_style,
        textColor=colors.white,
    )
    caption_style = ParagraphStyle(
        "CaptionCenter",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=TEXT_MUTED,
    )

    usable_w = A4[0] - 3.0 * cm
    story: list[Any] = []

    # Banner
    banner = Table(
        [
            [
                [
                    Paragraph("ROADGUARD AI", title_style),
                    Paragraph(
                        "Detect. Report. Repair. — AI-Powered Road Damage Detection & Reporting System",
                        subtitle_style,
                    ),
                ],
                [
                    Paragraph(
                        "<b>INTERNSHIP PROJECT REPORT</b>",
                        ParagraphStyle("BRight", parent=body_style, textColor=colors.white, alignment=TA_RIGHT),
                    ),
                    Paragraph(
                        f"Generated: {datetime.now(timezone.utc).strftime('%d %b %Y')}",
                        ParagraphStyle("BDate", parent=subtitle_style, alignment=TA_RIGHT),
                    ),
                ],
            ]
        ],
        colWidths=[usable_w * 0.68, usable_w * 0.32],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LINEBELOW", (0, 0), (-1, -1), 3, ELECTRIC_BLUE),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.2 * cm))

    # Student & Training Info (from NOC Request Form)
    story.append(Paragraph("1. Student &amp; Internship Profile", h2_style))
    meta_rows = [
        [
            Paragraph("Student Name", label_style),
            Paragraph("Gangadiya Sumit Mukeshbhai", body_style),
            Paragraph("Enrollment No.", label_style),
            Paragraph("2401031000020", body_style),
        ],
        [
            Paragraph("Institute", label_style),
            Paragraph("Silver Oak College of Engineering &amp; Technology", body_style),
            Paragraph("Branch &amp; Semester", label_style),
            Paragraph("B.Tech (IT) — 6th Semester", body_style),
        ],
        [
            Paragraph("Training Organization", label_style),
            Paragraph("CSRBOX – IBM SkillsBuild (Ahmedabad, Gujarat)", body_style),
            Paragraph("Project Duration", label_style),
            Paragraph("1st Dec 2026 – 26th Dec 2026", body_style),
        ],
        [
            Paragraph("Industry Mentor", label_style),
            Paragraph("Nikunj Sidpara (Sr. Engagement Associate)", body_style),
            Paragraph("Student Email", label_style),
            Paragraph("2401031000020@silveroakuni.ac.in", body_style),
        ],
    ]
    meta_table = Table(
        meta_rows,
        colWidths=[usable_w * 0.19, usable_w * 0.33, usable_w * 0.19, usable_w * 0.29],
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), SLATE_LIGHT),
                ("BACKGROUND", (2, 0), (2, -1), SLATE_LIGHT),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(meta_table)

    # Project Overview
    story.append(Paragraph("2. Project Overview &amp; Objectives", h2_style))
    story.append(
        Paragraph(
            "RoadGuard AI is an end-to-end Smart City web application designed to detect road "
            "surface distress from uploaded images, estimate explainable repair severity, record "
            "geolocated civic complaints, monitor repair lifecycles, and generate formal PDF briefs. "
            "Using Ultralytics YOLOv8 weights fine-tuned on the multinational RDD2022 Road Damage "
            "Dataset, the platform identifies four standardized pavement damage categories: "
            "<b>D00</b> (Longitudinal Crack), <b>D10</b> (Transverse Crack), <b>D20</b> (Alligator Crack), "
            "and <b>D40</b> (Pothole).",
            body_style,
        )
    )
    story.append(Spacer(1, 0.2 * cm))
    story.append(
        Paragraph(
            "To support accessible real-world civic operations, RoadGuard AI includes a persistent "
            "<b>Dark Mode &amp; Light Mode</b> interface, CSRF-secured forms, live SQLite analytics "
            "via Chart.js, interactive Leaflet/Folium OpenStreetMap visualization centered on Ahmedabad, "
            "Gujarat, and automated ReportLab PDF report generation.",
            body_style,
        )
    )

    # Technology Stack
    story.append(Paragraph("3. Technology Stack", h2_style))
    stack_rows = [
        [Paragraph("<b>Layer</b>", hdr_white), Paragraph("<b>Technologies Used</b>", hdr_white)],
        [Paragraph("Backend &amp; Security", body_style), Paragraph("Python 3.11, Flask 3.1, Flask-WTF (CSRF), Flask-SQLAlchemy, SQLite", body_style)],
        [Paragraph("AI &amp; Computer Vision", body_style), Paragraph("Ultralytics YOLOv8s (RDD2022 weights), PyTorch, OpenCV, NumPy, Pillow", body_style)],
        [Paragraph("Frontend &amp; Theme", body_style), Paragraph("HTML5, CSS3, Bootstrap 5, Jinja2, Chart.js, Dark/Light Theme Toggle", body_style)],
        [Paragraph("Geospatial &amp; Export", body_style), Paragraph("Leaflet.js, Folium, OpenStreetMap, ReportLab PDF, OpenPyXL (.xlsx)", body_style)],
    ]
    stack_table = Table(stack_rows, colWidths=[usable_w * 0.28, usable_w * 0.72])
    stack_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(stack_table)

    # Dataset Summary
    story.append(Paragraph("4. Curated RDD2022 Dataset &amp; Database Schema", h2_style))
    summary_file = PROJECT_ROOT / "dataset" / "dataset_summary.json"
    summary_data = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.is_file() else {}
    cls_counts = summary_data.get("class_instance_counts", {})
    story.append(
        Paragraph(
            f"The project includes a curated, validated RDD2022 subset exported in YOLO format "
            f"(<code>dataset/train/</code>: {summary_data.get('train_samples', 0)} images; "
            f"<code>dataset/val/</code>: {summary_data.get('val_samples', 0)} images) alongside tabular "
            f"files (<code>roadguard_rdd2022_dataset.csv</code>, <code>.json</code>, <code>.xlsx</code>) "
            f"covering <b>{sum(cls_counts.values())}</b> labeled bounding boxes: "
            f"D00={cls_counts.get('D00', 0)}, D10={cls_counts.get('D10', 0)}, "
            f"D20={cls_counts.get('D20', 0)}, D40={cls_counts.get('D40', 0)}. "
            "Persistent runtime data is managed in SQLite across three relational tables: "
            "<b>reports</b>, <b>detections</b>, and <b>admin_remarks</b>.",
            body_style,
        )
    )

    # Verification Summary
    story.append(Paragraph("5. Testing &amp; Verification Results", h2_style))
    story.append(
        Paragraph(
            "All 7 automated tests in <code>tests/test_roadguard.py</code> passed via pytest, verifying "
            "route rendering, strict rejection of unconfigured/generic COCO weights, VOC-to-YOLO dataset "
            "preparation, YOLOv8 inference &amp; bounding-box annotation rendering, heuristic severity "
            "scoring, SQLite report CRUD, Chart.js/Map JSON APIs, and ReportLab PDF generation. "
            "Live browser testing additionally verified Dark Mode, Light Mode persistence, and real "
            "RDD2022 road damage detections with zero console or HTTP errors.",
            body_style,
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("6. Working UI &amp; AI Detection Output Screenshots", h2_style))
    story.append(
        Paragraph(
            "Below are screenshots captured directly from the live RoadGuard AI web application running "
            "at <code>http://127.0.0.1:5000</code> in both Dark Mode and Light Mode.",
            body_style,
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    for idx, (img_path, caption) in enumerate(screenshots):
        if not img_path.is_file():
            continue
        story.append(_make_screenshot_block(img_path, caption, usable_w, caption_style, max_height_cm=9.2))
        story.append(Spacer(1, 0.35 * cm))
        if idx in {1, 3} and idx < len(screenshots) - 1:
            story.append(PageBreak())

    story.append(Paragraph("7. Mandatory Submission Deliverables Checklist", h2_style))
    chk_rows = [
        [Paragraph("<b>Deliverable</b>", hdr_white), Paragraph("<b>Artifact Location in Repository</b>", hdr_white), Paragraph("<b>Status</b>", hdr_white)],
        [Paragraph("1. Code File", body_style), Paragraph("app.py, config.py, routes/, modules/, scripts/, templates/", body_style), Paragraph("Complete", body_style)],
        [Paragraph("2. Dataset", body_style), Paragraph("dataset/roadguard_rdd2022_dataset.csv (.json, .xlsx) + YOLO splits", body_style), Paragraph("Complete", body_style)],
        [Paragraph("3. Requirements File", body_style), Paragraph("requirements.txt (Python 3.11 + all ML, Flask, Map, PDF packages)", body_style), Paragraph("Complete", body_style)],
        [Paragraph("4. Project Report", body_style), Paragraph("RoadGuard_AI_Project_Report.pdf (overview + UI/output screenshots)", body_style), Paragraph("Complete", body_style)],
        [Paragraph("5. Tested Application", body_style), Paragraph("7/7 pytest checks + Dark &amp; Light Mode live browser verification", body_style), Paragraph("Verified", body_style)],
    ]
    chk_table = Table(chk_rows, colWidths=[usable_w * 0.24, usable_w * 0.62, usable_w * 0.14])
    chk_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(chk_table)

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return output_pdf


def main() -> None:
    evidence_dir = Path(
        r"C:\Users\Jagdish\.gemini\antigravity\brain\186bfe2d-74a1-4341-9e88-0bffe9b22926\browser_evidence\1c3ae9d8-e2c2-4187-a4aa-dcb611d4f2fa"
    )
    screenshots = [
        (
            evidence_dir / "final_step_2.png",
            "Figure 1: RoadGuard AI Landing Page (Dark Mode) showing live AI model status and SQLite counters.",
        ),
        (
            evidence_dir / "final_step_12.png",
            "Figure 2: AI Damage Detection Console (Light Mode) detecting D20 Alligator Crack and D40 Potholes on a real RDD2022 road image.",
        ),
        (
            evidence_dir / "final_step_22.png",
            "Figure 3: Admin Analytics Dashboard (Light Mode) displaying real-time SQLite KPIs and Chart.js visualizations.",
        ),
        (
            evidence_dir / "final_step_30.png",
            "Figure 4: Interactive Damage Map (Light Mode) centered on Ahmedabad, Gujarat with Leaflet/OpenStreetMap and Folium export.",
        ),
        (
            evidence_dir / "final_step_38.png",
            "Figure 5: Report Details & Municipal Status Management (Dark Mode) with PDF export and maintenance guidance.",
        ),
    ]
    out_path = PROJECT_ROOT / "RoadGuard_AI_Project_Report.pdf"
    generated = build_project_report(out_path, screenshots)
    print(f"Generated project report PDF: {generated} ({generated.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
