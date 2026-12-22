"""Professional ReportLab PDF assessment report generator for RoadGuard AI."""

from __future__ import annotations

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
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import DAMAGE_CLASSES
from modules.database import Report
from modules.helpers import safe_static_relpath
from modules.severity import ASSESSMENT_DISCLAIMER, SEVERITY_PROFILES

NAVY_DARK = colors.HexColor("#0B1220")
NAVY_MID = colors.HexColor("#132038")
ELECTRIC_BLUE = colors.HexColor("#0EA5E9")
CYAN_ACCENT = colors.HexColor("#06B6D4")
SLATE_LIGHT = colors.HexColor("#F8FAFC")
SLATE_BORDER = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")

SEVERITY_COLORS = {
    "LOW": colors.HexColor("#059669"),
    "MEDIUM": colors.HexColor("#D97706"),
    "HIGH": colors.HexColor("#DC2626"),
}

STATUS_COLORS = {
    "Pending": colors.HexColor("#D97706"),
    "In Progress": colors.HexColor("#0284C7"),
    "Resolved": colors.HexColor("#059669"),
}


def _draw_page_chrome(canvas, doc) -> None:
    """Draw subtle header bar on continuation pages and footer with page number."""
    canvas.saveState()
    page_w, page_h = A4

    if doc.page > 1:
        canvas.setFillColor(NAVY_DARK)
        canvas.rect(0, page_h - 1.2 * cm, page_w, 1.2 * cm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawString(1.5 * cm, page_h - 0.8 * cm, "ROADGUARD AI — Road Damage Assessment Report")

    canvas.setStrokeColor(SLATE_BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(1.5 * cm, 1.3 * cm, page_w - 1.5 * cm, 1.3 * cm)

    canvas.setFillColor(TEXT_MUTED)
    canvas.setFont("Helvetica", 8)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    canvas.drawString(
        1.5 * cm,
        0.85 * cm,
        f"RoadGuard AI | Detect. Report. Repair. | Generated {generated_at}",
    )
    canvas.drawRightString(page_w - 1.5 * cm, 0.85 * cm, f"Page {doc.page}")
    canvas.restoreState()


def _compute_recommended_action(report: Report) -> str:
    """Generate consistent maintenance guidance for both AI and manual reports."""
    severity_key = (report.severity or "LOW").upper()
    profile = SEVERITY_PROFILES.get(severity_key, SEVERITY_PROFILES["LOW"])
    base_action = profile["action"]

    detected_codes = []
    for det in report.detections:
        code = det.damage_class.split(" ")[0].strip().upper()
        if code in DAMAGE_CLASSES and code not in detected_codes:
            detected_codes.append(code)

    if not detected_codes:
        return base_action

    class_notes = " ".join(
        f"{DAMAGE_CLASSES[c]['label']}: {DAMAGE_CLASSES[c]['maintenance']}"
        for c in detected_codes
    )
    return f"{base_action} {class_notes}".strip()


def generate_report_pdf(
    report: Report,
    output_dir: Path,
    static_root: Path,
) -> Path:
    """Create a branded ReportLab PDF assessment report and return its file path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = output_dir / f"{report.report_id}_RoadGuard_Report.pdf"

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.8 * cm,
        title=f"RoadGuard AI Report - {report.report_id}",
        author="RoadGuard AI",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RGTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.white,
    )
    subtitle_style = ParagraphStyle(
        "RGSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#BAE6FD"),
    )
    section_style = ParagraphStyle(
        "RGSection",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=15,
        textColor=NAVY_DARK,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "RGBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
    )
    muted_style = ParagraphStyle(
        "RGMuted",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11.5,
        textColor=TEXT_MUTED,
    )
    label_style = ParagraphStyle(
        "RGLabel",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=12,
        textColor=TEXT_MUTED,
    )

    usable_width = A4[0] - 3.0 * cm
    story: list[Any] = []

    # 1. Branded Header Banner
    sev_key = (report.severity or "LOW").upper()
    sev_color = SEVERITY_COLORS.get(sev_key, SEVERITY_COLORS["LOW"])
    status_color = STATUS_COLORS.get(report.status, STATUS_COLORS["Pending"])

    header_left = [
        Paragraph("ROADGUARD AI", title_style),
        Paragraph("Detect. Report. Repair. | Automated Infrastructure Assessment", subtitle_style),
    ]
    badge_style = ParagraphStyle(
        "RGBadge",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10,
        leading=13,
        alignment=TA_RIGHT,
        textColor=colors.white,
    )
    header_right = [
        Paragraph(f"REPORT ID: {report.report_id}", badge_style),
        Paragraph(
            f"Submitted: {report.created_at.strftime('%Y-%m-%d %H:%M UTC')}",
            ParagraphStyle(
                "RGSubDate",
                parent=subtitle_style,
                alignment=TA_RIGHT,
            ),
        ),
    ]

    banner = Table([[header_left, header_right]], colWidths=[usable_width * 0.62, usable_width * 0.38])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY_DARK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (-1, -1), 14),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
                ("LINEBELOW", (0, 0), (-1, -1), 3, ELECTRIC_BLUE),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.35 * cm))

    # 2. Key Status Strip
    conf_display = (
        f"{report.confidence_score * 100:.1f}%"
        if report.confidence_score is not None
        else "N/A (Manual / No Detections)"
    )
    status_strip = Table(
        [
            [
                Paragraph("SEVERITY LEVEL", label_style),
                Paragraph("REPORT STATUS", label_style),
                Paragraph("DAMAGE CATEGORY", label_style),
                Paragraph("MEAN CONFIDENCE", label_style),
            ],
            [
                Paragraph(
                    f"<b>{sev_key}</b>",
                    ParagraphStyle("SevVal", parent=body_style, textColor=colors.white, alignment=TA_CENTER),
                ),
                Paragraph(
                    f"<b>{report.status}</b>",
                    ParagraphStyle("StatVal", parent=body_style, textColor=colors.white, alignment=TA_CENTER),
                ),
                Paragraph(f"<b>{report.damage_category}</b>", body_style),
                Paragraph(f"<b>{conf_display}</b>", body_style),
            ],
        ],
        colWidths=[usable_width * 0.20, usable_width * 0.22, usable_width * 0.34, usable_width * 0.24],
    )
    status_strip.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SLATE_LIGHT),
                ("BACKGROUND", (0, 1), (0, 1), sev_color),
                ("BACKGROUND", (1, 1), (1, 1), status_color),
                ("BACKGROUND", (2, 1), (3, 1), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.6, SLATE_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(status_strip)
    story.append(Spacer(1, 0.3 * cm))

    # 3. Reporter & Road Location Details
    story.append(Paragraph("1. Reporter & Road Location Details", section_style))
    coords_display = (
        f"{report.latitude:.6f}, {report.longitude:.6f}"
        if report.has_valid_coordinates
        else "Not provided"
    )
    details_rows = [
        [
            Paragraph("Reporter Name", label_style),
            Paragraph(report.reporter_name, body_style),
            Paragraph("Submission Date", label_style),
            Paragraph(report.created_at.strftime("%Y-%m-%d %H:%M UTC"), body_style),
        ],
        [
            Paragraph("Road Name", label_style),
            Paragraph(report.road_name, body_style),
            Paragraph("Locality / Area", label_style),
            Paragraph(report.locality, body_style),
        ],
        [
            Paragraph("City & State", label_style),
            Paragraph(f"{report.city}, {report.state}", body_style),
            Paragraph("GPS Coordinates", label_style),
            Paragraph(coords_display, body_style),
        ],
        [
            Paragraph("Description", label_style),
            Paragraph(report.description or "No additional field description provided.", body_style),
            "",
            "",
        ],
    ]
    details_table = Table(
        details_rows,
        colWidths=[usable_width * 0.19, usable_width * 0.31, usable_width * 0.19, usable_width * 0.31],
    )
    details_table.setStyle(
        TableStyle(
            [
                ("SPAN", (1, 3), (3, 3)),
                ("BACKGROUND", (0, 0), (0, -1), SLATE_LIGHT),
                ("BACKGROUND", (2, 0), (2, 2), SLATE_LIGHT),
                ("GRID", (0, 0), (-1, -1), 0.6, SLATE_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(details_table)
    story.append(Spacer(1, 0.25 * cm))

    # 4. Annotated / Submitted Road Photograph
    story.append(Paragraph("2. Road Surface Visual Evidence", section_style))
    img_rel = report.annotated_image_path or report.image_path
    img_abs = safe_static_relpath(img_rel, static_root)
    if img_abs and img_abs.is_file():
        with PILImage.open(img_abs) as pil_img:
            orig_w, orig_h = pil_img.size
        max_w = usable_width - 0.6 * cm
        max_h = 8.2 * cm
        scale = min(max_w / max(orig_w, 1), max_h / max(orig_h, 1))
        disp_w = orig_w * scale
        disp_h = orig_h * scale

        caption_label = (
            "AI-Annotated Road Inspection Image"
            if report.annotated_image_path
            else "Submitted Road Inspection Image"
        )
        img_flowable = Image(str(img_abs), width=disp_w, height=disp_h)
        img_box = Table(
            [[img_flowable], [Paragraph(caption_label, muted_style)]],
            colWidths=[usable_width],
        )
        img_box.setStyle(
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
        story.append(img_box)
    else:
        story.append(Paragraph("No road photograph attached to this report.", muted_style))

    story.append(Spacer(1, 0.25 * cm))

    # 5. AI Detection Breakdown
    story.append(Paragraph("3. AI Detection Breakdown", section_style))
    if report.detections:
        det_hdr_style = ParagraphStyle("DetHdr", parent=label_style, textColor=colors.white)
        det_header = [
            Paragraph("<b>#</b>", det_hdr_style),
            Paragraph("<b>Class</b>", det_hdr_style),
            Paragraph("<b>Damage Category</b>", det_hdr_style),
            Paragraph("<b>Confidence</b>", det_hdr_style),
            Paragraph("<b>Bounding Box [x1, y1, x2, y2]</b>", det_hdr_style),
        ]
        det_rows = [det_header]
        for idx, det in enumerate(report.detections, start=1):
            code = det.damage_class.split(" ")[0].strip().upper()
            meta = DAMAGE_CLASSES.get(code, {})
            name = meta.get("name", det.damage_class)
            bbox_str = ", ".join(f"{v:.0f}" for v in det.bbox_list) if det.bbox_list else det.bounding_box
            det_rows.append(
                [
                    Paragraph(str(idx), body_style),
                    Paragraph(f"<b>{code}</b>", body_style),
                    Paragraph(name, body_style),
                    Paragraph(f"{det.confidence * 100:.1f}%", body_style),
                    Paragraph(f"[{bbox_str}]", body_style),
                ]
            )
        det_table = Table(
            det_rows,
            colWidths=[
                usable_width * 0.07,
                usable_width * 0.13,
                usable_width * 0.30,
                usable_width * 0.16,
                usable_width * 0.34,
            ],
        )
        det_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY_MID),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_LIGHT]),
                    ("GRID", (0, 0), (-1, -1), 0.5, SLATE_BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(det_table)
    else:
        story.append(
            Paragraph(
                "No automated YOLO bounding-box detections were attached to this report.",
                muted_style,
            )
        )

    story.append(Spacer(1, 0.25 * cm))

    # 6. Recommended Maintenance Action & Disclaimer
    story.append(Paragraph("4. Recommended Maintenance Action", section_style))
    rec_text = _compute_recommended_action(report)
    rec_table = Table(
        [
            [Paragraph(rec_text, body_style)],
            [Paragraph(f"<b>Assessment Note:</b> {ASSESSMENT_DISCLAIMER}", muted_style)],
        ],
        colWidths=[usable_width],
    )
    rec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFF6FF")),
                ("BACKGROUND", (0, 1), (-1, 1), SLATE_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.75, ELECTRIC_BLUE),
                ("LINEABOVE", (0, 1), (-1, 1), 0.5, SLATE_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(rec_table)

    # 7. Administrative Remarks (if recorded)
    if report.remarks:
        story.append(Spacer(1, 0.25 * cm))
        story.append(Paragraph("5. Administrative Remarks History", section_style))
        rem_rows = [
            [
                Paragraph(
                    "<b>Timestamp (UTC)</b>",
                    ParagraphStyle("RemHdr1", parent=label_style, textColor=colors.white),
                ),
                Paragraph(
                    "<b>Administrative Remark</b>",
                    ParagraphStyle("RemHdr2", parent=label_style, textColor=colors.white),
                ),
            ]
        ]
        for rem in report.remarks:
            rem_rows.append(
                [
                    Paragraph(rem.created_at.strftime("%Y-%m-%d %H:%M"), body_style),
                    Paragraph(rem.remark, body_style),
                ]
            )
        rem_table = Table(rem_rows, colWidths=[usable_width * 0.26, usable_width * 0.74])
        rem_table.setStyle(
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
        story.append(rem_table)

    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    return pdf_path
