"""Explainable heuristic-based road damage severity assessment."""

from __future__ import annotations

from collections import Counter
from typing import Any

from config import DAMAGE_CLASSES

SEVERITY_PROFILES = {
    "NONE": {
        "level": "LOW",
        "badge_class": "secondary",
        "priority": "No Immediate Action (Verified Clear)",
        "summary": "No visible road damage detected above the model confidence threshold.",
        "action": (
            "No pavement defect repair is triggered from this visual check. Continue "
            "scheduled municipal patrol monitoring if field conditions warrant."
        ),
    },
    "LOW": {
        "level": "LOW",
        "badge_class": "success",
        "priority": "Routine Monitoring & Preventive Sealing (P3)",
        "summary": "Minor visible damage.",
        "action": (
            "Log location into preventive maintenance schedule, perform crack sealing "
            "where applicable, and re-inspect during the next corridor sweep."
        ),
    },
    "MEDIUM": {
        "level": "MEDIUM",
        "badge_class": "warning",
        "priority": "Scheduled Maintenance (P2)",
        "summary": "Moderate damage requiring maintenance.",
        "action": (
            "Assign municipal maintenance crew within the next service cycle for "
            "localized patching or crack sealing before moisture accelerates deterioration."
        ),
    },
    "HIGH": {
        "level": "HIGH",
        "badge_class": "danger",
        "priority": "Urgent Field Inspection & Repair (P1)",
        "summary": "Significant visible damage requiring urgent inspection.",
        "action": (
            "Dispatch field engineering team for urgent physical verification, temporary "
            "hazard signage if needed, and priority asphalt patching or rehabilitation."
        ),
    },
}

ASSESSMENT_DISCLAIMER = (
    "Heuristic visual assessment based solely on 2D bounding-box coverage, detected "
    "damage categories, detection count, and model confidence. Ordinary photographs "
    "cannot measure physical pothole depth, sub-base integrity, or certified road safety."
)


def summarize_damage_category(detections: list[dict[str, Any]]) -> str:
    """Summarize detected damage classes into a clear human-readable category."""
    if not detections:
        return "No Damage Detected"
    counts = Counter(det["class_code"] for det in detections)
    top_code, _ = counts.most_common(1)[0]
    meta = DAMAGE_CLASSES.get(top_code)
    if len(counts) == 1:
        return meta["label"] if meta else top_code
    top_name = meta["label"] if meta else top_code
    return f"{top_name} (+{len(counts) - 1} more)"


def assess_severity(
    detections: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> dict[str, Any]:
    """Compute explainable visual severity assessment from YOLO detections.

    Never claims physical measurements (depth/mm) or certified road safety.
    """
    total_detections = len(detections)
    image_area = max(float(image_width * image_height), 1.0)

    if total_detections == 0:
        profile = SEVERITY_PROFILES["NONE"]
        return {
            "severity": "LOW",
            "has_damage": False,
            "severity_score": 0.0,
            "repair_priority": profile["priority"],
            "severity_description": profile["summary"],
            "primary_category": "No Damage Detected",
            "suggested_action": profile["action"],
            "mean_confidence": 0.0,
            "max_confidence": 0.0,
            "area_coverage_pct": 0.0,
            "class_counts": {},
            "explanation_factors": [
                "0 road damage bounding boxes met the confidence threshold.",
            ],
            "disclaimer": ASSESSMENT_DISCLAIMER,
        }

    class_counts: Counter[str] = Counter()
    weighted_area_sum = 0.0
    total_box_area = 0.0
    confidences: list[float] = []
    max_class_weight = 1.0

    for det in detections:
        code = det.get("class_code", "D00")
        conf = float(det.get("confidence", 0.0))
        bbox = det.get("bbox", [0, 0, 0, 0])
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_ratio = min(box_area / image_area, 1.0)

        meta = DAMAGE_CLASSES.get(code, {})
        weight = float(meta.get("severity_weight", 1.2))
        max_class_weight = max(max_class_weight, weight)

        class_counts[code] += 1
        total_box_area += box_area
        weighted_area_sum += area_ratio * weight
        confidences.append(conf)

    area_coverage_pct = min((total_box_area / image_area) * 100.0, 100.0)
    mean_conf = sum(confidences) / len(confidences)
    max_conf = max(confidences)

    # Heuristic 0-100 index combining class risk weight, visible area, count, and confidence
    class_component = (max_class_weight / 3.0) * 35.0
    area_component = min(weighted_area_sum * 280.0, 35.0)
    density_component = min(total_detections * 7.5, 20.0)
    confidence_component = mean_conf * 10.0

    raw_score = class_component + area_component + density_component + confidence_component
    severity_score = round(min(max(raw_score, 5.0), 100.0), 1)

    pothole_count = class_counts.get("D40", 0)
    alligator_count = class_counts.get("D20", 0)

    if (
        severity_score >= 65.0
        or pothole_count >= 2
        or (pothole_count >= 1 and area_coverage_pct >= 4.0)
        or (alligator_count >= 1 and area_coverage_pct >= 8.0)
    ):
        level = "HIGH"
    elif (
        severity_score >= 38.0
        or pothole_count >= 1
        or alligator_count >= 1
        or total_detections >= 3
        or area_coverage_pct >= 3.0
    ):
        level = "MEDIUM"
    else:
        level = "LOW"

    profile = SEVERITY_PROFILES[level]
    primary_category = summarize_damage_category(detections)

    # Build targeted maintenance guidance combining profile + top detected classes
    class_actions = []
    for code, count in class_counts.most_common():
        meta = DAMAGE_CLASSES.get(code)
        if meta:
            class_actions.append(f"{meta['label']} ({count}x): {meta['maintenance']}")

    suggested_action = f"{profile['action']} " + " ".join(class_actions)

    breakdown_parts = [
        f"{DAMAGE_CLASSES[code]['label']}: {cnt}"
        for code, cnt in class_counts.most_common()
        if code in DAMAGE_CLASSES
    ]
    explanation_factors = [
        f"Detected instances ({total_detections} total): {', '.join(breakdown_parts)}.",
        f"Visible bounding-box coverage: {area_coverage_pct:.2f}% of image frame.",
        f"Model confidence range: mean {mean_conf * 100:.1f}%, peak {max_conf * 100:.1f}%.",
        f"Computed explainable severity index: {severity_score:.1f} / 100.",
    ]

    return {
        "severity": level,
        "has_damage": True,
        "severity_score": severity_score,
        "repair_priority": profile["priority"],
        "severity_description": profile["summary"],
        "primary_category": primary_category,
        "suggested_action": suggested_action.strip(),
        "mean_confidence": round(mean_conf, 4),
        "max_confidence": round(max_conf, 4),
        "area_coverage_pct": round(area_coverage_pct, 2),
        "class_counts": dict(class_counts),
        "explanation_factors": explanation_factors,
        "disclaimer": ASSESSMENT_DISCLAIMER,
    }
