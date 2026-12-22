"""Interactive OpenStreetMap/Leaflet & Folium damage mapping routes."""

from __future__ import annotations

import html
from flask import Blueprint, Response, current_app, jsonify, render_template, request
import folium

from config import VALID_SEVERITIES, VALID_STATUSES
from modules.database import Report

map_bp = Blueprint("map", __name__)

FOLIUM_SEVERITY_COLORS = {
    "LOW": "green",
    "MEDIUM": "orange",
    "HIGH": "red",
}


def _query_mapped_reports(
    severity_filter: str = "",
    status_filter: str = "",
) -> tuple[list[Report], int]:
    """Fetch only reports possessing valid GPS coordinates (never inventing coords)."""
    base_query = Report.query
    total_count = base_query.count()

    query = base_query.filter(
        Report.latitude.isnot(None),
        Report.longitude.isnot(None),
        Report.latitude >= -90.0,
        Report.latitude <= 90.0,
        Report.longitude >= -180.0,
        Report.longitude <= 180.0,
    )
    if severity_filter in VALID_SEVERITIES:
        query = query.filter(Report.severity == severity_filter)
    if status_filter in VALID_STATUSES:
        query = query.filter(Report.status == status_filter)

    return query.order_by(Report.created_at.desc()).all(), total_count


@map_bp.route("/map")
def damage_map():
    """Render the interactive Leaflet/OpenStreetMap road damage map."""
    default_center = {
        "lat": current_app.config["MAP_DEFAULT_LAT"],
        "lng": current_app.config["MAP_DEFAULT_LNG"],
        "zoom": current_app.config["MAP_DEFAULT_ZOOM"],
    }
    mapped_reports, total_reports = _query_mapped_reports()

    return render_template(
        "map.html",
        active_page="map",
        default_center=default_center,
        mapped_count=len(mapped_reports),
        total_reports=total_reports,
        valid_severities=VALID_SEVERITIES,
        valid_statuses=VALID_STATUSES,
    )


@map_bp.route("/api/map/reports")
def api_map_reports():
    """Return JSON array of geolocated reports with valid coordinates."""
    severity_filter = request.args.get("severity", "").strip().upper()
    status_filter = request.args.get("status", "").strip()

    reports, total_reports = _query_mapped_reports(
        severity_filter=severity_filter,
        status_filter=status_filter,
    )
    return jsonify(
        {
            "total_reports": total_reports,
            "mapped_reports": len(reports),
            "reports": [r.to_map_dict() for r in reports],
        }
    ), 200


@map_bp.route("/map/folium-export")
def export_folium_map():
    """Generate and download a standalone interactive Folium OpenStreetMap HTML map."""
    severity_filter = request.args.get("severity", "").strip().upper()
    status_filter = request.args.get("status", "").strip()

    reports, _ = _query_mapped_reports(
        severity_filter=severity_filter,
        status_filter=status_filter,
    )

    center_lat = current_app.config["MAP_DEFAULT_LAT"]
    center_lng = current_app.config["MAP_DEFAULT_LNG"]
    zoom = current_app.config["MAP_DEFAULT_ZOOM"]

    fmap = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=zoom,
        tiles="OpenStreetMap",
    )

    for rep in reports:
        color = FOLIUM_SEVERITY_COLORS.get((rep.severity or "LOW").upper(), "blue")
        popup_html = (
            f"<b>{html.escape(rep.report_id)}</b><br>"
            f"Road: {html.escape(rep.road_name)}<br>"
            f"Locality: {html.escape(rep.locality)}, {html.escape(rep.city)}<br>"
            f"Category: {html.escape(rep.damage_category)}<br>"
            f"Severity: {html.escape(rep.severity)}<br>"
            f"Status: {html.escape(rep.status)}"
        )
        folium.Marker(
            location=[rep.latitude, rep.longitude],
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{rep.report_id} ({rep.severity})",
            icon=folium.Icon(color=color, icon="exclamation-sign"),
        ).add_to(fmap)

    html_content = fmap.get_root().render()
    return Response(
        html_content,
        mimetype="text/html",
        headers={
            "Content-Disposition": "attachment; filename=RoadGuard_Damage_Map.html"
        },
    )
