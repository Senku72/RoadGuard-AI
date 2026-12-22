"""RoadGuard AI — Flask application entry point and factory."""

from __future__ import annotations

import os
from flask import Flask, jsonify, render_template, request
from flask_wtf.csrf import CSRFError, CSRFProtect

from config import Config
from modules.database import init_db
from modules.helpers import ensure_directories
from routes.admin_routes import admin_bp
from routes.detection_routes import detection_bp
from routes.main_routes import main_bp
from routes.map_routes import map_bp
from routes.report_routes import report_bp

csrf = CSRFProtect()


def create_app(config_class=Config) -> Flask:
    """Create and configure the RoadGuard AI Flask application."""
    app = Flask(__name__)
    app.config.from_object(config_class)

    ensure_directories(app)
    init_db(app)
    csrf.init_app(app)

    app.register_blueprint(main_bp)
    app.register_blueprint(detection_bp)
    app.register_blueprint(report_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(map_bp)

    @app.errorhandler(413)
    def request_entity_too_large(_err):
        max_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
        message = f"Uploaded file exceeds the maximum allowed size of {max_mb} MB."
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": message}), 413
        return render_template("error.html", code=413, title="File Too Large", message=message), 413

    @app.errorhandler(CSRFError)
    def handle_csrf_error(err):
        message = f"Security validation failed (CSRF): {err.description}"
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": message}), 400
        return render_template("error.html", code=400, title="Security Check Failed", message=message), 400

    @app.errorhandler(404)
    def page_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Resource not found."}), 404
        return (
            render_template(
                "error.html",
                code=404,
                title="Page Not Found",
                message="The requested RoadGuard AI page or report could not be located.",
            ),
            404,
        )

    @app.errorhandler(500)
    def internal_server_error(_err):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "error": "Internal server error."}), 500
        return (
            render_template(
                "error.html",
                code=500,
                title="Unexpected Error",
                message="An unexpected internal error occurred. Please check server logs.",
            ),
            500,
        )

    return app


app = create_app()


if __name__ == "__main__":
    debug_enabled = os.getenv("FLASK_DEBUG", "1").strip() in {"1", "true", "True"}
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=debug_enabled)
