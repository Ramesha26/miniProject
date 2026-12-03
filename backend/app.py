"""Flask application for authenticated heart-disease model exploration."""

import hashlib
import json
import os
import re
import secrets
import smtplib
import sqlite3
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from flask import (
    Flask,
    current_app,
    jsonify,
    make_response,
    redirect,
    request,
    send_file,
    send_from_directory,
    session,
)
from flask_wtf.csrf import CSRFError, CSRFProtect, generate_csrf
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

from database import connect, initialize_database
from explainability import ExplainabilityError, explain_prediction
from model import MODEL_PATH, ModelUnavailableError, predict, validate_features
from reports import create_prediction_report

BACKEND_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
PAGES = {
    "index": "index.html",
    "login": "login.html",
    "register": "register.html",
    "forgot-password": "forgot-password.html",
    "reset-password": "reset-password.html",
    "dashboard": "dashboard.html",
    "prediction": "prediction.html",
    "result": "result.html",
    "explain": "explain.html",
    "about": "about.html",
    "history": "history.html",
}
PROTECTED_PAGES = {"dashboard", "prediction", "result", "explain", "history"}
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
csrf = CSRFProtect()


def _json_body() -> dict[str, Any]:
    if not request.is_json:
        raise ValueError("Content-Type must be application/json.")
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    return body


def _current_user(connection: Any) -> Any:
    user_id = session.get("user_id")
    if not isinstance(user_id, int):
        return None
    return connection.execute(
        "SELECT id, full_name, email, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()


def _login_required(function: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(function)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if not isinstance(session.get("user_id"), int):
            return jsonify({"error": "Please sign in to continue."}), 401
        return function(*args, **kwargs)

    return wrapped


def _prediction_record(connection: Any, user_id: int, prediction_id: int) -> Any:
    return connection.execute(
        """
        SELECT id, user_id, created_at, features_json, result_json, explanation_json
        FROM predictions WHERE id = ? AND user_id = ?
        """,
        (prediction_id, user_id),
    ).fetchone()


def _serialize_record(record: Any, *, include_explanation: bool = True) -> dict[str, Any]:
    serialized = {
        "id": record["id"],
        "created_at": record["created_at"],
        "features": json.loads(record["features_json"]),
        "result": json.loads(record["result_json"]),
    }
    if include_explanation:
        serialized["explanation"] = json.loads(record["explanation_json"])
    return serialized


def _send_password_reset(email: str, token: str) -> None:
    host = current_app.config.get("SMTP_HOST")
    sender = current_app.config.get("SMTP_FROM")
    if not host or not sender:
        raise RuntimeError("Password reset email is not configured.")

    port = int(current_app.config.get("SMTP_PORT", 587))
    message = EmailMessage()
    message["Subject"] = "Heartwise password reset"
    message["From"] = sender
    message["To"] = email
    message.set_content(
        "A password reset was requested for your Heartwise account.\n\n"
        f"Use this one-time link within 30 minutes: "
        f"{request.url_root.rstrip('/')}/reset-password?token={token}\n\n"
        "If you did not request this, you can ignore this message."
    )
    username = current_app.config.get("SMTP_USERNAME")
    password = current_app.config.get("SMTP_PASSWORD")
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=15) as smtp:
            if username:
                smtp.login(username, password or "")
            smtp.send_message(message)
    else:
        with smtplib.SMTP(host, port, timeout=15) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            if username:
                smtp.login(username, password or "")
            smtp.send_message(message)


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("SECRET_KEY") or secrets.token_urlsafe(48),
        DATABASE=os.environ.get(
            "DATABASE_PATH", str(BACKEND_DIR / "data" / "heartwise.sqlite3")
        ),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "").lower() == "true",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
        WTF_CSRF_TIME_LIMIT=7200,
        SMTP_HOST=os.environ.get("SMTP_HOST"),
        SMTP_PORT=os.environ.get("SMTP_PORT", "587"),
        SMTP_USERNAME=os.environ.get("SMTP_USERNAME"),
        SMTP_PASSWORD=os.environ.get("SMTP_PASSWORD"),
        SMTP_FROM=os.environ.get("SMTP_FROM"),
    )
    if test_config:
        app.config.update(test_config)
    if not os.environ.get("SECRET_KEY") and not app.testing:
        app.logger.warning(
            "SECRET_KEY is unset; sessions will expire when this process restarts. "
            "Set a private SECRET_KEY before normal use."
        )

    initialize_database(app.config["DATABASE"])
    csrf.init_app(app)

    @app.after_request
    def set_security_headers(response: Any) -> Any:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; "
            "style-src 'self'; img-src 'self' data:; connect-src 'self'; "
            "font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(CSRFError)
    def handle_csrf_error(_error: CSRFError) -> Any:
        del _error
        if request.path.startswith("/api/"):
            return jsonify({"error": "Request security token is missing or expired. Refresh and retry."}), 400
        return make_response("Request security token is missing or expired.", 400)

    @app.errorhandler(404)
    def handle_not_found(_error: Any) -> Any:
        del _error
        if request.path.startswith("/api/"):
            return jsonify({"error": "Resource not found."}), 404
        return make_response("Page not found.", 404)

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception) -> Any:
        if isinstance(error, HTTPException):
            return error
        app.logger.exception("Unhandled application error")
        if request.path.startswith("/api/"):
            return jsonify({"error": "An unexpected server error occurred."}), 500
        return make_response("An unexpected server error occurred.", 500)

    @app.get("/")
    def home() -> Any:
        return send_from_directory(FRONTEND_DIR, PAGES["index"])

    @app.get("/<page>")
    def website_page(page: str) -> Any:
        filename = PAGES.get(page)
        if filename is None:
            return make_response("Page not found.", 404)
        if page in PROTECTED_PAGES and not isinstance(session.get("user_id"), int):
            return redirect("/login")
        return send_from_directory(FRONTEND_DIR, filename)

    @app.get("/api/csrf")
    def csrf_token() -> Any:
        return jsonify({"csrf_token": generate_csrf()})

    @app.get("/api/health")
    def health() -> Any:
        return jsonify(
            {
                "status": "ok",
                "model_available": MODEL_PATH.is_file(),
                "dataset": "UCI Cleveland processed subset",
            }
        )

    @app.post("/api/register")
    def register() -> Any:
        try:
            body = _json_body()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        full_name = str(body.get("full_name", "")).strip()
        email = str(body.get("email", "")).strip().lower()
        password = body.get("password")
        if not full_name or len(full_name) > 120:
            return jsonify({"error": "Enter a name between 1 and 120 characters."}), 400
        if not EMAIL_PATTERN.fullmatch(email) or len(email) > 254:
            return jsonify({"error": "Enter a valid email address."}), 400
        if (
            not isinstance(password, str)
            or len(password) < 10
            or len(password) > 256
            or not any(character.isalpha() for character in password)
            or not any(character.isdigit() for character in password)
        ):
            return jsonify(
                {"error": "Password must be 10–256 characters and include a letter and a number."}
            ), 400

        with connect(current_app.config["DATABASE"]) as connection:
            try:
                cursor = connection.execute(
                    "INSERT INTO users (full_name, email, password_hash) VALUES (?, ?, ?)",
                    (full_name, email, generate_password_hash(password, method="scrypt")),
                )
            except sqlite3.IntegrityError:
                return jsonify({"error": "An account with that email already exists."}), 409
            user_id = cursor.lastrowid
        session.clear()
        session["user_id"] = user_id
        session.permanent = True
        return jsonify({"user": {"id": user_id, "full_name": full_name, "email": email}}), 201

    @app.post("/api/login")
    def login() -> Any:
        try:
            body = _json_body()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        email = str(body.get("email", "")).strip().lower()
        password = body.get("password")
        if not isinstance(password, str) or not email:
            return jsonify({"error": "Email and password are required."}), 400
        with connect(current_app.config["DATABASE"]) as connection:
            user = connection.execute(
                "SELECT id, full_name, email, password_hash FROM users WHERE email = ?",
                (email,),
            ).fetchone()
        if user is None or not check_password_hash(user["password_hash"], password):
            return jsonify({"error": "Email or password is incorrect."}), 401
        session.clear()
        session["user_id"] = user["id"]
        session.permanent = True
        return jsonify(
            {"user": {"id": user["id"], "full_name": user["full_name"], "email": user["email"]}}
        )

    @app.post("/api/logout")
    @_login_required
    def logout() -> Any:
        session.clear()
        return jsonify({"status": "signed out"})

    @app.post("/api/forgot-password")
    def forgot_password() -> Any:
        try:
            body = _json_body()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        email = str(body.get("email", "")).strip().lower()
        if not EMAIL_PATTERN.fullmatch(email):
            return jsonify({"error": "Enter a valid email address."}), 400
        if not current_app.config.get("SMTP_HOST") or not current_app.config.get("SMTP_FROM"):
            return jsonify(
                {"error": "Password reset email is unavailable until SMTP is configured by the administrator."}
            ), 503

        with connect(current_app.config["DATABASE"]) as connection:
            user = connection.execute(
                "SELECT id, email FROM users WHERE email = ?", (email,)
            ).fetchone()
            if user:
                token = secrets.token_urlsafe(32)
                token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
                expires_at = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
                connection.execute(
                    "INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                    (token_hash, user["id"], expires_at),
                )
        if user:
            try:
                _send_password_reset(user["email"], token)
            except (OSError, smtplib.SMTPException, RuntimeError):
                current_app.logger.exception("Password reset email could not be sent")
                return jsonify({"error": "Password reset email could not be sent. Please try again later."}), 503
        return jsonify(
            {"message": "If an account exists for that address, a reset link has been sent."}
        )

    @app.post("/api/reset-password")
    def reset_password() -> Any:
        try:
            body = _json_body()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        token = body.get("token")
        password = body.get("password")
        if not isinstance(token, str) or not token or not isinstance(password, str):
            return jsonify({"error": "A valid reset token and new password are required."}), 400
        if (
            len(password) < 10
            or len(password) > 256
            or not any(character.isalpha() for character in password)
            or not any(character.isdigit() for character in password)
        ):
            return jsonify(
                {"error": "Password must be 10–256 characters and include a letter and a number."}
            ), 400
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        with connect(current_app.config["DATABASE"]) as connection:
            reset = connection.execute(
                "SELECT user_id FROM password_resets "
                "WHERE token_hash = ? AND used = 0 AND expires_at > ?",
                (token_hash, now),
            ).fetchone()
            if reset is None:
                return jsonify({"error": "This password reset link is invalid or expired."}), 400
            connection.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?",
                (generate_password_hash(password, method="scrypt"), reset["user_id"]),
            )
            connection.execute(
                "UPDATE password_resets SET used = 1 WHERE token_hash = ?", (token_hash,)
            )
        session.clear()
        return jsonify({"message": "Password reset. You can now sign in."})

    @app.get("/api/dashboard")
    @_login_required
    def dashboard_data() -> Any:
        with connect(current_app.config["DATABASE"]) as connection:
            user = _current_user(connection)
            count = connection.execute(
                "SELECT COUNT(*) AS total FROM predictions WHERE user_id = ?",
                (user["id"],),
            ).fetchone()["total"]
            recent = connection.execute(
                "SELECT id, created_at, result_json FROM predictions "
                "WHERE user_id = ? ORDER BY created_at DESC, id DESC LIMIT 5",
                (user["id"],),
            ).fetchall()
        return jsonify(
            {
                "user": dict(user),
                "total_predictions": count,
                "recent_predictions": [
                    {
                        "id": row["id"],
                        "created_at": row["created_at"],
                        "result": json.loads(row["result_json"]),
                    }
                    for row in recent
                ],
                "model_available": MODEL_PATH.is_file(),
            }
        )

    @app.post("/api/predict")
    @_login_required
    def prediction() -> Any:
        try:
            body = _json_body()
            features = validate_features(body)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        try:
            predicted_class, probability, artifact = predict(features)
            explanation = explain_prediction(artifact, features)
        except ModelUnavailableError as error:
            return jsonify({"error": str(error)}), 503
        except ExplainabilityError as error:
            current_app.logger.exception("SHAP prediction explanation failed")
            return jsonify({"error": str(error)}), 503

        model_name = artifact["model_name"]
        result = {
            "prediction": predicted_class,
            "label": (
                "Higher model-estimated likelihood of disease presence"
                if predicted_class == 1
                else "Lower model-estimated likelihood of disease presence"
            ),
            "positive_probability": probability,
            "model_name": model_name,
            "target_mapping": artifact["target_mapping"],
            "explanation_output": explanation["output"],
        }
        with connect(current_app.config["DATABASE"]) as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions
                    (user_id, features_json, result_json, explanation_json)
                VALUES (?, ?, ?, ?)
                """,
                (
                    session["user_id"],
                    json.dumps(features.iloc[0].to_dict(), allow_nan=False),
                    json.dumps(result, allow_nan=False),
                    json.dumps(explanation, allow_nan=False),
                ),
            )
            record = connection.execute(
                "SELECT id, created_at FROM predictions WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return jsonify(
            {
                "prediction_id": record["id"],
                "created_at": record["created_at"],
                "result": result,
                "explanation": explanation,
            }
        ), 201

    @app.post("/api/explain")
    @_login_required
    def explain() -> Any:
        try:
            body = _json_body()
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        prediction_id = body.get("prediction_id")
        if prediction_id is not None:
            try:
                prediction_id = int(prediction_id)
            except (TypeError, ValueError):
                return jsonify({"error": "prediction_id must be an integer."}), 400
            with connect(current_app.config["DATABASE"]) as connection:
                record = _prediction_record(connection, session["user_id"], prediction_id)
            if record is None:
                return jsonify({"error": "Prediction not found."}), 404
            return jsonify(
                {
                    "prediction_id": record["id"],
                    "result": json.loads(record["result_json"]),
                    "explanation": json.loads(record["explanation_json"]),
                }
            )
        try:
            features = validate_features(body.get("features"))
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        try:
            predicted_class, probability, artifact = predict(features)
            explanation = explain_prediction(artifact, features)
        except ModelUnavailableError as error:
            return jsonify({"error": str(error)}), 503
        except ExplainabilityError as error:
            current_app.logger.exception("SHAP explanation request failed")
            return jsonify({"error": str(error)}), 503
        result = {
            "prediction": predicted_class,
            "positive_probability": probability,
            "model_name": artifact["model_name"],
        }
        return jsonify({"result": result, "explanation": explanation})

    @app.get("/api/history")
    @_login_required
    def history() -> Any:
        with connect(current_app.config["DATABASE"]) as connection:
            records = connection.execute(
                """
                SELECT id, created_at, features_json, result_json
                FROM predictions WHERE user_id = ?
                ORDER BY created_at DESC, id DESC
                """,
                (session["user_id"],),
            ).fetchall()
        return jsonify(
            {
                "predictions": [
                    {
                        "id": record["id"],
                        "created_at": record["created_at"],
                        "features": json.loads(record["features_json"]),
                        "result": json.loads(record["result_json"]),
                    }
                    for record in records
                ]
            }
        )

    @app.get("/api/history/<int:prediction_id>")
    @_login_required
    def prediction_detail(prediction_id: int) -> Any:
        with connect(current_app.config["DATABASE"]) as connection:
            record = _prediction_record(connection, session["user_id"], prediction_id)
        if record is None:
            return jsonify({"error": "Prediction not found."}), 404
        return jsonify(_serialize_record(record))

    @app.delete("/api/history/<int:prediction_id>")
    @_login_required
    def delete_prediction(prediction_id: int) -> Any:
        with connect(current_app.config["DATABASE"]) as connection:
            cursor = connection.execute(
                "DELETE FROM predictions WHERE id = ? AND user_id = ?",
                (prediction_id, session["user_id"]),
            )
        if cursor.rowcount == 0:
            return jsonify({"error": "Prediction not found."}), 404
        return jsonify({"status": "deleted"})

    @app.post("/api/report")
    @_login_required
    def report() -> Any:
        try:
            body = _json_body()
            prediction_id = int(body.get("prediction_id"))
        except (ValueError, TypeError):
            return jsonify({"error": "A valid prediction_id is required."}), 400
        with connect(current_app.config["DATABASE"]) as connection:
            record = _prediction_record(connection, session["user_id"], prediction_id)
            user = _current_user(connection)
        if record is None:
            return jsonify({"error": "Prediction not found."}), 404
        content = create_prediction_report(
            user["full_name"],
            json.loads(record["features_json"]),
            json.loads(record["result_json"]),
            json.loads(record["explanation_json"]),
            record["created_at"],
        )
        return send_file(
            BytesIO(content),
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"heartwise-prediction-{prediction_id}.pdf",
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
