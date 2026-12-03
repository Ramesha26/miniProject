"""Focused API, authentication, user-isolation, and model integration tests."""

import json
import hashlib
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import create_app
from database import connect
from explainability import explain_prediction
from model import FEATURES, MODEL_PATH, predict, validate_features
from train_model import DATASET_PATH, load_dataset
from werkzeug.security import check_password_hash


def valid_features() -> dict[str, int | float]:
    return {
        "age": 63,
        "sex": 1,
        "cp": 1,
        "trestbps": 145,
        "chol": 233,
        "fbs": 1,
        "restecg": 2,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 2.3,
        "slope": 3,
        "ca": 0,
        "thal": 6,
    }


class ApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        database_path = Path(self.temporary_directory.name) / "test.sqlite3"
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key-not-for-production",
                "DATABASE": str(database_path),
                "SMTP_HOST": None,
                "SMTP_FROM": None,
            }
        )
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def csrf(self, client=None) -> str:
        response = (client or self.client).get("/api/csrf")
        self.assertEqual(response.status_code, 200)
        return response.json["csrf_token"]

    def post_json(self, path: str, body: dict, client=None, method: str = "POST"):
        test_client = client or self.client
        token = self.csrf(test_client)
        return test_client.open(
            path,
            method=method,
            json=body,
            headers={"X-CSRFToken": token},
        )

    def register(self, email: str, client=None):
        return self.post_json(
            "/api/register",
            {
                "full_name": "Test User",
                "email": email,
                "password": "research12345",
            },
            client,
        )

    def test_registration_login_session_and_dashboard(self) -> None:
        missing_csrf = self.client.post(
            "/api/register",
            json={"full_name": "Test User", "email": "a@example.org", "password": "research12345"},
        )
        self.assertEqual(missing_csrf.status_code, 400)
        registered = self.register("A@example.org")
        self.assertEqual(registered.status_code, 201)
        self.assertTrue(self.client.get("/api/dashboard").json["user"]["full_name"])
        self.assertEqual(self.register("a@example.org").status_code, 409)

        with connect(self.app.config["DATABASE"]) as connection:
            row = connection.execute(
                "SELECT password_hash FROM users WHERE email = ?", ("a@example.org",)
            ).fetchone()
        self.assertNotEqual(row["password_hash"], "research12345")
        self.assertTrue(check_password_hash(row["password_hash"], "research12345"))

        self.assertEqual(
            self.post_json(
                "/api/logout", {}, method="POST"
            ).status_code,
            200,
        )
        self.assertEqual(self.client.get("/api/dashboard").status_code, 401)
        login = self.post_json(
            "/api/login",
            {"email": "a@example.org", "password": "research12345"},
        )
        self.assertEqual(login.status_code, 200)
        self.assertEqual(self.client.get("/api/dashboard").status_code, 200)
        cookie = login.headers.get("Set-Cookie", "")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)

    def test_prediction_records_are_isolated_and_report_is_pdf(self) -> None:
        self.assertEqual(self.register("owner@example.org").status_code, 201)
        features = valid_features()
        result = {
            "prediction": 1,
            "label": "Higher model-estimated likelihood of disease presence",
            "positive_probability": 0.75,
            "model_name": "test_model",
            "target_mapping": "num == 0 -> 0; num in 1..4 -> 1",
        }
        explanation = {
            "base_value": 0.5,
            "output": "probability",
            "contributions": [
                {"feature": feature, "value": features[feature], "contribution": 0.1}
                for feature in FEATURES
            ],
            "feature_importance": [
                {"feature": feature, "importance": 0.1} for feature in FEATURES
            ],
        }
        with connect(self.app.config["DATABASE"]) as connection:
            cursor = connection.execute(
                "INSERT INTO predictions (user_id, features_json, result_json, explanation_json) "
                "VALUES (?, ?, ?, ?)",
                (
                    1,
                    json.dumps(features),
                    json.dumps(result),
                    json.dumps(explanation),
                ),
            )
            prediction_id = cursor.lastrowid

        owner_detail = self.client.get(f"/api/history/{prediction_id}")
        self.assertEqual(owner_detail.status_code, 200)
        self.assertEqual(len(owner_detail.json["explanation"]["contributions"]), 13)
        pdf = self.post_json("/api/report", {"prediction_id": prediction_id})
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.mimetype, "application/pdf")
        self.assertTrue(pdf.data.startswith(b"%PDF"))

        other_client = self.app.test_client()
        self.assertEqual(self.register("other@example.org", other_client).status_code, 201)
        self.assertEqual(other_client.get("/api/history").json["predictions"], [])
        self.assertEqual(other_client.get(f"/api/history/{prediction_id}").status_code, 404)
        self.assertEqual(
            self.post_json(
                f"/api/history/{prediction_id}",
                {},
                other_client,
                method="DELETE",
            ).status_code,
            404,
        )
        self.assertEqual(
            self.post_json(
                "/api/report", {"prediction_id": prediction_id}, other_client
            ).status_code,
            404,
        )

        self.assertEqual(
            self.post_json(
                f"/api/history/{prediction_id}", {}, method="DELETE"
            ).status_code,
            200,
        )
        self.assertEqual(self.client.get(f"/api/history/{prediction_id}").status_code, 404)

    def test_dataset_mapping_and_saved_model_shap(self) -> None:
        self.assertTrue(DATASET_PATH.is_file())
        features, target, summary = load_dataset()
        self.assertEqual(len(features.columns), 13)
        self.assertEqual(len(features), 303)
        self.assertEqual(set(target.unique()), {0, 1})
        self.assertEqual(target.sum(), summary["positive_class_rows"])
        self.assertTrue(MODEL_PATH.is_file())
        example = validate_features(valid_features())
        predicted_class, probability, artifact = predict(example)
        explanation = explain_prediction(artifact, example)
        self.assertIn(predicted_class, (0, 1))
        self.assertIsNotNone(probability)
        self.assertEqual(len(explanation["contributions"]), 13)
        self.assertEqual(len(explanation["feature_importance"]), 13)
        self.assertTrue(all(item["feature"] in FEATURES for item in explanation["contributions"]))

    def test_prediction_explanation_history_and_download_api(self) -> None:
        self.assertEqual(self.register("prediction@example.org").status_code, 201)
        invalid = self.post_json(
            "/api/predict", {**valid_features(), "thal": 4}
        )
        self.assertEqual(invalid.status_code, 400)
        missing = {key: value for key, value in valid_features().items() if key != "thal"}
        self.assertEqual(self.post_json("/api/predict", missing).status_code, 400)
        non_finite = {**valid_features(), "oldpeak": float("nan")}
        self.assertEqual(self.post_json("/api/predict", non_finite).status_code, 400)
        response = self.post_json("/api/predict", valid_features())
        self.assertEqual(response.status_code, 201)
        self.assertIn(response.json["result"]["prediction"], (0, 1))
        self.assertEqual(len(response.json["explanation"]["contributions"]), 13)
        prediction_id = response.json["prediction_id"]
        self.assertEqual(self.client.get("/api/history").json["predictions"][0]["id"], prediction_id)
        self.assertEqual(self.client.get("/api/dashboard").json["total_predictions"], 1)

        input_explanation = self.post_json(
            "/api/explain", {"features": valid_features()}
        )
        self.assertEqual(input_explanation.status_code, 200)
        self.assertEqual(
            input_explanation.json["result"]["prediction"],
            response.json["result"]["prediction"],
        )
        self.assertEqual(len(input_explanation.json["explanation"]["contributions"]), 13)
        explanation = self.post_json(
            "/api/explain", {"prediction_id": prediction_id}
        )
        self.assertEqual(explanation.status_code, 200)
        self.assertEqual(
            explanation.json["result"]["prediction"],
            response.json["result"]["prediction"],
        )
        report = self.post_json("/api/report", {"prediction_id": prediction_id})
        self.assertEqual(report.status_code, 200)
        self.assertTrue(report.data.startswith(b"%PDF"))
        self.assertEqual(
            self.post_json(
                f"/api/history/{prediction_id}", {}, method="DELETE"
            ).status_code,
            200,
        )

    def test_password_reset_token_is_expiring_and_single_use(self) -> None:
        self.assertEqual(self.register("reset@example.org").status_code, 201)
        token = "test-one-time-reset-token"
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        expires_at = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
        with connect(self.app.config["DATABASE"]) as connection:
            connection.execute(
                "INSERT INTO password_resets (token_hash, user_id, expires_at) VALUES (?, ?, ?)",
                (token_hash, 1, expires_at),
            )
        response = self.post_json(
            "/api/reset-password",
            {"token": token, "password": "newResearchPassword123"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            self.post_json(
                "/api/reset-password",
                {"token": token, "password": "anotherPassword123"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.post_json(
                "/api/login",
                {"email": "reset@example.org", "password": "newResearchPassword123"},
            ).status_code,
            200,
        )

    def test_public_pages_and_protected_redirects(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        home.close()
        about = self.client.get("/about")
        self.assertEqual(about.status_code, 200)
        about.close()
        for path in ("/login", "/register", "/forgot-password", "/reset-password"):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200, path)
            response.close()
        self.assertEqual(self.client.get("/dashboard").status_code, 302)
        self.assertEqual(self.client.get("/prediction").status_code, 302)
        self.assertEqual(self.client.get("/api/health").json["status"], "ok")

    def test_api_validation_unauthorized_access_and_sql_injection(self) -> None:
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(health.headers["Cache-Control"], "no-store")

        for path, method in (
            ("/api/dashboard", "GET"),
            ("/api/history", "GET"),
            ("/api/history/1", "GET"),
        ):
            response = self.client.open(path, method=method)
            self.assertEqual(response.status_code, 401, f"{method} {path}")
        self.assertEqual(
            self.post_json("/api/history/1", {}, method="DELETE").status_code,
            401,
        )

        for path, body in (
            ("/api/logout", {}),
            ("/api/predict", valid_features()),
            ("/api/explain", {"prediction_id": 1}),
            ("/api/report", {"prediction_id": 1}),
        ):
            response = self.post_json(path, body)
            self.assertEqual(response.status_code, 401, path)

        token = self.csrf()
        wrong_content_type = self.client.post(
            "/api/login",
            data='{"email":"person@example.org"}',
            content_type="text/plain",
            headers={"X-CSRFToken": token},
        )
        self.assertEqual(wrong_content_type.status_code, 400)
        self.assertIn("application/json", wrong_content_type.json["error"])
        self.assertEqual(
            self.post_json(
                "/api/register",
                {"full_name": "Test", "email": "not-an-email", "password": "research12345"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.post_json(
                "/api/login",
                {"email": "' OR 1=1 --", "password": "research12345"},
            ).status_code,
            401,
        )
        reset_unavailable = self.post_json(
            "/api/forgot-password", {"email": "person@example.org"}
        )
        self.assertEqual(reset_unavailable.status_code, 503)
        self.assertIn("unavailable", reset_unavailable.json["error"])
        self.assertNotIn("research12345", reset_unavailable.json["error"])

        self.assertEqual(self.register("validation@example.org").status_code, 201)
        missing_feature = self.post_json(
            "/api/predict",
            {key: value for key, value in valid_features().items() if key != "thal"},
        )
        self.assertEqual(missing_feature.status_code, 400)
        invalid_explanation = self.post_json("/api/explain", {"features": []})
        self.assertEqual(invalid_explanation.status_code, 400)


if __name__ == "__main__":
    unittest.main()
