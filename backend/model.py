"""Model loading, input validation, and prediction helpers."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent / "model" / "heart_model.joblib"

FEATURES = (
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
)

NUMERIC_FEATURES = ("age", "trestbps", "chol", "thalach", "oldpeak")
CATEGORICAL_FEATURES = (
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
)

# Encodings and ranges follow the UCI Cleveland processed dataset.
FEATURE_RANGES = {
    "age": (1, 120),
    "sex": (0, 1),
    "cp": (1, 4),
    "trestbps": (0, 400),
    "chol": (0, 1000),
    "fbs": (0, 1),
    "restecg": (0, 2),
    "thalach": (0, 300),
    "exang": (0, 1),
    "oldpeak": (-20, 20),
    "slope": (1, 3),
    "ca": (0, 3),
    "thal": (3, 7),
}
INTEGER_FEATURES = set(FEATURES) - {"oldpeak"}
VALID_CATEGORIES = {
    "thal": {3, 6, 7},
}


class ModelUnavailableError(RuntimeError):
    """Raised when a trained model is not available or cannot be used."""


def validate_features(payload: Any) -> pd.DataFrame:
    """Validate form values and return a one-row frame in model feature order."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        raise ValueError(f"Missing required feature(s): {', '.join(missing)}.")

    values: dict[str, float] = {}
    for feature in FEATURES:
        raw_value = payload[feature]
        if isinstance(raw_value, bool):
            raise ValueError(f"{feature} must be a number.")
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be a number.") from None
        if not np.isfinite(value):
            raise ValueError(f"{feature} must be finite.")
        if feature in INTEGER_FEATURES and not value.is_integer():
            raise ValueError(f"{feature} must be a whole number.")
        low, high = FEATURE_RANGES[feature]
        if not low <= value <= high:
            raise ValueError(f"{feature} must be between {low} and {high}.")
        allowed_values = VALID_CATEGORIES.get(feature)
        if allowed_values and int(value) not in allowed_values:
            choices = ", ".join(str(choice) for choice in sorted(allowed_values))
            raise ValueError(f"{feature} must use one of the dataset codes: {choices}.")
        values[feature] = value

    return pd.DataFrame([values], columns=FEATURES)


def load_model() -> dict[str, Any]:
    """Load a trained model artifact and its metadata."""
    if not MODEL_PATH.is_file():
        raise ModelUnavailableError(
            "The trained model is not available. Download the UCI dataset and "
            "run `python backend\\train_model.py`."
        )
    artifact = joblib.load(MODEL_PATH)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ModelUnavailableError(
            "The saved model artifact is incompatible. Retrain it with "
            "`python backend\\train_model.py`."
        )
    return artifact


def predict(features: pd.DataFrame) -> tuple[int, float | None, dict[str, Any]]:
    """Return predicted class, positive-class probability, and model artifact."""
    artifact = load_model()
    pipeline = artifact["pipeline"]
    try:
        predicted_class = int(pipeline.predict(features)[0])
        probability = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(features)[0]
            class_labels = list(pipeline.classes_)
            probability = float(probabilities[class_labels.index(1)])
    except (AttributeError, IndexError, ValueError) as error:
        raise ModelUnavailableError(
            "The saved model cannot process this feature set. Retrain it with "
            "`python backend\\train_model.py`."
        ) from error

    return predicted_class, probability, artifact
