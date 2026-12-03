"""Model-compatible local SHAP explanations for individual predictions."""

from typing import Any

import numpy as np
import pandas as pd

from model import FEATURES


class ExplainabilityError(RuntimeError):
    """Raised when SHAP cannot explain a model prediction."""


def _positive_class_values(values: Any, positive_index: int) -> np.ndarray:
    if isinstance(values, list):
        return np.asarray(values[positive_index])[0].reshape(-1)
    array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[-1] == 2:
            return array[0, :, positive_index].reshape(-1)
        if array.shape[0] == 2:
            return array[positive_index, 0].reshape(-1)
    return array[0].reshape(-1)


def explain_prediction(
    artifact: dict[str, Any], features: pd.DataFrame
) -> dict[str, Any]:
    """Return per-original-feature SHAP contributions for the positive class."""
    try:
        import shap

        pipeline = artifact["pipeline"]
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps["classifier"]
        transformed = preprocessor.transform(features)
        background_frame = artifact.get("background")
        if background_frame is None:
            raise ValueError("The model artifact does not contain a SHAP background sample.")
        background = preprocessor.transform(background_frame)
        positive_index = list(estimator.classes_).index(1)
        model_name = artifact["model_name"]

        if model_name in {"random_forest", "decision_tree"}:
            explainer = shap.TreeExplainer(estimator)
            raw_values = explainer.shap_values(transformed)
            base_values = np.asarray(explainer.expected_value)
            base_value = float(base_values.reshape(-1)[positive_index]) if base_values.ndim else float(base_values)
            explanation_output = "model output units (tree SHAP)"
        elif model_name == "logistic_regression":
            explainer = shap.LinearExplainer(estimator, background)
            raw_values = explainer.shap_values(transformed)
            base_values = np.asarray(explainer.expected_value)
            base_value = float(base_values.reshape(-1)[positive_index]) if base_values.ndim else float(base_values)
            explanation_output = "positive-class log-odds"
        else:
            predict_positive = lambda matrix: estimator.predict_proba(matrix)[:, positive_index]
            explainer = shap.KernelExplainer(predict_positive, background[:30])
            raw_values = explainer.shap_values(transformed, nsamples=100)
            base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            explanation_output = "positive-class probability"

        transformed_contributions = _positive_class_values(raw_values, positive_index)
        transformed_names = preprocessor.get_feature_names_out()
        grouped: dict[str, float] = {feature: 0.0 for feature in FEATURES}
        for name, contribution in zip(transformed_names, transformed_contributions, strict=True):
            transformed_name = str(name).split("__", 1)[-1]
            for feature in FEATURES:
                if transformed_name == feature or transformed_name.startswith(f"{feature}_"):
                    grouped[feature] += float(contribution)
                    break

        contributions = [
            {"feature": feature, "value": float(features.iloc[0][feature]), "contribution": value}
            for feature, value in grouped.items()
        ]
        contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        importance = [
            {"feature": feature, "importance": float(abs(value))}
            for feature, value in grouped.items()
        ]
        importance.sort(key=lambda item: item["importance"], reverse=True)
        return {
            "base_value": base_value,
            "output": explanation_output,
            "contributions": contributions,
            "feature_importance": importance,
        }
    except Exception as error:
        raise ExplainabilityError("SHAP could not generate a compatible explanation.") from error
