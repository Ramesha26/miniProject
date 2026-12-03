"""Prepare the UCI Cleveland dataset and compare classification pipelines."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from model import CATEGORICAL_FEATURES, FEATURES, MODEL_PATH, NUMERIC_FEATURES

BACKEND_DIR = Path(__file__).resolve().parent
DATASET_PATH = BACKEND_DIR / "dataset" / "processed.cleveland.data"
EVALUATION_PATH = MODEL_PATH.with_name("evaluation.json")
DATASET_COLUMNS = (*FEATURES, "num")


def load_dataset(path: Path = DATASET_PATH) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Load raw UCI Cleveland data, clean missing values, and map target labels."""
    if not path.is_file():
        raise FileNotFoundError(
            f"UCI dataset not found at {path}. Run `python backend\\download_dataset.py`."
        )

    raw = pd.read_csv(path, header=None, names=DATASET_COLUMNS, na_values="?")
    if list(raw.columns) != list(DATASET_COLUMNS):
        raise ValueError("Dataset columns do not match the UCI Cleveland feature layout.")
    raw = raw.apply(pd.to_numeric, errors="coerce")
    raw = raw.drop_duplicates().reset_index(drop=True)
    if raw.empty:
        raise ValueError("The UCI dataset contains no usable rows.")
    if raw["num"].isna().any():
        raise ValueError("The dataset target column contains missing or invalid values.")
    if not set(raw["num"].unique()).issubset({0, 1, 2, 3, 4}):
        raise ValueError("Expected the Cleveland target `num` to be encoded from 0 to 4.")

    features = raw.loc[:, list(FEATURES)].copy()
    target = (raw["num"] > 0).astype(int)
    missing_by_feature = {
        feature: int(count)
        for feature, count in features.isna().sum().items()
        if count
    }
    return features, target, {
        "rows_after_duplicate_removal": int(len(raw)),
        "duplicate_rows_removed": int(len(pd.read_csv(path, header=None)) - len(raw)),
        "positive_class_rows": int(target.sum()),
        "negative_class_rows": int((target == 0).sum()),
        "missing_values_by_feature": missing_by_feature,
    }


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, Any]:
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "decision_tree": Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        class_weight="balanced", max_depth=5, random_state=42
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        min_samples_leaf=2,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "support_vector_machine": Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    CalibratedClassifierCV(
                        SVC(class_weight="balanced", random_state=42),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    features, target, dataset_summary = load_dataset()
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    evaluations: dict[str, dict[str, Any]] = {}
    candidates = build_models()
    for name, candidate in candidates.items():
        cv_f1 = cross_val_score(
            candidate, x_train, y_train, cv=cross_validation, scoring="f1"
        )
        holdout_pipeline = clone(candidate).fit(x_train, y_train)
        holdout_predictions = holdout_pipeline.predict(x_test)
        evaluations[name] = {
            "cross_validation_f1_mean": float(np.mean(cv_f1)),
            "cross_validation_f1_std": float(np.std(cv_f1)),
            "accuracy": float(accuracy_score(y_test, holdout_predictions)),
            "precision": float(precision_score(y_test, holdout_predictions, zero_division=0)),
            "recall": float(recall_score(y_test, holdout_predictions, zero_division=0)),
            "f1_score": float(f1_score(y_test, holdout_predictions, zero_division=0)),
            "confusion_matrix": confusion_matrix(
                y_test, holdout_predictions, labels=[0, 1]
            ).tolist(),
        }

    selected_name = max(
        evaluations,
        key=lambda name: (
            evaluations[name]["cross_validation_f1_mean"],
            evaluations[name]["f1_score"],
            evaluations[name]["accuracy"],
        ),
    )
    selected_pipeline = clone(candidates[selected_name]).fit(features, target)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "UCI Heart Disease (Cleveland processed subset)",
        "source": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "target_mapping": "num == 0 -> 0 (absence); num in 1..4 -> 1 (presence)",
        "training_rows": len(features),
        "duplicate_rows_removed": dataset_summary["duplicate_rows_removed"],
        "missing_values_by_feature": dataset_summary["missing_values_by_feature"],
        "holdout_size": len(y_test),
        "selection_metric": "five-fold training-set cross-validation F1, then holdout F1 and accuracy",
        "selected_model": selected_name,
        "models": evaluations,
    }
    joblib.dump(
        {
            "pipeline": selected_pipeline,
            "model_name": selected_name,
            "feature_names": FEATURES,
            "background": features.sample(
                min(30, len(features)), random_state=42
            ).reset_index(drop=True),
            "target_mapping": report["target_mapping"],
            "dataset_source": report["source"],
            "evaluation": report,
        },
        MODEL_PATH,
    )
    EVALUATION_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved evaluation: {EVALUATION_PATH}")


if __name__ == "__main__":
    main()
