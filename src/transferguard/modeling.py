
from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from lightgbm import LGBMClassifier

from .validation import validate_feature_columns


CATEGORICAL_FEATURES = [
    "tenant_id",
    "file_type",
    "protocol",
    "source",
    "region",
]

NUMERICAL_FEATURES = [
    "size_mb",
    "hour_of_day",
    "day_of_week",
    "concurrent_jobs",
    "queue_depth",
    "dest_latency_ms",
    "chunk_size_mb",
    "quota_warning",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing for categorical and numerical features."""

    validate_feature_columns(FEATURE_COLUMNS)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_models() -> dict[str, Pipeline]:
    """Create the three candidate classification pipelines."""

    models = {
        "dummy": DummyClassifier(strategy="prior"),

        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),

        "lightgbm": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        ),
    }

    pipelines = {}

    for name, model in models.items():
        pipelines[name] = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", model),
            ]
        )

    return pipelines
