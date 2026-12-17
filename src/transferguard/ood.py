
from __future__ import annotations

import pandas as pd

from .modeling import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS,
)


def fit_ood_reference(X_train: pd.DataFrame) -> dict:
    """
    Learn the known input categories and numerical ranges
    from training data only.
    """

    missing_columns = set(FEATURE_COLUMNS) - set(X_train.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required features: {sorted(missing_columns)}"
        )

    reference = {
        "categorical_values": {},
        "numerical_ranges": {},
    }

    for column in CATEGORICAL_FEATURES:
        reference["categorical_values"][column] = set(
            X_train[column].dropna().astype(str).unique()
        )

    for column in NUMERICAL_FEATURES:
        values = pd.to_numeric(
            X_train[column],
            errors="coerce",
        ).dropna()

        if values.empty:
            raise ValueError(
                f"No valid training values for {column}"
            )

        reference["numerical_ranges"][column] = {
            "min": float(values.min()),
            "max": float(values.max()),
        }

    return reference


def detect_ood(
    X: pd.DataFrame,
    reference: dict,
) -> pd.Series:
    """
    Return True for rows containing unfamiliar
    categorical values or numerical values outside
    the training-data range.
    """

    missing_columns = set(FEATURE_COLUMNS) - set(X.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required features: {sorted(missing_columns)}"
        )

    ood_flags = pd.Series(False, index=X.index)

    for column in CATEGORICAL_FEATURES:
        known_values = reference["categorical_values"][column]

        unknown = (
            X[column].notna()
            & ~X[column].astype(str).isin(known_values)
        )

        ood_flags |= unknown

    for column in NUMERICAL_FEATURES:
        limits = reference["numerical_ranges"][column]

        values = pd.to_numeric(
            X[column],
            errors="coerce",
        )

        outside_range = (
            values.notna()
            & (
                (values < limits["min"])
                | (values > limits["max"])
            )
        )

        ood_flags |= outside_range

    return ood_flags
