from __future__ import annotations

import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


from .data_audit import (
    ID_COLUMN,
    KNOWN_AT_START,
    POST_COMPLETION_LEAKAGE,
    TARGET,
    TIME_COLUMN,
)


def validate_feature_columns(feature_columns: list[str]) -> None:
    """Reject identifiers, target and post-completion leakage fields."""

    forbidden = set(POST_COMPLETION_LEAKAGE + [ID_COLUMN, TARGET])
    invalid = forbidden.intersection(feature_columns)

    if invalid:
        raise ValueError(
            f"Forbidden columns used as features: {sorted(invalid)}"
        )

    unknown = set(feature_columns) - set(KNOWN_AT_START)

    if unknown:
        raise ValueError(
            f"Unknown prediction-time features: {sorted(unknown)}"
        )


def temporal_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically: older records train, newer records test."""

    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    required = [TIME_COLUMN, TARGET]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    timestamps = pd.to_datetime(df[TIME_COLUMN], errors="coerce", utc=True)

    if timestamps.isna().any():
        raise ValueError("Invalid or missing job start timestamps found.")

    ordered = df.copy()
    ordered[TIME_COLUMN] = timestamps
    ordered = ordered.sort_values(TIME_COLUMN).reset_index(drop=True)

    split_index = int(len(ordered) * (1 - test_fraction))

    if split_index == 0 or split_index == len(ordered):
        raise ValueError("Not enough rows for the requested split.")

    train = ordered.iloc[:split_index].copy()
    test = ordered.iloc[split_index:].copy()

    if train[TIME_COLUMN].max() > test[TIME_COLUMN].min():
        raise ValueError("Temporal split contains overlapping time periods.")

    return train, test



def tenant_holdout_split(
    df: pd.DataFrame,
    test_fraction: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep entire tenants separate between training and testing."""

    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")

    required = ["tenant_id", TARGET]
    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df["tenant_id"].isna().any():
        raise ValueError("Missing tenant IDs found.")

    if df["tenant_id"].nunique() < 2:
        raise ValueError("At least two tenants are required.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=random_state,
    )

    train_indices, test_indices = next(
        splitter.split(df, df[TARGET], groups=df["tenant_id"])
    )

    train = df.iloc[train_indices].copy()
    test = df.iloc[test_indices].copy()

    train_tenants = set(train["tenant_id"])
    test_tenants = set(test["tenant_id"])

    if train_tenants.intersection(test_tenants):
        raise ValueError("Tenant leakage detected between train and test.")

    return train, test



def chronological_train_validation_split(
    df: pd.DataFrame,
    validation_fraction: float = 0.20,
):
    """Split data chronologically into model-training and validation sets."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    sorted_df = df.copy()
    sorted_df["job_start_ts"] = pd.to_datetime(
        sorted_df["job_start_ts"],
        utc=True,
        errors="raise",
    )
    sorted_df = sorted_df.sort_values("job_start_ts")

    split_index = int(len(sorted_df) * (1 - validation_fraction))

    if split_index == 0 or split_index == len(sorted_df):
        raise ValueError("Not enough rows for the requested split.")

    train_part = sorted_df.iloc[:split_index].copy()
    validation_part = sorted_df.iloc[split_index:].copy()

    return train_part, validation_part