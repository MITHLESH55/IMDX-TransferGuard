
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp

from src.transferguard.modeling import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS,
)

from src.transferguard.validation import (
    temporal_split,
    chronological_train_validation_split,
)


DATA_PATH = "data/train.csv"

REPORT_PATH = "reports/drift_report.csv"
PLOT_PATH = "reports/drift_psi.png"

EPSILON = 1e-6
PSI_BINS = 10


def classify_drift(psi: float) -> str:
    """Classify drift using practical PSI thresholds."""

    if psi < 0.10:
        return "LOW"

    if psi < 0.20:
        return "MODERATE"

    return "HIGH"


def calculate_psi(
    reference: pd.Series,
    current: pd.Series,
    categorical: bool = False,
    bins: int = PSI_BINS,
) -> float:
    """
    Calculate Population Stability Index.

    Numerical features use reference quantile bins.
    Categorical features use the union of categories.
    """

    reference = reference.dropna()
    current = current.dropna()

    if reference.empty or current.empty:
        raise ValueError(
            "Reference and current data must not be empty."
        )

    if categorical:
        reference = reference.astype(str)
        current = current.astype(str)

        categories = sorted(
            set(reference.unique())
            | set(current.unique())
        )

        reference_counts = (
            reference.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(dtype=float)
        )

        current_counts = (
            current.value_counts()
            .reindex(categories, fill_value=0)
            .to_numpy(dtype=float)
        )

    else:
        reference = pd.to_numeric(
            reference,
            errors="coerce",
        ).dropna()

        current = pd.to_numeric(
            current,
            errors="coerce",
        ).dropna()

        if reference.empty or current.empty:
            raise ValueError(
                "Numerical feature has no valid values."
            )

        quantiles = np.quantile(
            reference,
            np.linspace(0, 1, bins + 1),
        )

        internal_edges = np.unique(
            quantiles[1:-1]
        )

        reference_counts = np.histogram(
            reference,
            bins=np.concatenate(
                ([-np.inf], internal_edges, [np.inf])
            ),
        )[0].astype(float)

        current_counts = np.histogram(
            current,
            bins=np.concatenate(
                ([-np.inf], internal_edges, [np.inf])
            ),
        )[0].astype(float)

    reference_proportions = (
        reference_counts / reference_counts.sum()
    )

    current_proportions = (
        current_counts / current_counts.sum()
    )

    reference_proportions = np.clip(
        reference_proportions,
        EPSILON,
        None,
    )

    current_proportions = np.clip(
        current_proportions,
        EPSILON,
        None,
    )

    reference_proportions /= reference_proportions.sum()
    current_proportions /= current_proportions.sum()

    psi = np.sum(
        (current_proportions - reference_proportions)
        * np.log(
            current_proportions / reference_proportions
        )
    )

    return float(psi)


def calculate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate PSI and KS statistics for all model features."""

    missing_reference = (
        set(FEATURE_COLUMNS) - set(reference_df.columns)
    )

    missing_current = (
        set(FEATURE_COLUMNS) - set(current_df.columns)
    )

    if missing_reference or missing_current:
        raise ValueError(
            f"Missing reference columns: {sorted(missing_reference)}; "
            f"missing current columns: {sorted(missing_current)}"
        )

    rows = []

    for feature in CATEGORICAL_FEATURES:
        psi = calculate_psi(
            reference_df[feature],
            current_df[feature],
            categorical=True,
        )

        rows.append({
            "feature": feature,
            "feature_type": "categorical",
            "psi": psi,
            "drift_status": classify_drift(psi),
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "ks_significant": np.nan,
            "reference_count": len(reference_df),
            "current_count": len(current_df),
        })

    for feature in NUMERICAL_FEATURES:
        reference_values = pd.to_numeric(
            reference_df[feature],
            errors="coerce",
        ).dropna()

        current_values = pd.to_numeric(
            current_df[feature],
            errors="coerce",
        ).dropna()

        psi = calculate_psi(
            reference_values,
            current_values,
        )

        ks_result = ks_2samp(
            reference_values,
            current_values,
            alternative="two-sided",
        )

        rows.append({
            "feature": feature,
            "feature_type": "numerical",
            "psi": psi,
            "drift_status": classify_drift(psi),
            "ks_statistic": float(ks_result.statistic),
            "ks_p_value": float(ks_result.pvalue),
            "ks_significant": bool(ks_result.pvalue < 0.05),
            "reference_count": len(reference_values),
            "current_count": len(current_values),
        })

    report = pd.DataFrame(rows)

    return report.sort_values(
        "psi",
        ascending=False,
    ).reset_index(drop=True)


def main():
    print("Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    # Reconstruct the chronological partitions.
    development_df, _ = temporal_split(df)

    fit_cal_df, validation_df = (
        chronological_train_validation_split(
            development_df
        )
    )

    reference_df, _ = chronological_train_validation_split(
        fit_cal_df
    )

    current_df = validation_df

    print(
        f"Reference records: {len(reference_df)}"
    )

    print(
        f"Current records: {len(current_df)}"
    )

    print("\nCalculating feature drift...")

    report = calculate_drift_report(
        reference_df,
        current_df,
    )

    report.to_csv(
        REPORT_PATH,
        index=False,
    )

    # Generate PSI chart.
    plot_data = report.sort_values("psi")

    plt.figure(figsize=(10, 7))

    plt.barh(
        plot_data["feature"],
        plot_data["psi"],
    )

    plt.axvline(
        0.10,
        linestyle="--",
        label="Moderate drift threshold",
    )

    plt.axvline(
        0.20,
        linestyle=":",
        label="High drift threshold",
    )

    plt.xlabel("Population Stability Index")
    plt.ylabel("Feature")
    plt.title("Feature Drift Monitoring")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=150,
    )

    plt.close()

    print("\nDrift report:")
    print(
        report[
            [
                "feature",
                "psi",
                "drift_status",
                "ks_p_value",
            ]
        ].to_string(index=False)
    )

    print(f"\nCSV report: {REPORT_PATH}")
    print(f"Drift chart: {PLOT_PATH}")


if __name__ == "__main__":
    main()
