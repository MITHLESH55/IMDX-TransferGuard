
from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse

from src.transferguard.validation import (
    temporal_split,
    chronological_train_validation_split,
)


DATA_PATH = "data/train.csv"
MODEL_PATH = (
    "artifacts/logistic_regression_sigmoid_calibrated.joblib"
)

GLOBAL_REPORT = "reports/shap_global_importance.csv"
LOCAL_REPORT = "reports/shap_local_explanations.csv"
PLOT_PATH = "reports/shap_global_importance.png"

BACKGROUND_SIZE = 200
EXPLANATION_SIZE = 100


def to_dense(matrix):
    """Convert sparse matrices to dense arrays when necessary."""
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def aggregate_feature_values(
    shap_values: np.ndarray,
    transformed_names: list[str],
    original_features: list[str],
) -> pd.DataFrame:
    """
    Combine one-hot encoded SHAP contributions
    under their original input feature names.
    """

    result = {}

    for feature in original_features:
        matching_indices = [
            index
            for index, name in enumerate(transformed_names)
            if (
                name == f"numerical__{feature}"
                or name.startswith(f"categorical__{feature}_")
            )
        ]

        if not matching_indices:
            continue

        result[feature] = shap_values[:, matching_indices].sum(axis=1)

    return pd.DataFrame(result)


def main():
    print("Loading model and dataset...")

    artifact = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    features = artifact["feature_columns"]

    # Reconstruct the same chronological training partitions.
    development_df, _ = temporal_split(df)
    fit_cal_df, validation_df = (
        chronological_train_validation_split(development_df)
    )
    fit_df, _ = chronological_train_validation_split(fit_cal_df)

    X_background = fit_df[features].sample(
        n=min(BACKGROUND_SIZE, len(fit_df)),
        random_state=42,
    )

    X_explain = validation_df[features].head(
        EXPLANATION_SIZE
    ).copy()

    pipeline = artifact["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    print("Transforming input features...")

    background_transformed = to_dense(
        preprocessor.transform(X_background)
    )

    explain_transformed = to_dense(
        preprocessor.transform(X_explain)
    )

    transformed_names = list(
        preprocessor.get_feature_names_out()
    )

    print("Calculating SHAP values...")

    explainer = shap.LinearExplainer(
        classifier,
        background_transformed,
    )

    explanation = explainer(
        explain_transformed
    )

    shap_values = np.asarray(explanation.values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    # Aggregate encoded feature contributions.
    aggregated = aggregate_feature_values(
        shap_values,
        transformed_names,
        features,
    )

    # Global feature importance.
    importance = (
        aggregated.abs()
        .mean()
        .sort_values(ascending=False)
        .rename("mean_absolute_shap")
        .reset_index()
    )

    importance.columns = [
        "feature",
        "mean_absolute_shap",
    ]

    importance.to_csv(
        GLOBAL_REPORT,
        index=False,
    )

    # Individual job explanations.
    raw_probabilities = pipeline.predict_proba(
        X_explain
    )[:, 1]

    calibrator = artifact["calibrator"]

    if artifact["calibration_method"] == "sigmoid":
        calibrated_probabilities = calibrator.predict_proba(
            np.log(
                np.clip(
                    raw_probabilities,
                    1e-6,
                    1 - 1e-6,
                )
                / (
                    1 - np.clip(
                        raw_probabilities,
                        1e-6,
                        1 - 1e-6,
                    )
                )
            ).reshape(-1, 1)
        )[:, 1]
    else:
        calibrated_probabilities = calibrator.predict(
            raw_probabilities
        )

    local_rows = []

    for row_index in range(len(X_explain)):
        contributions = aggregated.iloc[row_index]

        for feature, contribution in contributions.items():
            local_rows.append({
                "job_id": validation_df.iloc[row_index]["job_id"],
                "feature": feature,
                "shap_contribution_log_odds": float(
                    contribution
                ),
                "raw_model_probability": float(
                    raw_probabilities[row_index]
                ),
                "calibrated_probability": float(
                    calibrated_probabilities[row_index]
                ),
            })

    pd.DataFrame(local_rows).to_csv(
        LOCAL_REPORT,
        index=False,
    )

    # Global importance chart.
    plot_data = importance.sort_values(
        "mean_absolute_shap"
    )

    plt.figure(figsize=(10, 6))
    plt.barh(
        plot_data["feature"],
        plot_data["mean_absolute_shap"],
    )
    plt.xlabel("Mean absolute SHAP value (log-odds)")
    plt.ylabel("Input feature")
    plt.title("Global SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()

    print("\nSHAP analysis completed.")
    print("\nTop features:")
    print(importance.head(10).to_string(index=False))

    print(f"\nGlobal report: {GLOBAL_REPORT}")
    print(f"Local report: {LOCAL_REPORT}")
    print(f"Importance chart: {PLOT_PATH}")


if __name__ == "__main__":
    main()
