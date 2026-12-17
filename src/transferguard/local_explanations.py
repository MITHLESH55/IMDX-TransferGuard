from __future__ import annotations

import numpy as np
from scipy import sparse


def explain_predictions(
    model,
    X,
    baseline,
    transformed_feature_names,
    original_features,
    top_n=3,
):
    """
    Calculate additive Logistic Regression contributions.

    Contributions are measured in model log-odds relative
    to the transformed training-data baseline.
    """

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    coefficients = classifier.coef_[0]
    transformed = preprocessor.transform(X)

    if sparse.issparse(transformed):
        transformed = transformed.toarray()

    baseline = np.asarray(baseline, dtype=float).reshape(-1)

    if (
        transformed.shape[1] != len(coefficients)
        or len(baseline) != len(coefficients)
        or len(transformed_feature_names) != len(coefficients)
    ):
        raise ValueError(
            "Explanation dimensions do not match model coefficients."
        )

    contributions = (
        transformed - baseline.reshape(1, -1)
    ) * coefficients.reshape(1, -1)

    results = []

    for row in contributions:
        grouped = {}

        for feature in original_features:
            matching_indices = [
                index
                for index, name in enumerate(transformed_feature_names)
                if (
                    name == f"numerical__{feature}"
                    or name.startswith(
                        f"categorical__{feature}_"
                    )
                )
            ]

            grouped[feature] = float(
                row[matching_indices].sum()
            ) if matching_indices else 0.0

        ranked = sorted(
            grouped.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]

        results.append([
            {
                "feature": feature,
                "contribution_log_odds": round(value, 6),
                "effect": (
                    "increases_risk"
                    if value > 0
                    else "decreases_risk"
                    if value < 0
                    else "neutral"
                ),
            }
            for feature, value in ranked
        ])

    return results
