
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from .modeling import FEATURE_COLUMNS, build_models
from .ood import fit_ood_reference
from .validation import (
    chronological_train_validation_split,
    temporal_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"


def expected_calibration_error(
    y_true,
    probabilities,
    n_bins=10,
):
    """Calculate weighted Expected Calibration Error."""

    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(
        probabilities,
        bin_edges[1:-1],
    )

    ece = 0.0

    for bin_number in range(n_bins):
        mask = bin_indices == bin_number

        if not np.any(mask):
            continue

        average_confidence = probabilities[mask].mean()
        actual_frequency = y_true[mask].mean()

        bin_weight = mask.mean()

        ece += bin_weight * abs(
            average_confidence - actual_frequency
        )

    return float(ece)


def fit_calibrator(method, probabilities, y_true):
    """Fit a calibration method on separate calibration data."""

    probabilities = np.asarray(probabilities).reshape(-1)
    y_true = np.asarray(y_true).reshape(-1)

    if method == "sigmoid":
        epsilon = 1e-6

        clipped = np.clip(
            probabilities,
            epsilon,
            1 - epsilon,
        )

        logits = np.log(clipped / (1 - clipped))

        calibrator = LogisticRegression(
            max_iter=1000,
            random_state=42,
        )

        calibrator.fit(logits.reshape(-1, 1), y_true)

        return calibrator

    if method == "isotonic":
        calibrator = IsotonicRegression(
            out_of_bounds="clip",
        )

        calibrator.fit(probabilities, y_true)

        return calibrator

    raise ValueError(f"Unknown calibration method: {method}")


def apply_calibrator(method, calibrator, probabilities):
    """Apply a fitted calibrator to predicted probabilities."""

    probabilities = np.asarray(probabilities).reshape(-1)

    if method == "sigmoid":
        epsilon = 1e-6

        clipped = np.clip(
            probabilities,
            epsilon,
            1 - epsilon,
        )

        logits = np.log(clipped / (1 - clipped))

        return calibrator.predict_proba(
            logits.reshape(-1, 1)
        )[:, 1]

    if method == "isotonic":
        return calibrator.predict(probabilities)

    raise ValueError(f"Unknown calibration method: {method}")


def evaluate_probabilities(y_true, probabilities):
    """Evaluate probability quality and ranking performance."""

    return {
        "brier_score": brier_score_loss(
            y_true, probabilities
        ),
        "ece": expected_calibration_error(
            y_true, probabilities
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
    }


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    development_df, final_test_df = temporal_split(
        df,
        test_fraction=0.20,
    )

    fit_cal_df, validation_df = (
        chronological_train_validation_split(
            development_df,
            validation_fraction=0.20,
        )
    )

    fit_df, calibration_df = (
        chronological_train_validation_split(
            fit_cal_df,
            validation_fraction=0.20,
        )
    )

    X_fit = fit_df[FEATURE_COLUMNS]
    y_fit = fit_df["failed"].astype(int)

    X_cal = calibration_df[FEATURE_COLUMNS]
    y_cal = calibration_df["failed"].astype(int)

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df["failed"].astype(int)

    print(f"Model fitting rows: {len(X_fit)}")
    print(f"Calibration rows: {len(X_cal)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Final test rows reserved: {len(final_test_df)}")

    # Fit the OOD reference using training data only.
    print("\nFitting OOD reference on training data...")

    ood_reference = fit_ood_reference(X_fit)

    print("OOD reference created successfully.")

    results = []

    for model_name, model in build_models().items():
        print(f"\nTraining {model_name}...")

        start_time = time.perf_counter()
        model.fit(X_fit, y_fit)
        training_seconds = time.perf_counter() - start_time

        # Store a training-only baseline for local explanations.
        preprocessor = model.named_steps["preprocessor"]
        transformed_fit = preprocessor.transform(X_fit)

        explanation_baseline = np.asarray(
            transformed_fit.mean(axis=0)
        ).reshape(-1)

        transformed_feature_names = list(
            preprocessor.get_feature_names_out()
        )

        calibration_scores = model.predict_proba(X_cal)[:, 1]
        validation_scores = model.predict_proba(X_val)[:, 1]

        for method in ["sigmoid", "isotonic"]:
            calibrator = fit_calibrator(
                method,
                calibration_scores,
                y_cal,
            )

            calibrated_probabilities = apply_calibrator(
                method,
                calibrator,
                validation_scores,
            )

            metrics = evaluate_probabilities(
                y_val,
                calibrated_probabilities,
            )

            metrics["model"] = model_name
            metrics["calibration"] = method
            metrics["training_seconds"] = training_seconds

            results.append(metrics)

            # Save the model, calibrator, and training-only
            # OOD reference together.
            artifact = {
                "model": model,
                "calibrator": calibrator,
                "calibration_method": method,
                "feature_columns": FEATURE_COLUMNS,
                "ood_reference": ood_reference,
                "explanation_baseline": explanation_baseline,
                "transformed_feature_names": transformed_feature_names,
                "model_version": f"{model_name}-{method}-v1",
            }

            artifact_path = (
                ARTIFACT_DIR
                / f"{model_name}_{method}_calibrated.joblib"
            )

            joblib.dump(artifact, artifact_path)

            print(
                f"{method}: "
                f"Brier={metrics['brier_score']:.4f}, "
                f"ECE={metrics['ece']:.4f}, "
                f"PR-AUC={metrics['pr_auc']:.4f}, "
                f"ROC-AUC={metrics['roc_auc']:.4f}"
            )

            print(f"Saved: {artifact_path}")

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "calibration",
            "brier_score",
            "ece",
            "pr_auc",
            "roc_auc",
            "training_seconds",
        ]
    ]

    results_df = results_df.sort_values(
        ["brier_score", "ece"],
        ascending=True,
    )

    output_path = REPORT_DIR / "calibration_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== CALIBRATION COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
