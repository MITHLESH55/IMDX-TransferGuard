
from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .modeling import FEATURE_COLUMNS, build_models
from .validation import (
    temporal_split,
    chronological_train_validation_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"


def evaluate_model(model, X_val, y_val):
    """Evaluate a fitted model on the validation set."""

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "pr_auc": average_precision_score(y_val, probabilities),
        "brier_score": brier_score_loss(y_val, probabilities),
    }


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Creating chronological splits...")
    development_df, final_test_df = temporal_split(
        df, test_fraction=0.20
    )

    train_df, validation_df = chronological_train_validation_split(
        development_df,
        validation_fraction=0.20,
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["failed"].astype(int)

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df["failed"].astype(int)

    print(f"Training rows: {len(X_train)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Final test rows reserved: {len(final_test_df)}")
    print(f"Training failure rate: {y_train.mean():.2%}")
    print(f"Validation failure rate: {y_val.mean():.2%}")

    results = []
    models = build_models()

    for name, model in models.items():
        print(f"\nTraining {name}...")

        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - start_time

        metrics = evaluate_model(model, X_val, y_val)
        metrics["model"] = name
        metrics["training_seconds"] = training_seconds

        results.append(metrics)

        model_path = ARTIFACT_DIR / f"{name}_candidate.joblib"
        joblib.dump(model, model_path)

        print(f"Training time: {training_seconds:.2f} seconds")
        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print(f"Saved candidate: {model_path}")

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "training_seconds",
        ]
    ]

    results_df = results_df.sort_values(
        "pr_auc", ascending=False
    )

    output_path = REPORT_DIR / "model_validation_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== VALIDATION MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
