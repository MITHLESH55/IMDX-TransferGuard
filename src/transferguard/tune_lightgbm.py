
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .modeling import FEATURE_COLUMNS, build_preprocessor
from .validation import (
    temporal_split,
    chronological_train_validation_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
REPORT_DIR = ROOT / "reports"


PARAMETER_CONFIGS = {
    "baseline": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
    },
    "smaller_tree": {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
    },
    "lower_learning_rate": {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 20,
    },
    "larger_tree": {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 40,
    },
}


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    print("Creating chronological development split...")
    development_df, final_test_df = temporal_split(
        df,
        test_fraction=0.20,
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
    print(f"Final holdout reserved: {len(final_test_df)}")

    results = []

    for config_name, parameters in PARAMETER_CONFIGS.items():
        print(f"\nTraining configuration: {config_name}")
        print(f"Parameters: {parameters}")

        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LGBMClassifier(
                        **parameters,
                        random_state=42,
                        verbosity=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_seconds = time.perf_counter() - start_time

        probabilities = model.predict_proba(X_val)[:, 1]

        metrics = {
            "configuration": config_name,
            **parameters,
            "roc_auc": roc_auc_score(y_val, probabilities),
            "pr_auc": average_precision_score(y_val, probabilities),
            "brier_score": brier_score_loss(y_val, probabilities),
            "training_seconds": round(training_seconds, 3),
        }

        results.append(metrics)

        print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"PR-AUC: {metrics['pr_auc']:.4f}")
        print(f"Brier score: {metrics['brier_score']:.4f}")
        print(f"Training time: {training_seconds:.2f} seconds")

    results_df = pd.DataFrame(results).sort_values(
        "pr_auc",
        ascending=False,
    )

    output_path = REPORT_DIR / "lightgbm_tuning_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== LIGHTGBM TUNING RESULTS ==========")
    print(results_df.round(4).to_string(index=False))
    print(f"\nResults saved to: {output_path}")

    best = results_df.iloc[0]
    print("\nBest configuration by validation PR-AUC:")
    print(best.to_string())


if __name__ == "__main__":
    main()
