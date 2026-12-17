
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import calibration_curve

from .modeling import FEATURE_COLUMNS
from .validation import (
    chronological_train_validation_split,
    temporal_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
ARTIFACT_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "reports"


def main():
    df = pd.read_csv(DATA_PATH)

    development_df, _ = temporal_split(df, test_fraction=0.20)

    _, validation_df = chronological_train_validation_split(
        development_df,
        validation_fraction=0.20,
    )

    X_val = validation_df[FEATURE_COLUMNS]
    y_val = validation_df["failed"].astype(int)

    combinations = [
        ("logistic_regression", "sigmoid"),
        ("logistic_regression", "isotonic"),
        ("lightgbm", "sigmoid"),
        ("lightgbm", "isotonic"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    bin_edges = [i / 10 for i in range(11)]

    for ax, (model_name, method) in zip(
        axes.flat, combinations
    ):
        artifact_path = (
            ARTIFACT_DIR
            / f"{model_name}_{method}_calibrated.joblib"
        )

        artifact = joblib.load(artifact_path)

        model = artifact["model"]
        calibrator = artifact["calibrator"]

        raw_probabilities = model.predict_proba(X_val)[:, 1]

        if method == "sigmoid":
            clipped = np.clip(
                raw_probabilities, 1e-6, 1 - 1e-6
            )

            logits = np.log(clipped / (1 - clipped))

            probabilities = calibrator.predict_proba(
                logits.reshape(-1, 1)
            )[:, 1]

        else:
            probabilities = calibrator.predict(
                raw_probabilities
            )

        bin_report = pd.DataFrame({
            "actual": y_val.to_numpy(),
            "probability": probabilities,
        })

        bin_report["bin"] = pd.cut(
            bin_report["probability"],
            bins=bin_edges,
            include_lowest=True,
        )

        print(f"\n{'=' * 65}")
        print(f"{model_name} - {method} bin statistics")
        print(f"{'=' * 65}")

        print(
            bin_report.groupby(
                "bin",
                observed=False,
            ).agg(
                jobs=("actual", "count"),
                predicted_probability=("probability", "mean"),
                actual_failure_rate=("actual", "mean"),
            ).round(4).to_string()
        )

        actual_frequency, mean_probability = calibration_curve(
            y_val,
            probabilities,
            n_bins=10,
            strategy="uniform",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            label="Perfect calibration",
        )

        ax.plot(
            mean_probability,
            actual_frequency,
            marker="o",
            label="Model calibration",
        )

        ax.set_title(f"{model_name} - {method}")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Actual failure frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend()

    fig.suptitle("TransferGuard Probability Reliability")
    fig.tight_layout()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = REPORT_DIR / "reliability_diagrams.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    print(f"\nReliability diagrams saved to: {output_path}")


if __name__ == "__main__":
    main()
