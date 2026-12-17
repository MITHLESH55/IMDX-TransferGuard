
import joblib
import pandas as pd

from sklearn.metrics import average_precision_score

from .modeling import FEATURE_COLUMNS
from .validation import temporal_split


def main():
    df = pd.read_csv("data/train.csv")
    _, test = temporal_split(df)

    X_test = test[FEATURE_COLUMNS]
    y_test = test["failed"]

    for name in ["logistic_regression", "lightgbm"]:
        model = joblib.load(f"artifacts/{name}.joblib")
        probabilities = model.predict_proba(X_test)[:, 1]

        results = pd.DataFrame({
            "actual": y_test.to_numpy(),
            "probability": probabilities,
        })

        print(f"\n{'=' * 45}")
        print(f"MODEL: {name}")
        print(f"{'=' * 45}")

        print("\nProbability by actual outcome:")
        print(
            results.groupby("actual")["probability"]
            .agg(["count", "mean", "median", "min", "max"])
            .round(4)
        )

        print(
            "\nAverage precision:",
            round(average_precision_score(y_test, probabilities), 4),
        )


if __name__ == "__main__":
    main()
