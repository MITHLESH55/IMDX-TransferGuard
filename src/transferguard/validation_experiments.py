from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .calibration import fit_calibrator, apply_calibrator, evaluate_probabilities
from .data_audit import POST_COMPLETION_LEAKAGE, TARGET
from .decision_engine import (
    COST_FALSE_ALARM,
    COST_HUMAN_REVIEW,
    COST_MISSED_FAILURE,
    DECISION_THRESHOLD,
    make_decisions,
)
from .modeling import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    FEATURE_COLUMNS,
    build_models,
)
from .ood import fit_ood_reference, detect_ood
from .validation import (
    temporal_split,
    chronological_train_validation_split,
    tenant_holdout_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
REPORT_DIR = ROOT / "reports"


def split_calibration_data(train_df, split_name):
    if split_name == "temporal":
        return chronological_train_validation_split(
            train_df,
            validation_fraction=0.20,
        )

    if split_name == "random_comparison":
        return train_test_split(
            train_df,
            test_size=0.20,
            random_state=43,
            stratify=train_df[TARGET],
        )

    if split_name == "tenant_held_out":
        return tenant_holdout_split(
            train_df,
            test_fraction=0.20,
            random_state=43,
        )

    raise ValueError(f"Unknown split strategy: {split_name}")


def evaluate_calibrated(
    model,
    calibrator,
    X_validation,
    y_validation,
    ood_flags,
    split_name,
    model_name,
):
    raw_probabilities = model.predict_proba(X_validation)[:, 1]

    probabilities = apply_calibrator(
        "sigmoid",
        calibrator,
        raw_probabilities,
    )

    probability_metrics = evaluate_probabilities(
        y_validation,
        probabilities,
    )

    decisions = np.asarray(
        make_decisions(probabilities, ood_flags),
        dtype=int,
    )

    false_alarms = int(
        ((decisions == 1) & (y_validation == 0)).sum()
    )
    missed_failures = int(
        ((decisions == 0) & (y_validation == 1)).sum()
    )
    reviews = int((decisions == -1).sum())
    alerts = int((decisions == 1).sum())

    realized_cost = (
        false_alarms * COST_FALSE_ALARM
        + missed_failures * COST_MISSED_FAILURE
        + reviews * COST_HUMAN_REVIEW
    )

    expected_costs = np.where(
        decisions == 1,
        COST_FALSE_ALARM * (1 - probabilities),
        np.where(
            decisions == 0,
            COST_MISSED_FAILURE * probabilities,
            COST_HUMAN_REVIEW,
        ),
    )

    return {
        "split": split_name,
        "model": model_name,
        "calibration": "sigmoid",
        "rows": len(y_validation),
        "failure_rate": float(y_validation.mean()),
        "accuracy_at_50": float(
            accuracy_score(
                y_validation,
                (probabilities >= 0.5).astype(int),
            )
        ),
        **probability_metrics,
        "decision_threshold": DECISION_THRESHOLD,
        "alert_rate": alerts / len(y_validation),
        "review_rate": reviews / len(y_validation),
        "false_alarms": false_alarms,
        "missed_failures": missed_failures,
        "realized_cost_per_job": realized_cost / len(y_validation),
        "expected_cost_per_job": float(expected_costs.mean()),
    }


def run_valid_feature_experiments(development):
    results = []

    temporal_train, temporal_validation = (
        chronological_train_validation_split(
            development,
            validation_fraction=0.20,
        )
    )

    random_train, random_validation = train_test_split(
        development,
        test_size=0.20,
        random_state=42,
        stratify=development[TARGET],
    )

    tenant_train, tenant_validation = tenant_holdout_split(
        development,
        test_fraction=0.20,
        random_state=42,
    )

    splits = {
        "temporal": (temporal_train, temporal_validation),
        "random_comparison": (random_train, random_validation),
        "tenant_held_out": (tenant_train, tenant_validation),
    }

    for split_name, (train_df, validation_df) in splits.items():
        fit_df, calibration_df = split_calibration_data(
            train_df,
            split_name,
        )

        X_fit = fit_df[FEATURE_COLUMNS]
        y_fit = fit_df[TARGET].astype(int)

        X_cal = calibration_df[FEATURE_COLUMNS]
        y_cal = calibration_df[TARGET].astype(int)

        X_validation = validation_df[FEATURE_COLUMNS]
        y_validation = validation_df[TARGET].astype(int).to_numpy()

        print(
            f"\n{split_name}: "
            f"{len(fit_df)} fit / "
            f"{len(calibration_df)} calibration / "
            f"{len(validation_df)} validation"
        )

        ood_reference = fit_ood_reference(X_fit)
        ood_flags = detect_ood(
            X_validation,
            ood_reference,
        ).to_numpy()

        for model_name, model in build_models().items():
            print(f"Training {model_name}...")

            model.fit(X_fit, y_fit)

            calibration_probabilities = (
                model.predict_proba(X_cal)[:, 1]
            )

            calibrator = fit_calibrator(
                "sigmoid",
                calibration_probabilities,
                y_cal,
            )

            row = evaluate_calibrated(
                model,
                calibrator,
                X_validation,
                y_validation,
                ood_flags,
                split_name,
                model_name,
            )

            results.append(row)

            print(
                f"  ROC-AUC={row['roc_auc']:.4f}, "
                f"PR-AUC={row['pr_auc']:.4f}, "
                f"Brier={row['brier_score']:.4f}, "
                f"alert={row['alert_rate']:.2%}, "
                f"review={row['review_rate']:.2%}, "
                f"cost/job={row['realized_cost_per_job']:.4f}"
            )

    return results, temporal_train, temporal_validation


def run_leakage_diagnostic(train_df, validation_df):
    print("\nRunning intentionally leaky diagnostic...")

    leaky_columns = list(POST_COMPLETION_LEAKAGE)

    categorical = ["error_code"]
    numerical = [
        "actual_duration_s",
        "retry_count",
        "partial_bytes_transferred",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numerical,
            ),
        ]
    )

    leaky_model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(max_iter=1000, random_state=42),
        ),
    ])

    leaky_model.fit(
        train_df[leaky_columns],
        train_df[TARGET].astype(int),
    )

    y_validation = validation_df[TARGET].astype(int)
    probabilities = leaky_model.predict_proba(
        validation_df[leaky_columns]
    )[:, 1]

    row = {
        "split": "temporal_leaky_diagnostic_DO_NOT_DEPLOY",
        "model": "logistic_regression_with_post_completion_fields",
        "calibration": "none_diagnostic_only",
        "rows": len(y_validation),
        "failure_rate": float(y_validation.mean()),
        "accuracy_at_50": accuracy_score(
            y_validation,
            (probabilities >= 0.5).astype(int),
        ),
        "roc_auc": roc_auc_score(y_validation, probabilities),
        "pr_auc": average_precision_score(
            y_validation,
            probabilities,
        ),
        "brier_score": brier_score_loss(
            y_validation,
            probabilities,
        ),
        "decision_threshold": np.nan,
        "alert_rate": np.nan,
        "review_rate": np.nan,
        "false_alarms": np.nan,
        "missed_failures": np.nan,
        "realized_cost_per_job": np.nan,
        "expected_cost_per_job": np.nan,
    }

    print(
        f"Leaky diagnostic ROC-AUC={row['roc_auc']:.4f}, "
        f"PR-AUC={row['pr_auc']:.4f}, "
        f"Brier={row['brier_score']:.4f}"
    )
    print("This result is diagnostic only and must not guide deployment.")

    return row


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)

    development, final_holdout = temporal_split(
        df,
        test_fraction=0.20,
    )

    print(f"Development rows: {len(development)}")
    print(f"Untouched final holdout rows: {len(final_holdout)}")

    results, temporal_train, temporal_validation = (
        run_valid_feature_experiments(development)
    )

    leaky_result = run_leakage_diagnostic(
        temporal_train,
        temporal_validation,
    )
    results.append(leaky_result)

    results_df = pd.DataFrame(results)

    output_path = REPORT_DIR / "validation_strategy_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== VALIDATION STRATEGY COMPARISON ==========")

    columns = [
        "split",
        "model",
        "roc_auc",
        "pr_auc",
        "brier_score",
        "alert_rate",
        "review_rate",
        "realized_cost_per_job",
    ]

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nSaved report: {output_path}")
    print(
        "Final chronological holdout was reserved and not used "
        "in these experiments."
    )


if __name__ == "__main__":
    main()
