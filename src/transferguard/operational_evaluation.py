from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from .calibration import (
    expected_calibration_error,
    fit_calibrator,
    apply_calibrator,
    evaluate_probabilities,
)
from .decision_engine import (
    COST_FALSE_ALARM,
    COST_HUMAN_REVIEW,
    COST_MISSED_FAILURE,
    DECISION_THRESHOLD,
    make_decisions,
)
from .modeling import FEATURE_COLUMNS, build_models
from .ood import fit_ood_reference, detect_ood
from .validation import (
    temporal_split,
    chronological_train_validation_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "train.csv"
REPORT_DIR = ROOT / "reports"


def evaluate_policy(y_true, probabilities, ood_flags):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    ood_flags = np.asarray(ood_flags, dtype=bool)

    decisions = np.asarray(
        make_decisions(probabilities, ood_flags),
        dtype=int,
    )

    false_alarms = int(
        ((decisions == 1) & (y_true == 0)).sum()
    )
    missed_failures = int(
        ((decisions == 0) & (y_true == 1)).sum()
    )
    reviews = int((decisions == -1).sum())
    alerts = int((decisions == 1).sum())
    no_alerts = int((decisions == 0).sum())

    realized_cost = (
        false_alarms * COST_FALSE_ALARM
        + missed_failures * COST_MISSED_FAILURE
        + reviews * COST_HUMAN_REVIEW
    )

    expected_costs = []

    for probability, decision in zip(probabilities, decisions):
        if decision == 1:
            expected_costs.append(
                COST_FALSE_ALARM * (1 - probability)
            )
        elif decision == 0:
            expected_costs.append(
                COST_MISSED_FAILURE * probability
            )
        else:
            expected_costs.append(COST_HUMAN_REVIEW)

    return {
        "decision_threshold": DECISION_THRESHOLD,
        "jobs": len(y_true),
        "alert_count": alerts,
        "alert_rate": alerts / len(y_true),
        "no_alert_count": no_alerts,
        "no_alert_rate": no_alerts / len(y_true),
        "review_count": reviews,
        "review_rate": reviews / len(y_true),
        "false_alarms": false_alarms,
        "missed_failures": missed_failures,
        "realized_total_cost": realized_cost,
        "realized_cost_per_job": realized_cost / len(y_true),
        "expected_cost_per_job": float(
            np.mean(expected_costs)
        ),
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    development, final_holdout = temporal_split(
        df,
        test_fraction=0.20,
    )

    fit_cal_df, validation_df = (
        chronological_train_validation_split(
            development,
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
    y_val = validation_df["failed"].astype(int).to_numpy()

    print(f"Model fitting rows: {len(X_fit)}")
    print(f"Calibration rows: {len(X_cal)}")
    print(f"Validation rows: {len(X_val)}")
    print(f"Final holdout reserved: {len(final_holdout)}")

    ood_reference = fit_ood_reference(X_fit)
    ood_flags = detect_ood(X_val, ood_reference).to_numpy()

    probability_rows = []
    policy_rows = []

    for model_name, model in build_models().items():
        print(f"\nTraining {model_name}...")

        model.fit(X_fit, y_fit)

        raw_cal = model.predict_proba(X_cal)[:, 1]
        raw_val = model.predict_proba(X_val)[:, 1]

        raw_metrics = evaluate_probabilities(y_val, raw_val)

        probability_rows.append({
            "model": model_name,
            "probability_type": "raw",
            **raw_metrics,
        })

        raw_policy = evaluate_policy(
            y_val,
            raw_val,
            ood_flags,
        )

        policy_rows.append({
            "model": model_name,
            "probability_type": "raw_diagnostic_only",
            **raw_policy,
        })

        for method in ["sigmoid", "isotonic"]:
            calibrator = fit_calibrator(
                method,
                raw_cal,
                y_cal,
            )

            calibrated = apply_calibrator(
                method,
                calibrator,
                raw_val,
            )

            calibrated_metrics = evaluate_probabilities(
                y_val,
                calibrated,
            )

            probability_rows.append({
                "model": model_name,
                "probability_type": method,
                **calibrated_metrics,
            })

            policy = evaluate_policy(
                y_val,
                calibrated,
                ood_flags,
            )

            policy_rows.append({
                "model": model_name,
                "probability_type": method,
                **policy,
            })

            print(
                f"  {method}: "
                f"Brier={calibrated_metrics['brier_score']:.4f}, "
                f"ECE={calibrated_metrics['ece']:.4f}, "
                f"review={policy['review_rate']:.2%}, "
                f"cost/job={policy['realized_cost_per_job']:.4f}"
            )

    probability_df = pd.DataFrame(probability_rows)
    policy_df = pd.DataFrame(policy_rows)

    probability_path = (
        REPORT_DIR / "calibration_raw_vs_calibrated.csv"
    )
    policy_path = (
        REPORT_DIR / "operational_policy_comparison.csv"
    )

    probability_df.to_csv(probability_path, index=False)
    policy_df.to_csv(policy_path, index=False)

    print("\n========== PROBABILITY COMPARISON ==========")
    print(probability_df.round(4).to_string(index=False))

    print("\n========== OPERATIONAL POLICY COMPARISON ==========")
    print(
        policy_df[
            [
                "model",
                "probability_type",
                "alert_rate",
                "review_rate",
                "false_alarms",
                "missed_failures",
                "realized_cost_per_job",
                "expected_cost_per_job",
            ]
        ].round(4).to_string(index=False)
    )

    print(f"\nSaved: {probability_path}")
    print(f"Saved: {policy_path}")
    print("Final chronological holdout was not used.")


if __name__ == "__main__":
    main()
