
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .api import JobInput
from .calibration import apply_calibrator
from .decision_engine import make_decisions
from .ood import detect_ood
from .validation import validate_feature_columns


ARTIFACT_PATH = (
    Path(__file__).resolve().parents[2]
    / "artifacts"
    / "logistic_regression_sigmoid_calibrated.joblib"
)

ID_COLUMN = "job_id"
TIMESTAMP_COLUMN = "job_start_ts"


def predict_csv(input_path: str, output_path: str) -> None:
    input_file = Path(input_path)
    output_file = Path(output_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_file}")

    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {ARTIFACT_PATH}. "
            "Train and calibrate the model first."
        )

    df = pd.read_csv(input_file)

    if df.empty:
        raise ValueError("Input CSV contains no records.")

    if ID_COLUMN not in df.columns:
        raise ValueError("Input CSV must contain a job_id column.")

    artifact = joblib.load(ARTIFACT_PATH)
    feature_columns = artifact["feature_columns"]

    validate_feature_columns(feature_columns)

    required_columns = [ID_COLUMN, TIMESTAMP_COLUMN] + feature_columns
    missing = set(required_columns) - set(df.columns)
    extra = set(df.columns) - set(required_columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if extra:
        raise ValueError(
            f"Unexpected columns found: {sorted(extra)}. "
            "Remove target or post-completion fields."
        )

    if df[ID_COLUMN].isna().any():
        raise ValueError("job_id contains missing values.")

    if df[ID_COLUMN].astype(str).str.strip().eq("").any():
        raise ValueError("job_id cannot be empty.")

    if df[ID_COLUMN].duplicated().any():
        raise ValueError("job_id values must be unique.")

    # Validate that every job has a valid future timestamp.
    timestamps = pd.to_datetime(
        df[TIMESTAMP_COLUMN],
        utc=True,
        errors="coerce",
    )

    if timestamps.isna().any():
        raise ValueError(
            "job_start_ts contains invalid or missing timestamps."
        )

    cutoff = pd.Timestamp("2026-07-01T00:00:00Z")

    if (timestamps < cutoff).any():
        raise ValueError(
            "All job_start_ts values must be after 2026-06-30."
        )

    # Exclude the timestamp from model input.
    records = df.drop(columns=[TIMESTAMP_COLUMN]).to_dict(
        orient="records"
    )

    # Reuse the API's Pydantic input validation for every CSV row.
    jobs = [
        JobInput.model_validate(record)
        for record in records
    ]

    X = pd.DataFrame(
        [job.model_dump(exclude={ID_COLUMN}) for job in jobs],
        columns=feature_columns,
    )

    # Detect unfamiliar categories and out-of-range numeric values.
    ood_flags = detect_ood(
        X,
        artifact["ood_reference"],
    ).tolist()

    # Generate and calibrate failure probabilities.
    raw_probabilities = artifact["model"].predict_proba(X)[:, 1]

    calibrated_probabilities = apply_calibrator(
        artifact["calibration_method"],
        artifact["calibrator"],
        raw_probabilities,
    )

    # Apply cost-aware decisions and OOD review.
    decisions = make_decisions(
        calibrated_probabilities,
        ood_flags,
    )

    output = pd.DataFrame({
        "job_id": [job.job_id for job in jobs],
        "p_fail": [
            round(float(p), 6)
            for p in calibrated_probabilities
        ],
        "decision": [int(d) for d in decisions],
    })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_file, index=False)

    print(f"Predictions completed: {len(output)} jobs")
    print(f"Output saved to: {output_file.resolve()}")
    print("\nDecision counts:")
    print(output["decision"].value_counts().sort_index().to_string())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate TransferGuard predictions from a CSV file."
    )
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")

    args = parser.parse_args()
    predict_csv(args.input, args.output)


if __name__ == "__main__":
    main()
