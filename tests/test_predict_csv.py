
import pandas as pd
import pytest

from src.transferguard.modeling import FEATURE_COLUMNS
from src.transferguard.predict_csv import predict_csv


@pytest.fixture
def future_csv(tmp_path):
    df = pd.read_csv("data/train.csv")
    input_df = df[["job_id"] + FEATURE_COLUMNS].head(5)

    input_path = tmp_path / "future.csv"
    input_df.to_csv(input_path, index=False)

    return input_path


def test_valid_csv_generates_predictions(future_csv, tmp_path):
    output_path = tmp_path / "pred.csv"

    predict_csv(str(future_csv), str(output_path))

    result = pd.read_csv(output_path)

    assert len(result) == 5
    assert result.columns.tolist() == [
        "job_id", "p_fail", "decision"
    ]
    assert result["p_fail"].between(0, 1).all()
    assert result["decision"].isin([-1, 0, 1]).all()


def test_missing_feature_is_rejected(future_csv, tmp_path):
    df = pd.read_csv(future_csv)
    df = df.drop(columns=["queue_depth"])

    input_path = tmp_path / "missing.csv"
    df.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        predict_csv(str(input_path), str(tmp_path / "pred.csv"))


def test_leakage_column_is_rejected(future_csv, tmp_path):
    df = pd.read_csv(future_csv)
    df["actual_duration_s"] = 120

    input_path = tmp_path / "leakage.csv"
    df.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Unexpected columns"):
        predict_csv(str(input_path), str(tmp_path / "pred.csv"))


def test_duplicate_job_ids_are_rejected(future_csv, tmp_path):
    df = pd.read_csv(future_csv)
    df.loc[1, "job_id"] = df.loc[0, "job_id"]

    input_path = tmp_path / "duplicates.csv"
    df.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="must be unique"):
        predict_csv(str(input_path), str(tmp_path / "pred.csv"))
