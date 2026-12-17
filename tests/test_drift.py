
import numpy as np
import pandas as pd
import pytest

from src.transferguard.drift import (
    calculate_psi,
    classify_drift,
    calculate_drift_report,
)

from src.transferguard.modeling import FEATURE_COLUMNS


def test_identical_distributions_have_near_zero_psi():
    reference = pd.Series([10, 20, 30, 40, 50] * 20)
    current = reference.copy()

    psi = calculate_psi(reference, current)

    assert psi == pytest.approx(0.0, abs=1e-8)


def test_shifted_distribution_has_higher_psi():
    reference = pd.Series(np.arange(100))
    current = pd.Series(np.arange(100) + 500)

    psi = calculate_psi(reference, current)

    assert psi > 0.20


def test_categorical_psi_detects_distribution_change():
    reference = pd.Series(["A", "B"] * 50)
    current = pd.Series(["A"] * 90 + ["B"] * 10)

    psi = calculate_psi(
        reference,
        current,
        categorical=True,
    )

    assert psi > 0.10


def test_drift_classification():
    assert classify_drift(0.05) == "LOW"
    assert classify_drift(0.15) == "MODERATE"
    assert classify_drift(0.25) == "HIGH"


def test_drift_report_contains_all_features():
    data = pd.read_csv("data/train.csv")

    reference = data[FEATURE_COLUMNS].iloc[:1000].copy()
    current = data[FEATURE_COLUMNS].iloc[1000:1500].copy()

    report = calculate_drift_report(
        reference,
        current,
    )

    assert len(report) == len(FEATURE_COLUMNS)
    assert set(report["feature"]) == set(FEATURE_COLUMNS)
    assert report["psi"].notna().all()


def test_missing_feature_raises_error():
    data = pd.read_csv("data/train.csv")

    reference = data[FEATURE_COLUMNS].iloc[:100].copy()
    current = data[FEATURE_COLUMNS].iloc[100:200].copy()

    current = current.drop(columns=["tenant_id"])

    with pytest.raises(ValueError):
        calculate_drift_report(reference, current)
