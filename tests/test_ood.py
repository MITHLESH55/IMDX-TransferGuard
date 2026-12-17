
import pandas as pd

from src.transferguard.modeling import FEATURE_COLUMNS
from src.transferguard.ood import (
    detect_ood,
    fit_ood_reference,
)


def test_unknown_tenant_is_ood():
    training_data = pd.read_csv("data/train.csv")

    X_train = training_data[FEATURE_COLUMNS].iloc[:1000].copy()

    reference = fit_ood_reference(X_train)

    sample = X_train.iloc[:3].copy()

    sample.iloc[0, sample.columns.get_loc("tenant_id")] = (
        "UNKNOWN_TENANT"
    )

    flags = detect_ood(sample, reference)

    assert flags.tolist() == [True, False, False]


def test_out_of_range_numeric_value_is_ood():
    training_data = pd.read_csv("data/train.csv")

    X_train = training_data[FEATURE_COLUMNS].iloc[:1000].copy()

    reference = fit_ood_reference(X_train)

    sample = X_train.iloc[:1].copy()

    maximum = reference["numerical_ranges"]["size_mb"]["max"]

    sample.loc[sample.index[0], "size_mb"] = maximum + 100

    flags = detect_ood(sample, reference)

    assert flags.iloc[0]


def test_known_input_is_not_ood():
    training_data = pd.read_csv("data/train.csv")

    X_train = training_data[FEATURE_COLUMNS].iloc[:1000].copy()

    reference = fit_ood_reference(X_train)

    sample = X_train.iloc[:5].copy()

    flags = detect_ood(sample, reference)

    assert not flags.any()
