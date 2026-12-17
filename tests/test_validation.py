
import unittest
from pathlib import Path

import pandas as pd

from src.transferguard.validation import (
    temporal_split,
    tenant_holdout_split,
    validate_feature_columns,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train.csv"


class ValidationTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA)

    def test_temporal_split_preserves_chronological_order(self):
        train, test = temporal_split(self.df)

        train_end = pd.to_datetime(train["job_start_ts"], utc=True).max()
        test_start = pd.to_datetime(test["job_start_ts"], utc=True).min()

        self.assertLessEqual(train_end, test_start)
        self.assertEqual(len(train) + len(test), len(self.df))

    def test_temporal_split_has_expected_sizes(self):
        train, test = temporal_split(self.df)

        self.assertEqual(len(train), 32000)
        self.assertEqual(len(test), 8000)

    def test_tenant_holdout_has_no_overlap(self):
        train, test = tenant_holdout_split(self.df)

        train_tenants = set(train["tenant_id"])
        test_tenants = set(test["tenant_id"])

        self.assertEqual(len(train_tenants.intersection(test_tenants)), 0)
        self.assertEqual(
            len(train_tenants.union(test_tenants)),
            self.df["tenant_id"].nunique(),
        )

    def test_leakage_columns_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_feature_columns(["size_mb", "retry_count"])

    def test_identifier_and_target_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_feature_columns(["size_mb", "job_id"])

        with self.assertRaises(ValueError):
            validate_feature_columns(["size_mb", "failed"])

    def test_invalid_temporal_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            temporal_split(self.df, test_fraction=1.5)

    def test_invalid_tenant_fraction_is_rejected(self):
        with self.assertRaises(ValueError):
            tenant_holdout_split(self.df, test_fraction=0)


if __name__ == "__main__":
    unittest.main()
