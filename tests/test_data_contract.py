import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train.csv"


class DataContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(DATA)

    def test_expected_row_count_and_target(self):
        self.assertEqual(len(self.df), 40_000)
        self.assertEqual(set(self.df["failed"].unique()), {0, 1})

    def test_job_ids_are_unique(self):
        self.assertTrue(self.df["job_id"].is_unique)

    def test_assignment_leakage_columns_exist(self):
        expected = {
            "actual_duration_s",
            "retry_count",
            "partial_bytes_transferred",
            "error_code",
        }
        self.assertTrue(expected.issubset(self.df.columns))

    def test_prediction_time_fields_are_present(self):
        expected = {
            "tenant_id", "file_type", "size_mb", "protocol", "source", "region",
            "job_start_ts", "hour_of_day", "day_of_week", "concurrent_jobs",
            "queue_depth", "dest_latency_ms", "chunk_size_mb", "quota_warning",
        }
        self.assertTrue(expected.issubset(self.df.columns))


if __name__ == "__main__":
    unittest.main()
