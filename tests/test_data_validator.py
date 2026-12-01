import unittest

import pandas as pd

from src.data_validator import validate_data


def valid_dataset():
    return pd.DataFrame({
        "date": ["2026-01-01"],
        "revenue": [100.0],
        "orders": [10],
        "traffic": [1000],
        "conversion_rate": [1.0],
        "marketing_spend": [25.0],
        "refunds": [1],
    })


class DataValidatorTests(unittest.TestCase):
    def test_rejects_non_dataframe_empty_and_missing_columns(self):
        self.assertTrue(validate_data(None))
        self.assertIn("Dataset is empty.", validate_data(pd.DataFrame()))

        dataset = valid_dataset().drop(columns=["revenue"])
        self.assertTrue(any("revenue" in issue for issue in validate_data(dataset)))

    def test_rejects_duplicate_column_names(self):
        dataset = valid_dataset()
        dataset.columns = [
            "date",
            "revenue",
            "orders",
            "traffic",
            "conversion_rate",
            "marketing_spend",
            "revenue",
        ]

        self.assertTrue(
            any("Duplicate columns" in issue for issue in validate_data(dataset))
        )

    def test_reports_invalid_dates_non_numeric_and_non_finite_values(self):
        dataset = valid_dataset()
        dataset.loc[0, "date"] = "not-a-date"
        dataset["revenue"] = pd.Series(["not-numeric"], dtype="object")
        dataset["traffic"] = pd.Series([float("inf")], dtype="float64")

        issues = validate_data(dataset)

        self.assertTrue(any("invalid dates" in issue for issue in issues))
        self.assertTrue(any("non-numeric" in issue for issue in issues))
        self.assertTrue(any("non-finite" in issue for issue in issues))

    def test_nullable_numeric_columns_are_validated_without_raising(self):
        dataset = valid_dataset()
        dataset["orders"] = pd.Series([pd.NA], dtype="Int64")

        issues = validate_data(dataset)

        self.assertTrue(any("orders: 1 missing values" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
