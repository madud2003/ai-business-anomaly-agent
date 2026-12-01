import os
from pathlib import Path
import unittest
from unittest.mock import patch

from src.data_loader import get_business_data_path


class BusinessDataPathTests(unittest.TestCase):
    def test_expands_configured_workbook_path(self):
        with patch.dict(
            os.environ,
            {"BUSINESS_DATA_PATH": "~/business/metrics.xlsx"},
            clear=True,
        ):
            result = get_business_data_path()

        self.assertEqual(
            result,
            Path("~/business/metrics.xlsx").expanduser(),
        )


if __name__ == "__main__":
    unittest.main()
