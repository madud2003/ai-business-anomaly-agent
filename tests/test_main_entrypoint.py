import runpy
import unittest
from unittest.mock import patch


class MainEntrypointTests(unittest.TestCase):
    def test_import_does_not_run_the_pipeline(self):
        with patch(
            "src.data_loader.load_data",
            side_effect=AssertionError("pipeline executed during import"),
        ) as load_data:
            runpy.run_module("main", run_name="imported_main")

        load_data.assert_not_called()


if __name__ == "__main__":
    unittest.main()
