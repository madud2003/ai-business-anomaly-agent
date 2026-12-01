import os
import unittest
from unittest.mock import patch

from src.config import (
    ConfigurationError,
    positive_float_setting,
    positive_int_setting,
)


class ConfigurationTests(unittest.TestCase):
    def test_integer_settings_use_defaults_and_enforce_bounds(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                positive_int_setting("SETTING", 3, maximum=5),
                3,
            )

        for value in ("0", "6", "1.5", "invalid"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {"SETTING": value},
                clear=True,
            ):
                with self.assertRaises(ConfigurationError):
                    positive_int_setting("SETTING", 3, maximum=5)

    def test_float_settings_reject_non_finite_and_out_of_range_values(self):
        for value in ("0", "-1", "inf", "nan", "11", "invalid"):
            with self.subTest(value=value), patch.dict(
                os.environ,
                {"SETTING": value},
                clear=True,
            ):
                with self.assertRaises(ConfigurationError):
                    positive_float_setting(
                        "SETTING",
                        2.0,
                        maximum=10.0,
                    )


if __name__ == "__main__":
    unittest.main()
