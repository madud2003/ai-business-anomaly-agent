import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch


class ProviderDashboardTests(unittest.TestCase):
    def test_dashboard_shows_empty_provider_state_without_api_requests(self):
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.dict(
                os.environ,
                {
                    "ANOMALY_DB_PATH": str(
                        Path(temporary_directory) / "dashboard.db"
                    ),
                    "GEMINI_API_KEY": "",
                    "NVIDIA_API_KEY": "",
                    "NVIDIA_MODEL": "",
                },
            ):
                app = AppTest.from_file(
                    str(project_root / "dashboard.py")
                ).run(timeout=60)

        self.assertFalse(
            app.exception,
            "; ".join(str(error.message) for error in app.exception),
        )
        info_messages = [element.value for element in app.info]
        self.assertIn("No provider requests have been recorded yet.", info_messages)
        self.assertIn("No recent latency history is available.", info_messages)
        self.assertNotIn(
            "Offline Evaluation",
            [element.value for element in app.header],
        )
        self.assertNotIn(
            "Run offline evaluation",
            [element.label for element in app.button],
        )
