import unittest
from pathlib import Path


class ProviderDashboardTests(unittest.TestCase):
    def test_dashboard_shows_empty_provider_state_without_api_requests(self):
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parents[1]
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
