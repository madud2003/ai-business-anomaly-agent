import unittest
import os
from pathlib import Path
from unittest.mock import patch


class ProviderDashboardTests(unittest.TestCase):
    def test_dashboard_shows_empty_provider_state_without_api_requests(self):
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parents[1]
        with patch.dict(
            os.environ,
            {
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
        self.assertIn(
            "Offline Evaluation",
            [element.value for element in app.header],
        )
        self.assertIn(
            "Run offline evaluation",
            [element.label for element in app.button],
        )

    def test_dashboard_renders_completed_offline_evaluation(self):
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parents[1]
        report = {
            "run_id": "dashboard-populated-test",
            "scorecard": {
                "overall_score": 90.0,
                "quality_status": "good",
                "test_pass_rate": 100.0,
            },
            "detection_benchmarks": {
                "hybrid": {"metrics": {"f1": 0.9}},
            },
            "reasoning_evaluation": {
                "average_score_percent": 85.0,
                "criterion_averages": {},
                "cases": [],
                "passed_cases": 1,
                "total_cases": 1,
            },
            "tool_evaluation": {
                "average_score_percent": 80.0,
                "selection_accuracy": 100.0,
                "argument_accuracy": 100.0,
                "execution_success_rate": 100.0,
                "validation_pass_rate": 100.0,
                "cases": [],
            },
            "reliability_evaluation": {
                "average_score_percent": 100.0,
                "cases": [],
            },
            "regression_results": {"status": "not_compared"},
        }
        with (
            patch.dict(
                os.environ,
                {
                    "GEMINI_API_KEY": "",
                    "NVIDIA_API_KEY": "",
                    "NVIDIA_MODEL": "",
                },
            ),
            patch(
                "src.evaluation.benchmark_runner.run_benchmark",
                return_value=report,
            ),
            patch(
                "src.evaluation.report_generator.load_history",
                return_value=[],
            ),
        ):
            app = AppTest.from_file(
                str(project_root / "dashboard.py")
            ).run(timeout=60)
            run_button = next(
                element
                for element in app.button
                if element.label == "Run offline evaluation"
            )
            run_button.click().run(timeout=60)

        self.assertFalse(
            app.exception,
            "; ".join(str(error.message) for error in app.exception),
        )
        self.assertTrue(
            any(
                "Run ID: dashboard-populated-test" in element.value
                for element in app.caption
            )
        )
