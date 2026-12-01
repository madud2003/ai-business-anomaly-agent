import os
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pandas as pd


@contextmanager
def dashboard_environment(database_path):
    with patch.dict(
        os.environ,
        {
            "ANOMALY_DB_PATH": str(database_path),
            "NVIDIA_API_KEY": "",
            "NVIDIA_MODEL": "",
        },
    ):
        with patch("src.database.DB_PATH", database_path):
            with patch("src.alert_manager.DB_PATH", database_path):
                yield


class ProviderDashboardTests(unittest.TestCase):
    def run_dashboard(self):
        from streamlit.testing.v1 import AppTest

        project_root = Path(__file__).resolve().parents[1]
        return AppTest.from_file(str(project_root / "dashboard.py")).run(
            timeout=60
        )

    def assert_no_app_exception(self, app):
        self.assertFalse(
            app.exception,
            "; ".join(str(error.message) for error in app.exception),
        )

    def test_navigation_data_analysis_and_date_filtered_metrics(self):
        from src.data_loader import load_data

        project_root = Path(__file__).resolve().parents[1]
        sample = load_data(str(project_root / "data" / "business_metrics.xlsx"))
        selected_date = pd.to_datetime(sample["date"].iloc[0]).date()
        selected_rows = sample[
            pd.to_datetime(sample["date"]).dt.date == selected_date
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "dashboard.db"
            with dashboard_environment(database_path):
                app = self.run_dashboard()
                self.assert_no_app_exception(app)
                self.assertEqual(
                    app.radio[0].options,
                    [
                        "Overview",
                        "Data",
                        "Anomaly Analysis",
                        "Business Insights",
                        "Alerts",
                        "AI Agent",
                        "History",
                    ],
                )

                app.date_input[0].set_value(
                    (selected_date, selected_date)
                ).run(timeout=60)
                metrics = {item.label: item.value for item in app.metric}
                self.assertEqual(
                    metrics["Total revenue"],
                    f"{selected_rows['revenue'].sum():,.2f}",
                )
                self.assertEqual(
                    metrics["Total orders"],
                    f"{selected_rows['orders'].sum():,.0f}",
                )

                app.radio[0].set_value("Data").run(timeout=60)
                self.assertIn(
                    "Dataset validation passed.",
                    [item.value for item in app.success],
                )
                self.assertIn(
                    "Reload sample dataset",
                    [item.label for item in app.button],
                )
                app.button[0].click().run(timeout=60)
                self.assert_no_app_exception(app)
                self.assertIn(
                    "Dataset validation passed.",
                    [item.value for item in app.success],
                )

                app.radio[0].set_value("Anomaly Analysis").run(timeout=60)
                self.assertEqual(len(app.get("plotly_chart")), 1)
                self.assertEqual(app.selectbox[0].label, "Metric")
                self.assert_no_app_exception(app)

                app.radio[0].set_value("Business Insights").run(timeout=60)
                self.assertIn(
                    "Rule-based findings",
                    [item.value for item in app.subheader],
                )
                self.assert_no_app_exception(app)

    def test_empty_alert_and_history_states(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "dashboard.db"
            with dashboard_environment(database_path):
                app = self.run_dashboard()
                app.radio[0].set_value("Alerts").run(timeout=60)
                self.assertIn(
                    "There are no active alerts.",
                    [item.value for item in app.success],
                )
                self.assertIn(
                    "No resolved alerts yet.",
                    [item.value for item in app.info],
                )

                app.radio[0].set_value("History").run(timeout=60)
                self.assertIn(
                    "No historical anomaly records have been saved yet.",
                    [item.value for item in app.info],
                )
                self.assert_no_app_exception(app)

    def test_ai_agent_uses_offline_fallback_without_credentials(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "dashboard.db"
            with dashboard_environment(database_path):
                app = self.run_dashboard()
                app.radio[0].set_value("AI Agent").run(timeout=60)
                app.chat_input[0].set_value(
                    "What anomalies were detected?"
                ).run(timeout=60)

                captions = [item.value for item in app.caption]
                markdown = "\n".join(item.value for item in app.markdown)
                self.assertTrue(
                    any("Deterministic Fallback" in item for item in captions)
                )
                self.assertIn("LLM providers are unavailable", markdown)
                self.assert_no_app_exception(app)

    def test_business_insight_generation_uses_offline_fallback(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "dashboard.db"
            with dashboard_environment(database_path):
                app = self.run_dashboard()
                app.radio[0].set_value("Business Insights").run(timeout=60)
                self.assertIn(
                    "Generate AI insight",
                    [item.label for item in app.button],
                )
                app.button[0].click().run(timeout=60)

                captions = [item.value for item in app.caption]
                markdown = "\n".join(item.value for item in app.markdown)
                self.assertTrue(
                    any("Deterministic Fallback" in item for item in captions)
                )
                self.assertIn("Deterministic report from local", markdown)
                self.assert_no_app_exception(app)

    def test_alert_lifecycle_and_historical_anomaly_view(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "dashboard.db"
            with dashboard_environment(database_path):
                from src.database import initialize_database

                initialize_database()
                with sqlite3.connect(database_path) as connection:
                    connection.execute(
                        """
                        INSERT INTO alerts (
                            metric, first_detected, last_detected, severity, status
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            "revenue",
                            "2026-10-01T10:00:00",
                            "2026-10-01T10:00:00",
                            "Strong Anomaly",
                            "Open",
                        ),
                    )
                    connection.execute(
                        """
                        INSERT INTO anomalies (
                            date, metric, current_value, baseline,
                            percentage_deviation, zscore, modified_zscore,
                            votes, severity
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            "2026-10-01",
                            "revenue",
                            1200,
                            1000,
                            20,
                            3,
                            3,
                            3,
                            "Strong Anomaly",
                        ),
                    )

                app = self.run_dashboard()
                app.radio[0].set_value("Alerts").run(timeout=60)
                self.assertIn("Acknowledge", [item.label for item in app.button])
                app.button[0].click().run(timeout=60)
                with sqlite3.connect(database_path) as connection:
                    status = connection.execute(
                        "SELECT status FROM alerts WHERE metric = ?",
                        ("revenue",),
                    ).fetchone()[0]
                self.assertEqual(status, "Acknowledged")

                app.button[1].click().run(timeout=60)
                with sqlite3.connect(database_path) as connection:
                    status = connection.execute(
                        "SELECT status FROM alerts WHERE metric = ?",
                        ("revenue",),
                    ).fetchone()[0]
                self.assertEqual(status, "Resolved")

                app.radio[0].set_value("History").run(timeout=60)
                self.assertTrue(app.dataframe)
                self.assert_no_app_exception(app)

    def test_database_failure_does_not_break_data_or_alert_pages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            parent_file = Path(temporary_directory) / "not_a_directory"
            parent_file.write_text("test", encoding="utf-8")
            database_path = parent_file / "dashboard.db"
            with dashboard_environment(database_path):
                app = self.run_dashboard()
                self.assert_no_app_exception(app)
                app.radio[0].set_value("Data").run(timeout=60)
                self.assertIn(
                    "Dataset validation passed.",
                    [item.value for item in app.success],
                )

                app.radio[0].set_value("Alerts").run(timeout=60)
                self.assertIn(
                    "Alert storage is unavailable. Check the database settings.",
                    [item.value for item in app.error],
                )
                self.assert_no_app_exception(app)


if __name__ == "__main__":
    unittest.main()
