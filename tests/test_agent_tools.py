import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.agent_tools as agent_tools
from src.agent_tools import (
    get_metric_summary,
    get_anomaly_history,
    get_active_alerts,
    execute_tool
)


def test_metric_summary():

    result = get_metric_summary("revenue")

    assert isinstance(result, dict)

    assert "error" not in result

    assert "mean" in result

    assert "maximum" in result

    assert "minimum" in result

    print("Metric summary test passed.")


def test_invalid_metric():

    result = get_metric_summary(
        "invalid_metric"
    )

    assert "error" in result

    print("Invalid metric test passed.")


def test_anomaly_history():

    result = get_anomaly_history(
        metric="revenue",
        limit=5
    )

    assert isinstance(result, list)

    print("Anomaly history test passed.")


def test_active_alerts():

    result = get_active_alerts()

    assert isinstance(result, list) or isinstance(
        result, dict
    )

    print("Active alerts test passed.")


class ActiveAlertsLimitTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "alerts.db"
        connection = sqlite3.connect(database_path)
        connection.execute(
            """
            CREATE TABLE alerts (
                metric TEXT,
                first_detected TEXT,
                last_detected TEXT,
                severity TEXT,
                status TEXT
            )
            """
        )
        connection.executemany(
            "INSERT INTO alerts VALUES (?, ?, ?, ?, ?)",
            [
                ("revenue", "2025-01-01", "2025-01-03", "High", "Open"),
                ("traffic", "2025-01-01", "2025-01-02", "Low", "Acknowledged"),
                ("orders", "2025-01-01", "2025-01-01", "Low", "Resolved"),
            ] + [
                (
                    f"metric_{index}",
                    "2024-01-01",
                    "2024-01-01",
                    "Low",
                    "Open",
                )
                for index in range(
                    agent_tools.MAX_ACTIVE_ALERT_LIMIT + 5
                )
            ],
        )
        connection.commit()
        connection.close()
        self.database_path = str(database_path)
        self.database_patch = patch.object(
            agent_tools,
            "DB_PATH",
            self.database_path,
        )
        self.database_patch.start()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_active_alert_limit_is_applied(self):
        result = execute_tool("get_active_alerts", {"limit": 1})

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["metric"], "revenue")

    def test_unlimited_alert_query_is_capped(self):
        result = get_active_alerts()

        self.assertEqual(
            len(result),
            agent_tools.MAX_ACTIVE_ALERT_LIMIT,
        )
        self.assertEqual(result[0]["metric"], "revenue")

    def test_database_errors_return_controlled_messages(self):
        with patch.object(
            agent_tools,
            "database_connection",
            side_effect=sqlite3.OperationalError("private database detail"),
        ):
            self.assertEqual(
                get_active_alerts(),
                {"error": "Unable to retrieve active alerts."},
            )
            self.assertEqual(
                get_anomaly_history("revenue"),
                {"error": "Database query failed."},
            )

    def test_active_alert_limit_rejects_invalid_values(self):
        invalid_limits = [0, -1, 101, 1.5, True, "2"]
        for limit in invalid_limits:
            with self.subTest(limit=limit):
                result = get_active_alerts(limit=limit)
                self.assertEqual(
                    result,
                    {
                        "error": (
                            "Limit must be an integer between "
                            f"1 and {agent_tools.MAX_ACTIVE_ALERT_LIMIT}."
                        )
                    },
                )


def test_unknown_tool():

    result = execute_tool(
        "unknown_tool",
        {}
    )

    assert "error" in result

    print("Unknown tool test passed.")


if __name__ == "__main__":

    test_metric_summary()

    test_invalid_metric()

    test_anomaly_history()

    test_active_alerts()

    test_unknown_tool()

    print("\nAll tool tests completed.")