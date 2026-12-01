import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import src.alert_manager as alert_manager
import src.database as database


class AlertNotificationTests(unittest.TestCase):
    def test_unsent_active_alert_remains_pending_until_delivery_succeeds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "alerts.db"
            with (
                patch.object(database, "DB_PATH", database_path),
                patch.object(alert_manager, "DB_PATH", database_path),
            ):
                database.initialize_database()
                flagged = pd.DataFrame([{
                    "metric": "revenue",
                    "severity": "Anomaly",
                    "current_value": 120.0,
                    "baseline": 100.0,
                    "percentage_deviation": 20.0,
                    "zscore": 2.0,
                    "modified_zscore": 2.0,
                    "votes": 2,
                }])
                alert_manager.manage_alerts(flagged)

                pending = alert_manager.get_pending_email_alerts(flagged)
                self.assertEqual(len(pending), 1)

                alert_manager.mark_email_alert_sent(pending[0]["alert_id"])

                self.assertEqual(
                    alert_manager.get_pending_email_alerts(flagged),
                    [],
                )


if __name__ == "__main__":
    unittest.main()
