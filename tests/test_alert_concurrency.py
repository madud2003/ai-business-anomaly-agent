from concurrent.futures import ThreadPoolExecutor
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import src.alert_manager as alert_manager
import src.database as database


class AlertConcurrencyTests(unittest.TestCase):
    def test_concurrent_alert_updates_do_not_create_duplicates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "alerts.db"
            with (
                patch.object(database, "DB_PATH", database_path),
                patch.object(alert_manager, "DB_PATH", database_path),
            ):
                database.initialize_database()
                flagged = pd.DataFrame([
                    {"metric": "revenue", "severity": "High"}
                ])

                with ThreadPoolExecutor(max_workers=2) as executor:
                    results = list(executor.map(
                        alert_manager.manage_alerts,
                        [flagged, flagged],
                    ))

                with database.database_connection(database_path) as connection:
                    rows = connection.execute(
                        "SELECT metric, status FROM alerts"
                    ).fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], ("revenue", "Open"))
        self.assertEqual(sum(map(len, results)), 1)


if __name__ == "__main__":
    unittest.main()
