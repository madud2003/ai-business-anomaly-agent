import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DatabaseConfigurationTests(unittest.TestCase):
    def test_configured_path_initializes_schema_without_resetting_data(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "state" / "agent.db"
            environment = os.environ.copy()
            environment["ANOMALY_DB_PATH"] = str(database_path)

            script = """
import sqlite3
import sys
from pathlib import Path
from src.database import DB_PATH, initialize_database

expected = Path(sys.argv[1])
assert DB_PATH == expected
initialize_database()
with sqlite3.connect(DB_PATH) as connection:
    connection.execute(
        "INSERT INTO anomalies (date, metric) VALUES ('2026-01-01', 'revenue')"
    )
initialize_database()
with sqlite3.connect(DB_PATH) as connection:
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    count = connection.execute(
        "SELECT COUNT(*) FROM anomalies WHERE metric = 'revenue'"
    ).fetchone()[0]
assert {'anomalies', 'alerts'} <= tables
assert count == 1
"""
            subprocess.run(
                [sys.executable, "-c", script, str(database_path)],
                check=True,
                cwd=PROJECT_ROOT,
                env=environment,
            )
