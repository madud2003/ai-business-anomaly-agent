import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import src.database as database


class DatabaseHealthTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "agent.db"
        self.database_patch = patch.object(database, "DB_PATH", self.database_path)
        self.database_patch.start()

    def tearDown(self):
        self.database_patch.stop()
        self.temporary_directory.cleanup()

    def test_health_requires_database_schema(self):
        self.assertFalse(database.database_is_healthy())

        database.initialize_database()

        self.assertTrue(database.database_is_healthy())

    def test_connection_is_closed_when_context_exits(self):
        with database.database_connection() as connection:
            connection.execute("SELECT 1")

        with self.assertRaises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")

    def test_corrupt_database_is_unhealthy(self):
        self.database_path.write_text("not a SQLite database")

        self.assertFalse(database.database_is_healthy())


if __name__ == "__main__":
    unittest.main()
