from contextlib import contextmanager
from collections.abc import Iterator
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv

from src.config import positive_float_setting, positive_float_value


load_dotenv()

_configured_db_path = os.getenv("ANOMALY_DB_PATH", "anomaly_history.db")
DB_PATH = Path(_configured_db_path or "anomaly_history.db").expanduser()


@contextmanager
def database_connection(
    path: str | Path | None = None,
    timeout_seconds: float | None = None,
) -> Iterator[sqlite3.Connection]:
    database_path = Path(path) if path is not None else DB_PATH
    timeout_seconds = (
        positive_float_setting(
            "SQLITE_BUSY_TIMEOUT_SECONDS",
            10.0,
            maximum=60.0,
        )
        if timeout_seconds is None
        else positive_float_value(
            "timeout_seconds",
            timeout_seconds,
            maximum=60.0,
        )
    )
    database_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        database_path,
        timeout=timeout_seconds,
    )
    try:
        yield connection
    finally:
        connection.close()


def database_is_healthy() -> bool:
    if not DB_PATH.is_file():
        return False

    connection = None
    try:
        database_uri = f"{DB_PATH.resolve(strict=True).as_uri()}?mode=ro"
        connection = sqlite3.connect(
            database_uri,
            uri=True,
            timeout=2,
        )
        tables = {
            row[0]
            for row in connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name IN (?, ?)
                """,
                ("anomalies", "alerts"),
            )
        }
        return {"anomalies", "alerts"} <= tables
    except (OSError, RuntimeError, sqlite3.Error):
        return False
    finally:
        if connection is not None:
            connection.close()


def initialize_database() -> None:
    with database_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                metric TEXT NOT NULL,
                current_value REAL,
                baseline REAL,
                percentage_deviation REAL,
                zscore REAL,
                modified_zscore REAL,
                votes INTEGER,
                severity TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(date, metric)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric TEXT UNIQUE NOT NULL,
                first_detected TEXT NOT NULL,
                last_detected TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT DEFAULT 'Open',
                notification_sent INTEGER DEFAULT 0
            )
        """)
        connection.commit()


def save_anomalies(anomalies) -> None:
    with database_connection() as connection:
        cursor = connection.cursor()
        for _, row in anomalies.iterrows():
            cursor.execute("""
                INSERT INTO anomalies (
                    date,
                    metric,
                    current_value,
                    baseline,
                    percentage_deviation,
                    zscore,
                    modified_zscore,
                    votes,
                    severity
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, metric)
                DO UPDATE SET
                    current_value = excluded.current_value,
                    baseline = excluded.baseline,
                    percentage_deviation = excluded.percentage_deviation,
                    zscore = excluded.zscore,
                    modified_zscore = excluded.modified_zscore,
                    votes = excluded.votes,
                    severity = excluded.severity
            """, (
                str(row["date"])[:10],
                row["metric"],
                row["current_value"],
                row["baseline"],
                row["percentage_deviation"],
                row["zscore"],
                row["modified_zscore"],
                int(row["votes"]),
                row["severity"],
            ))
        connection.commit()


def get_anomaly_history():
    with database_connection() as connection:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT *
            FROM anomalies
            ORDER BY date DESC
        """)
        return cursor.fetchall()
