
import os
import sqlite3
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()

DB_PATH = Path(os.getenv("ANOMALY_DB_PATH", "anomaly_history.db"))


def initialize_database():

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)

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

    connection.close()


def save_anomalies(anomalies):

    connection = sqlite3.connect(DB_PATH)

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
            row["severity"]
        ))

    connection.commit()

    connection.close()


def get_anomaly_history():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM anomalies
        ORDER BY date DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records
