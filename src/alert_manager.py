
import sqlite3
from datetime import datetime

DB_PATH = "anomaly_history.db"


def manage_alerts(flagged):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    new_alerts = []

    current_time = datetime.now().isoformat(
        timespec="seconds"
    )

    for _, row in flagged.iterrows():

        metric = row["metric"]
        severity = row["severity"]

        cursor.execute("""
            SELECT id, status, notification_sent
            FROM alerts
            WHERE metric = ?
        """, (metric,))

        existing = cursor.fetchone()

        if existing is None:

            cursor.execute("""
                INSERT INTO alerts (
                    metric,
                    first_detected,
                    last_detected,
                    severity,
                    status,
                    notification_sent
                )
                VALUES (?, ?, ?, ?, 'Open', 0)
            """, (
                metric,
                current_time,
                current_time,
                severity
            ))

            new_alerts.append(row)

        else:

            alert_id, status, notification_sent = existing

            if status == "Resolved":

                cursor.execute("""
                    UPDATE alerts
                    SET first_detected = ?,
                        last_detected = ?,
                        severity = ?,
                        status = 'Open',
                        notification_sent = 0
                    WHERE id = ?
                """, (
                    current_time,
                    current_time,
                    severity,
                    alert_id
                ))

                new_alerts.append(row)

            else:

                cursor.execute("""
                    UPDATE alerts
                    SET last_detected = ?,
                        severity = ?
                    WHERE id = ?
                """, (
                    current_time,
                    severity,
                    alert_id
                ))

    connection.commit()

    connection.close()

    return new_alerts

def get_alerts():

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT *
        FROM alerts
        ORDER BY last_detected DESC
    """)

    alerts = cursor.fetchall()

    connection.close()

    return alerts

DB_PATH = "anomaly_history.db"


def acknowledge_alert(metric):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        UPDATE alerts
        SET status = 'Acknowledged'
        WHERE metric = ?
        AND status = 'Open'
    """, (metric,))

    connection.commit()

    updated = cursor.rowcount

    connection.close()

    if updated:
        print(f"{metric} alert acknowledged.")
    else:
        print(f"No open alert found for {metric}.")

def resolve_alert(metric):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        UPDATE alerts
        SET status = 'Resolved'
        WHERE metric = ?
        AND status != 'Resolved'
    """, (metric,))

    connection.commit()

    updated = cursor.rowcount

    connection.close()

    if updated:
        print(f"{metric} alert resolved.")
    else:
        print(f"No active alert found for {metric}.")

def auto_resolve_alerts(current_flagged_metrics):

    connection = sqlite3.connect(DB_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        SELECT metric
        FROM alerts
        WHERE status IN ('Open', 'Acknowledged')
    """)

    active_alerts = cursor.fetchall()

    current_metrics = set(current_flagged_metrics)

    resolved_metrics = []

    for row in active_alerts:

        metric = row[0]

        if metric not in current_metrics:

            cursor.execute("""
                UPDATE alerts
                SET status = 'Resolved'
                WHERE metric = ?
            """, (metric,))

            resolved_metrics.append(metric)

    connection.commit()

    connection.close()

    for metric in resolved_metrics:

        print(f"Automatically resolved: {metric}")

    return resolved_metrics