from datetime import datetime

from src.agent_logger import logger
from src.database import DB_PATH, database_connection


def manage_alerts(flagged):
    new_alerts = []
    current_time = datetime.now().isoformat(timespec="seconds")

    with database_connection(DB_PATH) as connection:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.cursor()

        for _, row in flagged.iterrows():
            metric = row["metric"]
            severity = row["severity"]
            cursor.execute(
                """
                SELECT id, status
                FROM alerts
                WHERE metric = ?
                """,
                (metric,),
            )
            existing = cursor.fetchone()

            if existing is None:
                cursor.execute(
                    """
                    INSERT INTO alerts (
                        metric,
                        first_detected,
                        last_detected,
                        severity,
                        status,
                        notification_sent
                    )
                    VALUES (?, ?, ?, ?, 'Open', 0)
                    """,
                    (metric, current_time, current_time, severity),
                )
                new_alerts.append(row)
                continue

            alert_id, status = existing
            if status == "Resolved":
                cursor.execute(
                    """
                    UPDATE alerts
                    SET first_detected = ?,
                        last_detected = ?,
                        severity = ?,
                        status = 'Open',
                        notification_sent = 0
                    WHERE id = ?
                    """,
                    (current_time, current_time, severity, alert_id),
                )
                new_alerts.append(row)
            else:
                cursor.execute(
                    """
                    UPDATE alerts
                    SET last_detected = ?,
                        severity = ?
                    WHERE id = ?
                    """,
                    (current_time, severity, alert_id),
                )

        connection.commit()

    return new_alerts


def get_pending_email_alerts(flagged):
    pending = []
    with database_connection(DB_PATH) as connection:
        for _, row in flagged.iterrows():
            result = connection.execute(
                """
                SELECT id
                FROM alerts
                WHERE metric = ?
                  AND status IN ('Open', 'Acknowledged')
                  AND notification_sent = 0
                """,
                (row["metric"],),
            ).fetchone()
            if result is None:
                continue
            alert = row.to_dict()
            alert["alert_id"] = result[0]
            pending.append(alert)
    return pending


def mark_email_alert_sent(alert_id):
    with database_connection(DB_PATH) as connection:
        connection.execute(
            """
            UPDATE alerts
            SET notification_sent = 1
            WHERE id = ?
            """,
            (alert_id,),
        )
        connection.commit()


def get_alerts():
    with database_connection(DB_PATH) as connection:
        cursor = connection.cursor()
        cursor.execute("""
            SELECT *
            FROM alerts
            ORDER BY last_detected DESC
        """)
        return cursor.fetchall()


def acknowledge_alert(metric):
    with database_connection(DB_PATH) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE alerts
            SET status = 'Acknowledged'
            WHERE metric = ?
              AND status = 'Open'
            """,
            (metric,),
        )
        connection.commit()
        updated = cursor.rowcount

    if updated:
        logger.info("Alert acknowledged | metric=%s", metric)
    else:
        logger.info("No open alert found | metric=%s", metric)


def resolve_alert(metric):
    with database_connection(DB_PATH) as connection:
        cursor = connection.cursor()
        cursor.execute(
            """
            UPDATE alerts
            SET status = 'Resolved'
            WHERE metric = ?
              AND status != 'Resolved'
            """,
            (metric,),
        )
        connection.commit()
        updated = cursor.rowcount

    if updated:
        logger.info("Alert resolved | metric=%s", metric)
    else:
        logger.info("No active alert found | metric=%s", metric)


def auto_resolve_alerts(current_flagged_metrics):
    current_metrics = set(current_flagged_metrics)
    resolved_metrics = []

    with database_connection(DB_PATH) as connection:
        connection.execute("BEGIN IMMEDIATE")
        cursor = connection.cursor()
        cursor.execute("""
            SELECT metric
            FROM alerts
            WHERE status IN ('Open', 'Acknowledged')
        """)

        for (metric,) in cursor.fetchall():
            if metric not in current_metrics:
                cursor.execute(
                    """
                    UPDATE alerts
                    SET status = 'Resolved'
                    WHERE metric = ?
                    """,
                    (metric,),
                )
                resolved_metrics.append(metric)

        connection.commit()

    for metric in resolved_metrics:
        logger.info("Alert automatically resolved | metric=%s", metric)

    return resolved_metrics
