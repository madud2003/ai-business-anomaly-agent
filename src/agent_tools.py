import sqlite3
import pandas as pd
import time

from src.agent_logger import logger

DB_PATH = "anomaly_history.db"

ALLOWED_METRICS = {
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds"
}

MAX_ACTIVE_ALERT_LIMIT = 100


def validate_metric(metric):

    if not isinstance(metric, str):
        return False

    return metric in ALLOWED_METRICS

def get_anomaly_history(metric: str, limit: int = 10):

    if not validate_metric(metric):
        return {"error": "Unsupported metric."}

    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return {"error": "Limit must be an integer."}

    limit = max(1, min(limit, 20))

    try:
        connection = sqlite3.connect(DB_PATH)

        query = """
            SELECT date, metric, current_value, baseline,
                   percentage_deviation, zscore,
                   modified_zscore, votes, severity
            FROM anomalies
            WHERE metric = ?
            ORDER BY date DESC
            LIMIT ?
        """

        df = pd.read_sql_query(
            query,
            connection,
            params=(metric, limit)
        )

        connection.close()

        return df.to_dict(orient="records")

    except sqlite3.Error as error:

        return {
            "error": "Database query failed.",
            "details": str(error)
        }

DATA_PATH = "data/business_metrics.xlsx"


DATA_PATH = "data/business_metrics.xlsx"


def get_metric_summary(metric: str):

    if not validate_metric(metric):
        return {"error": "Unsupported metric."}

    try:

        df = pd.read_excel(DATA_PATH)

        if metric not in df.columns:
            return {"error": "Metric not found."}

        values = pd.to_numeric(
            df[metric],
            errors="coerce"
        ).dropna()

        if values.empty:
            return {"error": "No valid data available."}

        return {
            "metric": metric,
            "mean": round(float(values.mean()), 2),
            "median": round(float(values.median()), 2),
            "minimum": round(float(values.min()), 2),
            "maximum": round(float(values.max()), 2),
            "latest_value": round(float(values.iloc[-1]), 2),
            "standard_deviation": round(
                float(values.std()), 2
            ),
            "data_points": int(len(values))
        }

    except FileNotFoundError:

        return {
            "error": "Business dataset was not found."
        }

    except Exception:

        return {
            "error": "Unable to calculate metric summary."
        }

DB_PATH = "anomaly_history.db"


DB_PATH = "anomaly_history.db"


def get_active_alerts(limit=None):

    if limit is not None and (
        type(limit) is not int
        or limit < 1
        or limit > MAX_ACTIVE_ALERT_LIMIT
    ):
        return {
            "error": (
                "Limit must be an integer between 1 and "
                f"{MAX_ACTIVE_ALERT_LIMIT}."
            )
        }

    connection = None
    try:

        connection = sqlite3.connect(DB_PATH)

        query = """
            SELECT metric, first_detected,
                   last_detected, severity, status
            FROM alerts
            WHERE status IN ('Open', 'Acknowledged')
            ORDER BY last_detected DESC
        """

        cursor = connection.cursor()
        if limit is None:
            cursor.execute(query)
        else:
            cursor.execute(
                query + " LIMIT ?",
                (limit,)
            )

        rows = cursor.fetchall()

        columns = [
            "metric",
            "first_detected",
            "last_detected",
            "severity",
            "status"
        ]

        result = [
            dict(zip(columns, row))
            for row in rows
        ]

        return result

    except sqlite3.Error:

        return {
            "error": "Unable to retrieve active alerts."
        }
    finally:
        if connection is not None:
            connection.close()

def execute_tool(function_name, arguments):

    logger.info(
        "Tool requested: %s",
        function_name
    )

    start_time = time.perf_counter()

    try:

        if function_name == "get_anomaly_history":

            result = get_anomaly_history(
                metric=arguments.get("metric"),
                limit=arguments.get("limit", 10)
            )

        elif function_name == "get_metric_summary":

            result = get_metric_summary(
                metric=arguments.get("metric")
            )

        elif function_name == "get_active_alerts":

            result = get_active_alerts(
                limit=arguments.get("limit")
            )

        else:

            logger.warning(
                "Rejected unknown tool: %s",
                function_name
            )

            return {
                "error": "Tool not permitted."
            }

        elapsed = time.perf_counter() - start_time

        if isinstance(result, dict) and "error" in result:

            logger.warning(
                "Tool returned an error: %s | %.3f seconds",
                function_name,
                elapsed
            )

        else:

            logger.info(
                "Tool completed: %s | %.3f seconds",
                function_name,
                elapsed
            )

        return result

    except Exception:

        elapsed = time.perf_counter() - start_time

        logger.exception(
            "Tool execution failed: %s | %.3f seconds",
            function_name,
            elapsed
        )

        return {
            "error": "Tool execution failed."
        }