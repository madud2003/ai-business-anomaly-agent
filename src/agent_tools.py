import sqlite3
import pandas as pd
import time

from src.agent_logger import logger
from src.config import ConfigurationError
from src.database import DB_PATH, database_connection
from src.data_loader import get_business_data_path
from src.providers.unified_tools import (
    ALLOWED_TOOL_NAMES,
    MAX_ACTIVE_ALERT_LIMIT,
    MAX_ANOMALY_HISTORY_LIMIT,
    validate_tool_arguments,
)

ALLOWED_METRICS = {
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds"
}

def validate_metric(metric):

    if not isinstance(metric, str):
        return False

    return metric in ALLOWED_METRICS

def get_anomaly_history(metric: str, limit: int = 10):

    if not validate_metric(metric):
        return {"error": "Unsupported metric."}

    if (
        type(limit) is not int
        or not 1 <= limit <= MAX_ANOMALY_HISTORY_LIMIT
    ):
        return {
            "error": (
                "Limit must be an integer between 1 and "
                f"{MAX_ANOMALY_HISTORY_LIMIT}."
            )
        }

    try:
        query = """
            SELECT date, metric, current_value, baseline,
                   percentage_deviation, zscore,
                   modified_zscore, votes, severity
            FROM anomalies
            WHERE metric = ?
            ORDER BY date DESC
            LIMIT ?
        """

        with database_connection(DB_PATH) as connection:
            df = pd.read_sql_query(
                query,
                connection,
                params=(metric, limit)
            )

        return df.to_dict(orient="records")

    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "Anomaly history query failed (%s).",
            type(error).__name__,
        )
        return {
            "error": "Database query failed.",
        }

def get_metric_summary(metric: str):

    if not validate_metric(metric):
        return {"error": "Unsupported metric."}

    try:

        df = pd.read_excel(get_business_data_path())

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

    except Exception as error:
        logger.error(
            "Metric summary failed (%s).",
            type(error).__name__,
        )

        return {
            "error": "Unable to calculate metric summary."
        }

def get_active_alerts(limit=None):

    limit = MAX_ACTIVE_ALERT_LIMIT if limit is None else limit
    if (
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

    try:
        query = """
            SELECT metric, first_detected,
                   last_detected, severity, status
            FROM alerts
            WHERE status IN ('Open', 'Acknowledged')
            ORDER BY last_detected DESC
        """

        with database_connection(DB_PATH) as connection:
            cursor = connection.cursor()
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

    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "Active alert query failed (%s).",
            type(error).__name__,
        )

        return {
            "error": "Unable to retrieve active alerts."
        }

def execute_tool(function_name, arguments):

    if not isinstance(function_name, str) or function_name not in ALLOWED_TOOL_NAMES:
        logger.warning("Rejected unknown tool request.")
        return {"error": "Tool not permitted."}

    if not validate_tool_arguments(function_name, arguments):
        logger.warning(
            "Rejected invalid arguments for tool: %s",
            function_name,
        )
        return {"error": "Invalid tool arguments."}

    arguments = dict(arguments)
    logger.info("Tool requested: %s", function_name)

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
            return {"error": "Tool not permitted."}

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

    except Exception as error:

        elapsed = time.perf_counter() - start_time

        logger.error(
            "Tool execution failed | tool=%s | error_type=%s | duration=%.3f seconds",
            function_name,
            type(error).__name__,
            elapsed,
        )

        return {
            "error": "Tool execution failed."
        }