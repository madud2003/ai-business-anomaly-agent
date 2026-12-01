import re
from collections.abc import Callable, Mapping
from typing import Any

from src.agent_logger import logger
from src.agent_tools import ALLOWED_METRICS
from src.business_reasoning import analyze_business_patterns

FALLBACK_RESPONSE = (
    "The business analysis service is currently unavailable. "
    "Please try again later."
)


class DeterministicFallback:
    def __init__(
        self,
        tool_dispatcher: Callable[[str, dict[str, Any]], Any],
        max_records: int = 5,
    ):
        if not callable(tool_dispatcher):
            raise TypeError("tool_dispatcher must be callable.")
        if type(max_records) is not int or max_records < 1:
            raise ValueError("max_records must be a positive integer.")

        self.tool_dispatcher = tool_dispatcher
        self.max_records = max_records

    def respond(
        self,
        query: str,
        *,
        provider_message: str | None = None,
    ) -> str:
        normalized_query = query.lower()
        metric = self._find_metric(normalized_query)
        alert_requested = any(
            word in normalized_query
            for word in ("alert", "incident", "unresolved")
        )
        anomaly_requested = any(
            word in normalized_query
            for word in ("anomaly", "anomalies", "history")
        )
        patterns_requested = any(
            word in normalized_query
            for word in ("pattern", "explain", "insight", "why", "business trend")
        )
        summary_requested = any(
            word in normalized_query
            for word in (
                "average", "avg", "mean", "summary", "statistics",
                "maximum", "max", "highest", "minimum", "min", "latest",
            )
        )

        sections = []
        history_by_metric = {}

        if alert_requested:
            alerts = self._dispatch("get_active_alerts", {"limit": 10})
            sections.append(self._format_alerts(alerts))

        if anomaly_requested:
            metrics = [metric] if metric else sorted(ALLOWED_METRICS)
            for name in metrics:
                history_by_metric[name] = self._dispatch(
                    "get_anomaly_history",
                    {"metric": name, "limit": self.max_records},
                )
                sections.append(
                    self._format_anomalies(
                        name,
                        history_by_metric[name],
                    )
                )

        if metric and (summary_requested or not anomaly_requested and not alert_requested):
            summary = self._dispatch(
                "get_metric_summary",
                {"metric": metric},
            )
            sections.append(self._format_summary(metric, summary))

        if patterns_requested:
            if not history_by_metric:
                for name in sorted(ALLOWED_METRICS):
                    history_by_metric[name] = self._dispatch(
                        "get_anomaly_history",
                        {"metric": name, "limit": 1},
                    )
            sections.append(self._format_patterns(history_by_metric))

        if not sections:
            return FALLBACK_RESPONSE

        heading = (
            provider_message
            or "LLM providers are unavailable; this response uses local "
            "deterministic business tools."
        )
        return f"{heading}\n\n" + "\n\n".join(sections)

    @staticmethod
    def _find_metric(query: str) -> str | None:
        aliases = {
            "orders": ("order",),
            "conversion_rate": ("conversion rate",),
            "marketing_spend": ("marketing spend",),
            "refunds": ("refund",),
        }
        for metric in sorted(ALLOWED_METRICS, key=len, reverse=True):
            names = (metric.replace("_", " "), *aliases.get(metric, ()))
            for name in names:
                if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", query):
                    return metric
        return None

    def _dispatch(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        try:
            return self.tool_dispatcher(tool_name, arguments)
        except Exception as error:
            logger.warning(
                "Deterministic fallback tool failed | tool=%s | error=%s",
                tool_name,
                type(error).__name__,
            )
            return {"error": "Local lookup failed."}

    @staticmethod
    def _format_summary(metric: str, result: Any) -> str:
        if not isinstance(result, Mapping) or "error" in result:
            return f"No local summary is available for {metric}."

        fields = (
            ("mean", "average"),
            ("median", "median"),
            ("minimum", "minimum"),
            ("maximum", "maximum"),
            ("latest_value", "latest value"),
            ("data_points", "data points"),
        )
        details = [
            f"{label}: {result[key]}"
            for key, label in fields
            if key in result
        ]
        return f"Local summary for {metric}: " + "; ".join(details) + "."

    @staticmethod
    def _format_anomalies(metric: str, result: Any) -> str:
        if not isinstance(result, list):
            return f"Local anomaly history is unavailable for {metric}."
        if not result:
            return f"No recent {metric} anomalies were found."

        lines = [f"Recent {metric} anomalies:"]
        for record in result:
            if not isinstance(record, Mapping):
                continue
            date = record.get("date", "date unavailable")
            severity = record.get("severity", "severity unavailable")
            value = record.get("current_value", "value unavailable")
            deviation = record.get(
                "percentage_deviation",
                "deviation unavailable",
            )
            lines.append(
                f"- {date}: {severity}; value {value}; deviation {deviation}%."
            )
        return "\n".join(lines)

    @staticmethod
    def _format_alerts(result: Any) -> str:
        if not isinstance(result, list):
            return "Active alert details are unavailable from local storage."
        if not result:
            return "No active alerts were found."

        lines = ["Active alerts:"]
        for alert in result:
            if not isinstance(alert, Mapping):
                continue
            lines.append(
                "- "
                f"{alert.get('metric', 'unknown metric')} "
                f"({alert.get('severity', 'severity unavailable')}, "
                f"{alert.get('status', 'status unavailable')}); last detected "
                f"{alert.get('last_detected', 'unknown')}."
            )
        return "\n".join(lines)

    @staticmethod
    def _format_patterns(history_by_metric: Mapping[str, Any]) -> str:
        import pandas as pd

        records = []
        for metric, result in history_by_metric.items():
            if not isinstance(result, list):
                continue
            for record in result:
                if isinstance(record, Mapping):
                    records.append({
                        "metric": metric,
                        "percentage_deviation": record.get(
                            "percentage_deviation"
                        ),
                    })

        findings = analyze_business_patterns(
            pd.DataFrame(
                records,
                columns=["metric", "percentage_deviation"],
            )
        )
        lines = ["Deterministic business patterns:"]
        for finding in findings:
            lines.append(
                f"- {finding['pattern']} ({finding['severity']}): "
                f"{finding['observation']} {finding['recommendation']}"
            )
        return "\n".join(lines)
