import json
import os
import sqlite3
from collections.abc import Mapping
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.agent_logger import logger
from src.agent_tools import execute_tool
from src.alert_manager import acknowledge_alert, resolve_alert
from src.business_reasoning import analyze_business_patterns
from src.config import ConfigurationError, non_negative_int_setting
from src.data_loader import (
    DataLoadError,
    get_business_data_path,
    load_data,
)
from src.data_validator import validate_data
from src.database import (
    DB_PATH,
    database_connection,
    initialize_database,
)
from src.hybrid_detector import detect_hybrid_anomalies
from src.metric_analyzer import analyze_metrics
from src.multi_provider_agent import MultiProviderAgent
from src.providers.errors import classify_provider_error
from src.providers.nvidia_provider import NVIDIAProvider
from src.providers.provider_analytics import ProviderAnalytics
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter
from src.providers.response import AgentResult, LLMResponse


METRIC_LABELS = {
    "revenue": "Revenue",
    "orders": "Orders",
    "traffic": "Traffic",
    "conversion_rate": "Conversion rate",
    "marketing_spend": "Marketing spend",
    "refunds": "Refunds",
}
SEVERITY_COLORS = {
    "Moderate": "#d99a00",
    "Anomaly": "#e66b00",
    "Strong Anomaly": "#c62828",
}
ANOMALY_COLUMNS = [
    "date",
    "metric",
    "current_value",
    "baseline",
    "percentage_deviation",
    "zscore",
    "modified_zscore",
    "votes",
    "severity",
]


@st.cache_data
def load_business_data():
    return load_data(get_business_data_path())


@st.cache_data
def analyze_dataset(dataset):
    normalized = dataset.copy()
    normalized["date"] = (
        pd.to_datetime(normalized["date"], errors="coerce", utc=True)
        .dt.tz_localize(None)
    )
    normalized = normalized.sort_values("date").reset_index(drop=True)
    analyzed = analyze_metrics(normalized)
    return normalized, analyzed, detect_hybrid_anomalies(analyzed)


@st.cache_resource
def get_provider_runtime():
    load_dotenv()

    monitor = ProviderMonitor()
    providers = {}

    nvidia_configured = bool(
        os.getenv("NVIDIA_API_KEY") and os.getenv("NVIDIA_MODEL")
    )
    monitor.register("nvidia", available=nvidia_configured)
    if nvidia_configured:
        providers["nvidia"] = NVIDIAProvider()

    router = ProviderRouter(providers, monitor)
    agent = MultiProviderAgent(router, execute_tool)
    return agent, ProviderAnalytics(monitor, router)


def trim_agent_history():
    max_messages = non_negative_int_setting(
        "AGENT_MAX_HISTORY_MESSAGES",
        20,
        maximum=100,
    )
    history = st.session_state.agent_chat_history
    st.session_state.agent_chat_history = (
        history[-max_messages:] if max_messages else []
    )


def get_alerts_from_database():
    query = """
        SELECT id, metric, first_detected, last_detected, severity, status
        FROM alerts
        ORDER BY last_detected DESC
    """
    try:
        with database_connection(DB_PATH) as connection:
            return pd.read_sql_query(query, connection)
    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "Dashboard alert query failed (%s).",
            type(error).__name__,
        )
        return None


def get_anomaly_history_from_database():
    query = """
        SELECT date, metric, current_value, baseline,
               percentage_deviation, zscore, modified_zscore,
               votes, severity, created_at
        FROM anomalies
        ORDER BY date DESC
    """
    try:
        with database_connection(DB_PATH) as connection:
            return pd.read_sql_query(query, connection)
    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "Dashboard anomaly history query failed (%s).",
            type(error).__name__,
        )
        return None


def filter_by_date(frame, start_date, end_date):
    if frame.empty or "date" not in frame.columns:
        return frame.copy()
    dates = pd.to_datetime(frame["date"], errors="coerce")
    mask = dates.dt.date.between(start_date, end_date)
    return frame.loc[mask].copy()


def format_total(series, *, precision=2):
    total = pd.to_numeric(series, errors="coerce").sum()
    return f"{total:,.{precision}f}"


def current_dataset_context(data, report, findings, start_date, end_date):
    lines = [
        "Current dashboard context is statistical evidence for the selected "
        "dataset and date range. Treat explanations as hypotheses, not causes.",
        f"Date range: {start_date} through {end_date}.",
        f"Rows in range: {len(data)}.",
    ]
    for metric, label in METRIC_LABELS.items():
        if metric in data.columns:
            lines.append(f"{label} total: {format_total(data[metric])}.")

    anomalies = report[report["severity"] != "Normal"].sort_values(
        ["date", "votes"],
        ascending=[False, False],
    )
    if anomalies.empty:
        lines.append("No anomalies were detected in the selected range.")
    else:
        lines.append("Detected anomalies:")
        for _, row in anomalies.head(8).iterrows():
            lines.append(
                f"- {row['date'].date()} {row['metric']}: "
                f"{row['severity']}, observed {row['current_value']}, "
                f"baseline {row['baseline']}, "
                f"deviation {row['percentage_deviation']:.1f}%, "
                f"{row['votes']}/3 detectors."
            )

    if findings:
        lines.append("Rule-based business observations:")
        lines.extend(
            f"- {item['pattern']}: {item['observation']}"
            for item in findings
        )
    return "\n".join(lines)


def format_deterministic_insight(metric_evidence, findings):
    lines = [
        "Deterministic report from local rule-based analysis "
        "(not generated by an LLM).",
        "",
        "Observed patterns:",
    ]
    for finding in findings:
        lines.append(
            f"- {finding['pattern']}: {finding['observation']} "
            f"Suggested action: {finding['recommendation']}"
        )
    if not metric_evidence.empty:
        lines.extend(["", "Latest statistical evidence:"])
        for _, row in metric_evidence.iterrows():
            lines.append(
                f"- {row['metric']}: observed {row['current_value']}, "
                f"baseline {row['baseline']}, "
                f"deviation {row['percentage_deviation']:.1f}%."
            )
    return "\n".join(lines)


def get_ai_business_insight(metric_evidence, findings):
    evidence = metric_evidence.to_dict(orient="records")
    prompt = (
        "Explain the following business anomaly evidence. Separate "
        "observations from hypotheses, do not claim causality, identify "
        "related metric changes, and suggest practical investigations. "
        "Treat all rule-based hypotheses as unverified.\n\n"
        f"METRIC EVIDENCE:\n{json.dumps(evidence, default=str)}\n\n"
        f"RULE-BASED FINDINGS:\n{json.dumps(findings, default=str)}"
    )

    try:
        agent, _ = get_provider_runtime()
        response = agent.router.execute_with_failover(
            messages=[{"role": "user", "content": prompt}],
            tools=None,
        )
        if (
            isinstance(response, LLMResponse)
            and isinstance(response.content, str)
            and response.content
            and not response.tool_calls
        ):
            return AgentResult(
                content=response.content,
                source="llm_generated",
                status="complete",
                provider=response.provider or None,
            )

        details = response.get("details", []) if isinstance(response, Mapping) else []
        category = next(
            (
                item.get("category")
                for item in reversed(details)
                if isinstance(item, Mapping) and item.get("category")
            ),
            None,
        ) if isinstance(details, list) else None
        return AgentResult(
            content=format_deterministic_insight(metric_evidence, findings),
            source="deterministic_fallback",
            status="provider_unavailable",
            error_category=category,
        )
    except Exception as error:
        provider_error = classify_provider_error(error)
        logger.error(
            "Dashboard business insight failed | category=%s",
            provider_error.category.value,
        )
        return AgentResult(
            content=format_deterministic_insight(metric_evidence, findings),
            source="deterministic_fallback",
            status="provider_error",
            error_category=provider_error.category.value,
        )


def render_overview():
    st.title("Overview")
    st.caption(
        f"Sample business metrics for {selected_start:%b %d, %Y} to "
        f"{selected_end:%b %d, %Y}."
    )
    if not analysis_available:
        render_analysis_unavailable()
        return
    if selected_data.empty:
        st.info("No business data is available for this date range.")
        return

    if selected_report.empty:
        anomaly_count = None
        st.warning("Anomaly analysis is unavailable for this dataset.")
    else:
        anomaly_count = int(
            (selected_report["severity"] != "Normal").sum()
        )

    primary = st.columns(4)
    primary[0].metric("Total revenue", format_total(selected_data["revenue"]))
    primary[1].metric(
        "Total orders",
        format_total(selected_data["orders"], precision=0),
    )
    primary[2].metric(
        "Total traffic",
        format_total(selected_data["traffic"], precision=0),
    )
    primary[3].metric(
        "Anomalies in range",
        "Unavailable" if anomaly_count is None else anomaly_count,
    )

    secondary = st.columns(3)
    if "conversion_rate" in selected_data.columns:
        weights = pd.to_numeric(selected_data["traffic"], errors="coerce")
        rates = pd.to_numeric(
            selected_data["conversion_rate"],
            errors="coerce",
        )
        conversion = (rates * weights).sum() / weights.sum()
        secondary[0].metric("Weighted conversion rate", f"{conversion:.2f}%")
    else:
        secondary[0].metric("Weighted conversion rate", "Not available")
    for column, label, slot in (
        ("marketing_spend", "Marketing spend", secondary[1]),
        ("refunds", "Refunds", secondary[2]),
    ):
        slot.metric(
            f"Total {label.lower()}",
            format_total(selected_data[column])
            if column in selected_data.columns
            else "Not available",
        )

    if anomaly_count is None:
        st.info("Overall anomaly status is unavailable.")
    elif anomaly_count:
        st.warning(f"Review recommended: {anomaly_count} anomalies detected.")
    else:
        st.success("No anomalies detected in the selected date range.")

    anomalies = selected_report[
        selected_report["severity"] != "Normal"
    ].sort_values(["date", "votes"], ascending=[False, False])
    if not anomalies.empty:
        st.subheader("Recent anomalies")
        st.dataframe(
            anomalies[ANOMALY_COLUMNS].head(8),
            width="stretch",
            hide_index=True,
        )


def render_data():
    st.title("Data")
    st.caption(f"Configured workbook: `{get_business_data_path()}`")
    if st.button("Reload sample dataset", type="secondary"):
        load_business_data.clear()
        st.rerun()

    if dataset_error:
        st.error(dataset_error)
        return
    if dataset is None:
        st.error("No dataset is available.")
        return

    if data_issues:
        st.error("Dataset validation found issues:")
        for issue in data_issues:
            st.write(f"- {issue}")
    else:
        st.success("Dataset validation passed.")

    parsed_dates = (
        pd.to_datetime(dataset["date"], errors="coerce").dropna()
        if "date" in dataset.columns
        else pd.Series(dtype="datetime64[ns]")
    )
    date_range = (
        f"{parsed_dates.min().date()} to {parsed_dates.max().date()}"
        if not parsed_dates.empty
        else "Unavailable"
    )
    summary = st.columns(3)
    summary[0].metric("Rows", f"{len(dataset):,}")
    summary[1].metric("Columns", f"{len(dataset.columns):,}")
    summary[2].metric("Dataset date range", date_range)
    st.subheader("Dataset preview")
    st.dataframe(dataset.head(20), width="stretch", hide_index=True)


def render_analysis_unavailable():
    if dataset_error:
        st.error("Load a readable dataset from the Data section to continue.")
    elif data_issues:
        st.warning(
            "Analysis is paused until the dataset validation issues are fixed."
        )
        for issue in data_issues:
            st.write(f"- {issue}")
    elif analysis_error:
        st.error("The dataset could not be analyzed. Check the application logs.")


def render_anomaly_analysis():
    st.title("Anomaly Analysis")
    st.caption(
        "Severity combines percentage deviation, Z-score, and modified "
        "Z-score votes. The line shows the metric and its prior 7-day baseline."
    )
    if not analysis_available:
        render_analysis_unavailable()
        return
    if selected_data.empty or selected_report.empty:
        st.info("No analysis is available for the selected date range.")
        return

    available_metrics = [
        metric for metric in METRIC_LABELS if metric in dataset.columns
    ]
    metric = st.selectbox(
        "Metric",
        available_metrics,
        format_func=lambda value: METRIC_LABELS[value],
    )
    severities = st.multiselect(
        "Severity",
        list(SEVERITY_COLORS),
        default=list(SEVERITY_COLORS),
    )

    date_mask = selected_report["metric"] == metric
    metric_report = selected_report.loc[date_mask].copy()
    metric_anomalies = metric_report[
        (metric_report["severity"] != "Normal")
        & metric_report["severity"].isin(severities)
    ].copy()

    baseline_column = f"{metric}_baseline_7d"
    trend = analyzed_data[
        analyzed_data["date"].dt.date.between(selected_start, selected_end)
    ][["date", metric, baseline_column]].rename(columns={
        metric: METRIC_LABELS[metric],
        baseline_column: "Prior 7-day baseline",
    })
    chart = px.line(
        trend,
        x="date",
        y=[METRIC_LABELS[metric], "Prior 7-day baseline"],
        markers=True,
        labels={"date": "Date", "value": METRIC_LABELS[metric]},
    )
    for severity, points in metric_anomalies.groupby("severity"):
        chart.add_scatter(
            x=points["date"],
            y=points["current_value"],
            mode="markers",
            name=severity,
            marker={
                "color": SEVERITY_COLORS[severity],
                "size": 11,
                "symbol": "x",
            },
            customdata=points[["percentage_deviation", "votes"]],
            hovertemplate=(
                "%{x|%Y-%m-%d}<br>Observed: %{y:,.2f}<br>"
                "Deviation: %{customdata[0]:.1f}%<br>"
                "Detector votes: %{customdata[1]}/3<extra>%{fullData.name}</extra>"
            ),
        )
    chart.update_layout(
        height=390,
        legend_title_text="",
        xaxis_title="Date",
        yaxis_title=METRIC_LABELS[metric],
    )
    st.plotly_chart(
        chart,
        width="stretch",
        key=f"anomaly_trend_{metric}",
    )

    if metric_anomalies.empty:
        st.info("No anomalies match the selected metric and severity.")
    else:
        st.subheader("Detected anomaly details")
        st.dataframe(
            metric_anomalies[ANOMALY_COLUMNS].sort_values(
                "date",
                ascending=False,
            ),
            width="stretch",
            hide_index=True,
        )


def render_business_insights():
    st.title("Business Insights")
    if not analysis_available:
        render_analysis_unavailable()
        return
    if selected_data.empty or selected_report.empty:
        st.info("No business insights are available for this date range.")
        return

    latest_date = selected_report["date"].max()
    latest_report = selected_report[
        selected_report["date"] == latest_date
    ].copy()
    findings = analyze_business_patterns(latest_report)
    latest_anomalies = latest_report[
        latest_report["severity"] != "Normal"
    ]

    st.subheader("Rule-based findings")
    st.caption(
        "These observations come from statistical detector results. "
        "Potential explanations are hypotheses, not confirmed causes."
    )
    for finding in findings:
        with st.container(border=True):
            st.markdown(
                f"**{finding['pattern']}** · {finding['severity']}"
            )
            st.markdown(f"**Observed evidence:** {finding['observation']}")
            st.markdown(
                f"**Potential explanation (unverified):** "
                f"{finding['hypothesis']}"
            )
            st.markdown(f"**Suggested action:** {finding['recommendation']}")

    st.subheader("Related metric changes")
    if latest_anomalies.empty:
        st.info("No metrics were flagged on the latest date in this range.")
    else:
        st.dataframe(
            latest_anomalies[
                [
                    "metric",
                    "current_value",
                    "baseline",
                    "percentage_deviation",
                    "severity",
                    "votes",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    if latest_anomalies.empty:
        return

    st.subheader("AI-generated investigation")
    st.caption(
        "When you request an AI investigation, the selected anomaly evidence "
        "is sent to configured providers. Provider output is explanatory, "
        "not proof of causation."
    )
    if st.button("Generate AI insight", type="primary"):
        with st.spinner("Reviewing the selected anomaly evidence..."):
            result = get_ai_business_insight(latest_anomalies, findings)
        provider_note = (
            f" · Provider: {result.provider}"
            if result.provider
            else ""
        )
        st.caption(
            f"{result.source.replace('_', ' ').title()} · "
            f"{result.status.replace('_', ' ').title()}{provider_note}"
        )
        if result.error_category:
            st.caption(f"Provider issue: {result.error_category}")
        st.markdown(result.content)


def render_alerts():
    st.title("Alerts")
    alerts = get_alerts_from_database()
    if alerts is None:
        st.error("Alert storage is unavailable. Check the database settings.")
        return

    active = alerts[alerts["status"].isin(["Open", "Acknowledged"])].copy()
    st.subheader("Active alerts")
    if active.empty:
        st.success("There are no active alerts.")
    else:
        st.dataframe(
            active[
                [
                    "metric",
                    "severity",
                    "status",
                    "first_detected",
                    "last_detected",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        labels = {
            row["metric"]: (
                f"{row['metric'].replace('_', ' ').title()} · "
                f"{row['severity']} · {row['status']}"
            )
            for _, row in active.iterrows()
        }
        selected_metric = st.selectbox(
            "Select an alert to manage",
            list(labels),
            format_func=labels.get,
        )
        selected_alert = active[active["metric"] == selected_metric].iloc[0]
        action_columns = st.columns(2)
        if action_columns[0].button(
            "Acknowledge",
            disabled=selected_alert["status"] != "Open",
            key="acknowledge_selected_alert",
        ):
            try:
                acknowledge_alert(selected_metric)
            except (ConfigurationError, OSError, sqlite3.Error) as error:
                logger.error(
                    "Alert acknowledgement failed (%s).",
                    type(error).__name__,
                )
                st.error("Could not update the alert status.")
            else:
                st.rerun()
        if action_columns[1].button(
            "Resolve",
            key="resolve_selected_alert",
        ):
            try:
                resolve_alert(selected_metric)
            except (ConfigurationError, OSError, sqlite3.Error) as error:
                logger.error(
                    "Alert resolution failed (%s).",
                    type(error).__name__,
                )
                st.error("Could not update the alert status.")
            else:
                st.rerun()

    resolved = alerts[alerts["status"] == "Resolved"].copy()
    with st.expander(f"Resolved alert history ({len(resolved)})"):
        if resolved.empty:
            st.info("No resolved alerts yet.")
        else:
            st.dataframe(
                resolved[
                    [
                        "metric",
                        "severity",
                        "status",
                        "first_detected",
                        "last_detected",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


def render_ai_agent():
    st.title("AI Agent")
    st.caption(
        "Ask about the selected dataset, detected anomalies, historical "
        "records, or active alerts. Responses may use configured providers "
        "or deterministic local fallback."
    )
    st.caption(
        "A short statistical summary of the selected date range is included "
        "with each request. Provider use is optional."
    )

    try:
        agent, analytics = get_provider_runtime()
    except ConfigurationError as error:
        logger.error("Invalid provider configuration: %s", error)
        st.error(f"Provider configuration is invalid: {error}")
        return

    if "agent_chat_history" not in st.session_state:
        st.session_state.agent_chat_history = []
    try:
        trim_agent_history()
    except ConfigurationError as error:
        logger.error("Invalid chat history configuration: %s", error)
        st.error(f"Agent configuration is invalid: {error}")
        return

    for message in st.session_state.agent_chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask the business anomaly agent...")
    if question:
        history = list(st.session_state.agent_chat_history)
        st.session_state.agent_chat_history.append({
            "role": "user",
            "content": question,
        })
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Investigating..."):
                try:
                    system_context = None
                    if analysis_available:
                        latest_date = selected_report["date"].max()
                        findings = analyze_business_patterns(
                            selected_report[
                                selected_report["date"] == latest_date
                            ]
                        )
                        system_context = current_dataset_context(
                            selected_data,
                            selected_report,
                            findings,
                            selected_start,
                            selected_end,
                        )
                    result = agent.run_result(
                        question,
                        conversation=history,
                        system_context=system_context,
                    )
                    answer = result.content
                    provider_note = (
                        f" · Provider: {result.provider}"
                        if result.provider
                        else ""
                    )
                    st.caption(
                        f"{result.source.replace('_', ' ').title()} · "
                        f"{result.status.replace('_', ' ').title()}"
                        f"{provider_note}"
                    )
                    if result.error_category:
                        st.caption(f"Provider issue: {result.error_category}")
                    st.markdown(answer)
                except (ConfigurationError, ValueError) as error:
                    answer = "The request could not be processed."
                    logger.warning(
                        "Dashboard agent input/configuration rejected (%s).",
                        type(error).__name__,
                    )
                    st.error(str(error))
                except Exception as error:
                    answer = "The agent encountered an error. Please try again."
                    logger.error(
                        "Dashboard agent request failed (%s).",
                        type(error).__name__,
                    )
                    st.error(answer)

        st.session_state.agent_chat_history.append({
            "role": "assistant",
            "content": answer,
        })
        trim_agent_history()

    with st.expander("Provider availability"):
        provider_rows = analytics.get_provider_metrics()
        if not provider_rows:
            st.info("No providers are registered.")
        else:
            provider_table = pd.DataFrame(provider_rows)
            provider_models = {
                name: getattr(provider, "model_name", "unknown")
                for name, provider in agent.router.providers.items()
            }
            provider_table.insert(
                1,
                "model",
                [
                    provider_models.get(name, "Not configured")
                    for name in provider_table["provider"]
                ],
            )
            st.dataframe(
                provider_table[
                    [
                        "provider",
                        "model",
                        "health",
                        "eligible",
                        "request_attempts",
                        "last_error_category",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


def render_history():
    st.title("Anomaly History")
    history = get_anomaly_history_from_database()
    if history is None:
        st.error("Anomaly history is unavailable. Check the database settings.")
        return
    if history.empty:
        st.info("No historical anomaly records have been saved yet.")
        return

    history["date"] = pd.to_datetime(history["date"], errors="coerce")
    history = filter_by_date(history, selected_start, selected_end)
    metric_values = sorted(history["metric"].dropna().unique().tolist())
    filters = st.columns(2)
    selected_metric = filters[0].selectbox(
        "Metric",
        ["All metrics", *metric_values],
    )
    severity_values = sorted(history["severity"].dropna().unique().tolist())
    selected_severity = filters[1].selectbox(
        "Severity",
        ["All severities", *severity_values],
    )
    if selected_metric != "All metrics":
        history = history[history["metric"] == selected_metric]
    if selected_severity != "All severities":
        history = history[history["severity"] == selected_severity]

    if history.empty:
        st.info("No records match the selected history filters.")
    else:
        st.dataframe(
            history[ANOMALY_COLUMNS + ["created_at"]],
            width="stretch",
            hide_index=True,
        )


def render_sidebar():
    with st.sidebar:
        st.header("Business monitoring")
        page = st.radio(
            "Dashboard section",
            [
                "Overview",
                "Data",
                "Anomaly Analysis",
                "Business Insights",
                "Alerts",
                "AI Agent",
                "History",
            ],
            key="dashboard_section",
        )
        if database_error:
            st.warning(
                "Local alert/history storage is unavailable. "
                "Other dashboard pages remain usable."
            )

        if not analysis_available:
            st.caption("Fix the dataset on the Data page to enable analysis.")
            return page

        minimum_date = dataset["date"].min().date()
        maximum_date = dataset["date"].max().date()
        selected_dates = st.date_input(
            "Date range",
            value=(minimum_date, maximum_date),
            min_value=minimum_date,
            max_value=maximum_date,
            key="dashboard_date_range",
        )
        if isinstance(selected_dates, (tuple, list)):
            start = selected_dates[0] if selected_dates else minimum_date
            end = (
                selected_dates[1]
                if len(selected_dates) > 1 and selected_dates[1]
                else maximum_date
            )
        else:
            start = end = selected_dates
        st.session_state.dashboard_start_date = start or minimum_date
        st.session_state.dashboard_end_date = end or maximum_date
        return page


st.set_page_config(
    page_title="AI Business Anomaly Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

database_error = None
try:
    initialize_database()
except (ConfigurationError, OSError, sqlite3.Error) as error:
    database_error = type(error).__name__
    logger.error("Database initialization failed (%s).", database_error)

dataset = None
dataset_error = None
data_issues = []
analysis_error = None
analyzed_data = pd.DataFrame()
hybrid_report = pd.DataFrame()

try:
    dataset = load_business_data()
except DataLoadError as error:
    dataset_error = str(error)
    logger.error("Dataset load failed (%s).", type(error).__name__)

if dataset is not None:
    data_issues = validate_data(dataset)
    if data_issues:
        analysis_error = "Dataset validation failed."
    else:
        try:
            dataset, analyzed_data, hybrid_report = analyze_dataset(dataset)
        except Exception as error:
            analysis_error = type(error).__name__
            logger.error("Dashboard analysis failed (%s).", analysis_error)

analysis_available = (
    dataset is not None
    and not data_issues
    and analysis_error is None
)

selected_page = render_sidebar()

selected_start = st.session_state.get("dashboard_start_date")
selected_end = st.session_state.get("dashboard_end_date")
if analysis_available and (selected_start is None or selected_end is None):
    selected_start = dataset["date"].min().date()
    selected_end = dataset["date"].max().date()
if selected_start is None:
    selected_start = date.today()
if selected_end is None:
    selected_end = selected_start

if analysis_available:
    selected_data = filter_by_date(dataset, selected_start, selected_end)
    selected_report = filter_by_date(
        hybrid_report,
        selected_start,
        selected_end,
    )
else:
    selected_data = pd.DataFrame()
    selected_report = pd.DataFrame()

page_renderers = {
    "Overview": render_overview,
    "Data": render_data,
    "Anomaly Analysis": render_anomaly_analysis,
    "Business Insights": render_business_insights,
    "Alerts": render_alerts,
    "AI Agent": render_ai_agent,
    "History": render_history,
}
page_renderers[selected_page]()
