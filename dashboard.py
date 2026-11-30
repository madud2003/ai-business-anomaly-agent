import os
from datetime import datetime

import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from dotenv import load_dotenv

from src.data_loader import load_data
from src.metric_analyzer import analyze_metrics
from src.hybrid_detector import detect_hybrid_anomalies
from src.alert_manager import acknowledge_alert, resolve_alert
from src.business_reasoning import analyze_business_patterns
from src.llm_analyzer import generate_ai_analysis
from src.agent_tools import execute_tool
from src.agent_logger import logger
from src.multi_provider_agent import MultiProviderAgent
from src.providers.gemini_provider import GeminiProvider
from src.providers.nvidia_provider import NVIDIAProvider
from src.providers.provider_analytics import ProviderAnalytics
from src.providers.provider_monitor import ProviderMonitor
from src.providers.provider_router import ProviderRouter

DB_PATH = "anomaly_history.db"
FILE_PATH = "data/business_metrics.xlsx"


@st.cache_resource
def get_provider_runtime():
    load_dotenv()

    monitor = ProviderMonitor()
    providers = {}

    gemini_configured = bool(os.getenv("GEMINI_API_KEY"))
    monitor.register("gemini", available=gemini_configured)
    if gemini_configured:
        providers["gemini"] = GeminiProvider()

    nvidia_configured = bool(
        os.getenv("NVIDIA_API_KEY") and os.getenv("NVIDIA_MODEL")
    )
    monitor.register("nvidia", available=nvidia_configured)
    if nvidia_configured:
        providers["nvidia"] = NVIDIAProvider()

    router = ProviderRouter(providers, monitor)
    agent = MultiProviderAgent(router, execute_tool)
    analytics = ProviderAnalytics(monitor, router)
    return agent, analytics


def _format_seconds(value):
    return f"{value:.2f} s" if value is not None else "—"


def _format_timestamp(value):
    if value is None:
        return "—"
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M:%S")


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Business Anomaly Agent",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_business_data():

    df = load_data(FILE_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    return df


df = load_business_data()

analyzed_df = analyze_metrics(df)

hybrid_report = detect_hybrid_anomalies(analyzed_df)


# ==================================================
# DATABASE FUNCTIONS
# ==================================================

def get_alerts_from_database():

    connection = sqlite3.connect(DB_PATH)

    query = """
        SELECT
            id,
            metric,
            first_detected,
            last_detected,
            severity,
            status,
            notification_sent
        FROM alerts
        ORDER BY last_detected DESC
    """

    alerts = pd.read_sql_query(query, connection)

    connection.close()

    return alerts


def get_anomaly_history_from_database():

    connection = sqlite3.connect(DB_PATH)

    query = """
        SELECT *
        FROM anomalies
        ORDER BY date DESC
    """

    history = pd.read_sql_query(query, connection)

    connection.close()

    return history


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("📊 Monitoring")

st.sidebar.caption(
    "AI Business Anomaly Agent"
)

st.sidebar.divider()

st.sidebar.subheader("Date Filter")

minimum_date = df["date"].min().date()

maximum_date = df["date"].max().date()

selected_dates = st.sidebar.date_input(
    "Select date range",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date
)

metric_options = [
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds"
]

selected_metrics = st.sidebar.multiselect(
    "Select metrics",
    metric_options,
    default=["revenue", "traffic"]
)

severity_options = [
    "Moderate",
    "Anomaly",
    "Strong Anomaly"
]

selected_severities = st.sidebar.multiselect(
    "Select severity",
    severity_options,
    default=severity_options
)


# ==================================================
# FILTER DATA
# ==================================================

if len(selected_dates) == 2:

    start_date, end_date = selected_dates

else:

    start_date = minimum_date
    end_date = maximum_date


filtered_df = df[
    (df["date"].dt.date >= start_date) &
    (df["date"].dt.date <= end_date)
].copy()


filtered_report = hybrid_report[
    (hybrid_report["date"].dt.date >= start_date) &
    (hybrid_report["date"].dt.date <= end_date)
].copy()


filtered_report = filtered_report[
    filtered_report["metric"].isin(selected_metrics)
]


filtered_report = filtered_report[
    filtered_report["severity"].isin(selected_severities)
]


# ==================================================
# HEADER
# ==================================================

st.title("📊 AI Business Anomaly Agent")

st.markdown(
    "### Business performance monitoring and anomaly intelligence"
)

st.caption(
    "Statistical monitoring • Anomaly detection • Incident management"
)

st.divider()


# ==================================================
# EXECUTIVE OVERVIEW
# ==================================================

st.subheader("Executive Overview")


if filtered_df.empty:

    st.warning("No data available for the selected dates.")

else:

    latest_data = filtered_df.iloc[-1]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Revenue",
        f"{latest_data['revenue']:,.2f}"
    )

    col2.metric(
        "Orders",
        f"{latest_data['orders']:,.0f}"
    )

    col3.metric(
        "Traffic",
        f"{latest_data['traffic']:,.0f}"
    )

    col4.metric(
        "Refunds",
        f"{latest_data['refunds']:,.2f}"
    )


# ==================================================
# ACTIVE INCIDENT SUMMARY
# ==================================================

alerts = get_alerts_from_database()

active_alerts = alerts[
    alerts["status"].isin(["Open", "Acknowledged"])
]


open_count = (
    active_alerts["status"] == "Open"
).sum()


acknowledged_count = (
    active_alerts["status"] == "Acknowledged"
).sum()


col1, col2, col3 = st.columns(3)


col1.metric(
    "Active Incidents",
    len(active_alerts)
)


col2.metric(
    "Open",
    int(open_count)
)


col3.metric(
    "Acknowledged",
    int(acknowledged_count)
)


st.divider()


# ==================================================
# BUSINESS TRENDS
# ==================================================

st.subheader("Business Trends")


if not filtered_df.empty:

    if "revenue" in selected_metrics:

        revenue_chart = px.line(
            filtered_df,
            x="date",
            y="revenue",
            title="Revenue Trend",
            markers=True
        )

        st.plotly_chart(
            revenue_chart,
            use_container_width=True
        )


    if "traffic" in selected_metrics:

        traffic_chart = px.line(
            filtered_df,
            x="date",
            y="traffic",
            title="Website Traffic",
            markers=True
        )

        st.plotly_chart(
            traffic_chart,
            use_container_width=True
        )


    if "orders" in selected_metrics:

        orders_chart = px.line(
            filtered_df,
            x="date",
            y="orders",
            title="Orders Trend",
            markers=True
        )

        st.plotly_chart(
            orders_chart,
            use_container_width=True
        )


    if "conversion_rate" in selected_metrics:

        conversion_chart = px.line(
            filtered_df,
            x="date",
            y="conversion_rate",
            title="Conversion Rate",
            markers=True
        )

        st.plotly_chart(
            conversion_chart,
            use_container_width=True
        )


    if "marketing_spend" in selected_metrics:

        marketing_chart = px.line(
            filtered_df,
            x="date",
            y="marketing_spend",
            title="Marketing Spend",
            markers=True
        )

        st.plotly_chart(
            marketing_chart,
            use_container_width=True
        )


    if "refunds" in selected_metrics:

        refunds_chart = px.line(
            filtered_df,
            x="date",
            y="refunds",
            title="Refund Trends",
            markers=True
        )

        st.plotly_chart(
            refunds_chart,
            use_container_width=True
        )


else:

    st.info("No business data available for this date range.")


# ==================================================
# ANOMALY MONITORING
# ==================================================

st.divider()

st.subheader("Anomaly Intelligence")


if filtered_report.empty:

    st.success(
        "No anomalies matching the selected filters."
    )

else:

    display_columns = [
        "date",
        "metric",
        "current_value",
        "baseline",
        "percentage_deviation",
        "zscore",
        "modified_zscore",
        "votes",
        "severity"
    ]

    anomaly_table = filtered_report[
        display_columns
    ].copy()

    anomaly_table = anomaly_table.sort_values(
        "date",
        ascending=False
    )

    st.dataframe(
        anomaly_table,
        use_container_width=True,
        hide_index=True
    )

# ==================================================
# BUSINESS REASONING
# ==================================================

st.divider()

st.subheader("🧠 Business Reasoning")


if not hybrid_report.empty:

    reasoning_date = hybrid_report["date"].max()

    reasoning_report = hybrid_report[
        hybrid_report["date"] == reasoning_date
    ].copy()


    findings = analyze_business_patterns(
        reasoning_report
    )


    for finding in findings:

        if finding["severity"] == "High":

            st.warning(
                f"⚠️ {finding['pattern']}"
            )

        elif finding["severity"] == "Moderate":

            st.info(
                f"ℹ️ {finding['pattern']}"
            )

        else:

            st.success(
                finding["pattern"]
            )


        st.markdown(
            f"**Observation:** {finding['observation']}"
        )

        st.markdown(
            f"**Possible explanation:** "
            f"{finding['hypothesis']}"
        )

        st.markdown(
            f"**Recommended investigation:** "
            f"{finding['recommendation']}"
        )

        st.divider()

# ==================================================
# DEVIATION VISUALIZATION
# ==================================================

if not filtered_report.empty:

    st.subheader("Metric Deviation")

    deviation_chart = px.bar(
        filtered_report,
        x="metric",
        y="percentage_deviation",
        color="severity",
        title="Percentage Deviation from Baseline",
        hover_data=[
            "current_value",
            "baseline",
            "votes"
        ]
    )

    st.plotly_chart(
        deviation_chart,
        use_container_width=True
    )


# ==================================================
# INCIDENT MANAGEMENT
# ==================================================

st.divider()

st.subheader("Incident Management")


alerts = get_alerts_from_database()

active_alerts = alerts[
    alerts["status"].isin(["Open", "Acknowledged"])
]


if active_alerts.empty:

    st.success("No active incidents.")

else:

    for _, alert in active_alerts.iterrows():

        alert_id = alert["id"]

        metric = alert["metric"]

        severity = alert["severity"]

        status = alert["status"]

        with st.container(border=True):

            col1, col2, col3 = st.columns([2, 1, 1])

            col1.markdown(
                f"### {metric.replace('_', ' ').title()}"
            )

            col2.markdown(
                f"**Severity:** {severity}"
            )

            col3.markdown(
                f"**Status:** {status}"
            )


            st.caption(
                f"First detected: {alert['first_detected']}"
            )

            st.caption(
                f"Last detected: {alert['last_detected']}"
            )


            action_col1, action_col2 = st.columns(2)


            if status == "Open":

                if action_col1.button(
                    "Acknowledge",
                    key=f"ack_{alert_id}"
                ):

                    acknowledge_alert(metric)

                    st.rerun()


            if action_col2.button(
                "Resolve",
                key=f"resolve_{alert_id}"
            ):

                resolve_alert(metric)

                st.rerun()

# ==================================================
# AI BUSINESS ANALYSIS
# ==================================================

st.divider()

st.subheader("🤖 AI Business Analysis")

if not hybrid_report.empty:

    latest_date = hybrid_report["date"].max()

    latest_report = hybrid_report[
        hybrid_report["date"] == latest_date
    ].copy()

    metric_evidence = latest_report[
        [
            "metric",
            "current_value",
            "baseline",
            "percentage_deviation",
            "zscore",
            "modified_zscore",
            "votes",
            "severity"
        ]
    ].to_dict(orient="records")

    findings = analyze_business_patterns(
        latest_report
    )

    if st.button("Generate AI Analysis"):

        with st.spinner("Gemini is analyzing your business data..."):

            try:

                ai_report = generate_ai_analysis(
                    metric_evidence,
                    findings
                )

                st.markdown("### AI Investigation Report")
                st.markdown(ai_report)

            except Exception as error:

                st.error(
                    f"AI analysis failed: {error}"
                )                
# ==================================================
# HISTORICAL ANOMALIES
# ==================================================

st.divider()

st.subheader("Historical Anomaly Records")


history = get_anomaly_history_from_database()


if history.empty:

    st.info("No anomaly history available.")

else:

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "AI Business Anomaly Agent | Monitoring Dashboard"
)

if st.button(
    "Clear Conversation",
    width="stretch"
):

    st.session_state.agent_chat_history = []

    st.rerun()


# ==========================================
# AI BUSINESS AGENT
# ==========================================

st.header("🤖 AI Business Investigation Agent")

st.caption(
    "Ask questions about anomalies, business metrics "
    "and active incidents."
)

# Initialize conversation history
if "agent_chat_history" not in st.session_state:
    st.session_state.agent_chat_history = []

# Display previous messages
for message in st.session_state.agent_chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# User input
user_question = st.chat_input(
    "Ask the business anomaly agent..."
)

if user_question:

    # Store user question
    st.session_state.agent_chat_history.append({
        "role": "user",
        "content": user_question
    })

    # Display user question
    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate agent response
    with st.chat_message("assistant"):

        with st.spinner("Agent is investigating..."):

            try:
                multi_provider_agent, _ = get_provider_runtime()
                result = multi_provider_agent.run_result(
                    user_question,
                    conversation=st.session_state.agent_chat_history[:-1],
                )
                answer = result.content
                st.caption(
                    f"Response: {result.source.replace('_', ' ')} "
                    f"({result.status.replace('_', ' ')})"
                )
                if result.error_category:
                    st.caption(f"Provider error category: {result.error_category}")

                st.markdown(answer)

            except Exception as error:

                answer = (
                    "The agent encountered an error "
                    "while processing your question."
                )

                st.error(answer)
                logger.error(
                    "Dashboard agent request failed (%s).",
                    type(error).__name__,
                )

        # Store assistant response
        st.session_state.agent_chat_history.append({
            "role": "assistant",
            "content": answer
        })


# ==================================================
# PROVIDER ANALYTICS
# ==================================================

st.divider()
st.header("Provider Analytics")
st.caption(
    "Provider metrics reflect requests made through the multi-provider agent. "
    "Rendering this section does not call provider APIs."
)

_, provider_analytics = get_provider_runtime()
provider_metrics = provider_analytics.get_provider_metrics()
summary = provider_analytics.get_summary()

kpi_columns = st.columns(7)
classified_error_count = sum(summary["error_counts"].values())
kpis = [
    ("Providers registered", summary["providers_registered"]),
    ("Healthy providers", summary["healthy_providers"]),
    ("Request attempts", summary["request_attempts"]),
    ("Successful requests", summary["successful_requests"]),
    ("Failures", summary["failed_requests"]),
    ("Failover events", summary["failover_events"]),
    ("Classified errors", classified_error_count),
]
for column, (label, value) in zip(kpi_columns, kpis):
    column.metric(label, value)

st.subheader("Provider status")
if not provider_metrics:
    st.info("No providers are registered.")
else:
    for row_start in range(0, len(provider_metrics), 2):
        columns = st.columns(2)
        for column, provider in zip(
            columns,
            provider_metrics[row_start:row_start + 2],
        ):
            with column.container(border=True):
                st.markdown(f"#### {provider['provider'].title()}")
                health = provider["health"]
                if health == "Healthy":
                    st.success(health)
                elif health == "Degraded":
                    st.warning(health)
                elif health in {"Suppressed", "Needs attention"}:
                    st.error(health)
                elif health in {"Unavailable", "Cooling down"}:
                    st.error(health)
                else:
                    st.info(health)

                status_columns = st.columns(2)
                status_columns[0].metric(
                    "Average latency",
                    _format_seconds(provider["average_latency"]),
                )
                status_columns[1].metric(
                    "Failures",
                    provider["failure_count"],
                )
                status_columns[0].metric(
                    "Success rate",
                    (
                        f"{provider['success_rate']:.1%}"
                        if provider["success_rate"] is not None
                        else "—"
                    ),
                )
                status_columns[1].metric(
                    "Cooldown",
                    (
                        f"Until {_format_timestamp(provider['cooldown_until'])}"
                        if provider["cooldown_active"]
                        else "Inactive"
                    ),
                )
                st.caption(
                    "Last successful request: "
                    f"{_format_timestamp(provider['last_success'])}"
                )
                st.caption(
                    "Recovery: "
                    f"{provider['recovery_status']}"
                )
                if provider["last_error_category"]:
                    st.caption(
                        f"Last error: {provider['last_error_category']}"
                    )
                if provider["needs_attention"]:
                    st.error(
                        f"Needs attention: {provider['suppression_reason']}."
                    )
                elif provider["suppressed"]:
                    expiration = (
                        "permanent"
                        if provider["suppression_permanent"]
                        else _format_timestamp(provider["suppressed_until"])
                    )
                    st.warning(
                        f"Suppressed for {provider['suppression_reason']} "
                        f"until {expiration}."
                    )
                if provider["error_counts"]:
                    st.caption(
                        "Classified failures: "
                        + ", ".join(
                            f"{category} {count}"
                            for category, count
                            in sorted(provider["error_counts"].items())
                        )
                    )

st.subheader("Provider performance")
latency_rows = [
    {
        "provider": provider["provider"],
        "average_latency_seconds": provider["average_latency"],
    }
    for provider in provider_metrics
    if provider["average_latency"] is not None
]
if latency_rows:
    latency_frame = pd.DataFrame(latency_rows).set_index("provider")
    st.markdown("**Average latency by provider**")
    st.bar_chart(latency_frame)
else:
    st.info("No successful provider latency measurements are available yet.")

request_rows = [
    {
        "provider": provider["provider"],
        "Successful": provider["successful_requests"],
        "Failed": provider["failed_requests"],
    }
    for provider in provider_metrics
    if provider["request_attempts"]
]
if request_rows:
    st.markdown("**Successful versus failed requests**")
    st.bar_chart(
        pd.DataFrame(request_rows).set_index("provider")
    )
else:
    st.info("No provider requests have been recorded yet.")

comparison_rows = [
    {
        "provider": provider["provider"],
        "average_latency_seconds": provider["average_latency"],
        "success_rate": provider["success_rate"],
        "request_attempts": provider["request_attempts"],
    }
    for provider in provider_metrics
    if (
        provider["average_latency"] is not None
        and provider["success_rate"] is not None
    )
]
if comparison_rows:
    st.markdown("**Performance comparison**")
    comparison_chart = px.scatter(
        pd.DataFrame(comparison_rows),
        x="average_latency_seconds",
        y="success_rate",
        size="request_attempts",
        color="provider",
        hover_name="provider",
        labels={
            "average_latency_seconds": "Average latency (seconds)",
            "success_rate": "Success rate",
            "request_attempts": "Request attempts",
        },
    )
    st.plotly_chart(comparison_chart, width="stretch")
else:
    st.info("A performance comparison will appear after provider requests.")

latency_history = provider_analytics.get_latency_history()
if latency_history:
    st.markdown("**Recent latency history**")
    latency_history_frame = pd.DataFrame(latency_history)
    latency_history_frame["timestamp"] = pd.to_datetime(
        latency_history_frame["timestamp"],
        unit="s",
    )
    latency_history_chart = px.line(
        latency_history_frame,
        x="timestamp",
        y="latency_seconds",
        color="provider",
        markers=True,
        labels={
            "timestamp": "Request time",
            "latency_seconds": "Latency (seconds)",
        },
    )
    st.plotly_chart(latency_history_chart, width="stretch")
else:
    st.info("No recent latency history is available.")

st.subheader("Routing visibility")
routing_info = provider_analytics.get_routing_info()
st.write(
    "**Eligible providers:**",
    ", ".join(routing_info["eligible_providers"]) or "None",
)
st.write(
    "**Preferred provider:**",
    routing_info["preferred_provider"] or "None",
)
if routing_info["ranking"]:
    st.write(
        "**Provider ranking:**",
        " → ".join(
            (
                f"{item['rank']}. {item['provider']} "
                f"({_format_seconds(item['average_latency'])})"
            )
            for item in routing_info["ranking"]
        ),
    )
else:
    st.write("**Provider ranking:** No providers are currently eligible.")
st.caption(
    "The preferred provider is the router's fastest eligible provider based "
    "on monitored average latency. Providers without measurements follow "
    "the router's registration order."
)

st.subheader("Recent failover events")
failover_history = provider_analytics.get_failover_history()
if failover_history:
    failover_frame = pd.DataFrame(failover_history)
    failover_frame["timestamp"] = pd.to_datetime(
        failover_frame["timestamp"],
        unit="s",
    )
    st.dataframe(
        failover_frame,
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No provider failover events have been recorded.")