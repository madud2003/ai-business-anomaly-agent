import sqlite3

from src.config import ConfigurationError
from src.data_loader import DataLoadError, load_data
from src.data_validator import validate_data
from src.metric_analyzer import analyze_metrics
from src.anomaly_detector import detect_anomalies
from src.insight_generator import generate_insight
from src.cross_metric_analyzer import analyze_cross_metrics
from src.statistical_detector import detect_statistical_anomalies
from src.hybrid_detector import detect_hybrid_anomalies
from src.database import (
    initialize_database,
    save_anomalies,
    get_anomaly_history
)
from src.alert_manager import (
    manage_alerts,
    get_alerts,
    acknowledge_alert,
    resolve_alert,
    auto_resolve_alerts
)
from src.email_notifier import send_anomaly_email
from src.agent_logger import logger

FILE_PATH = "data/business_metrics.xlsx"


def persist_latest_results(hybrid_report):
    try:
        initialize_database()

        latest_date = hybrid_report["date"].max()
        latest_report = hybrid_report[
            hybrid_report["date"] == latest_date
        ]
        flagged = latest_report[
            latest_report["severity"] != "Normal"
        ]

        auto_resolve_alerts(flagged["metric"].tolist())
        save_anomalies(flagged)
        new_alerts = manage_alerts(flagged)

        for alert in new_alerts:
            try:
                send_anomaly_email(alert)
            except Exception as error:
                logger.error(
                    "Email notification failed | metric=%s | error_type=%s",
                    alert.get("metric", "unknown"),
                    type(error).__name__,
                )

        return get_alerts(), new_alerts, get_anomaly_history(), True
    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "SQLite persistence failed (%s). Continuing with analysis.",
            type(error).__name__,
        )
        return [], [], [], False


# 1. Load data
try:
    df = load_data(FILE_PATH)
except DataLoadError as error:
    print(f"DATA LOAD ERROR: {error}")
    raise SystemExit(1) from error

# 2. Validate
issues = validate_data(df)

print("\nDATA QUALITY REPORT")

if issues:
    for issue in issues:
        print("-", issue)
else:
    print("No data quality issues detected.")

if issues:
    print("\nAnalysis stopped due to data quality issues.")
    raise SystemExit(1)

# 3. Analyze metrics
analyzed_df = analyze_metrics(df)

statistical_report = detect_statistical_anomalies(analyzed_df)

hybrid_report = detect_hybrid_anomalies(analyzed_df)

print("\nEMAIL NOTIFICATION SYSTEM")

alerts, new_alerts, history, database_available = persist_latest_results(
    hybrid_report
)
if not database_available:
    print("SQLite is unavailable; continuing without saved history or alerts.")

print("\n" + "=" * 60)
print("ACTIVE ALERTS")
print("=" * 60)

for alert in alerts:

    print("\nAlert ID:", alert[0])
    print("Metric:", alert[1])
    print("First detected:", alert[2])
    print("Last detected:", alert[3])
    print("Severity:", alert[4])
    print("Status:", alert[5])

print("\n" + "=" * 60)
print("ALERT MANAGEMENT")
print("=" * 60)

if not new_alerts:

    print("No new alerts created.")

else:

    print("New alerts created:", len(new_alerts))

    for row in new_alerts:

        print("\nMetric:", row["metric"])
        print("Severity:", row["severity"])

if database_available:
    print("\nAnomaly records saved to SQLite.")
else:
    print("\nAnomaly records were not saved.")

print("\n" + "=" * 60)
print("STORED ANOMALY HISTORY")
print("=" * 60)

for record in history[:10]:

    print(record)


# 4. Detect anomalies
report = detect_anomalies(analyzed_df)

# 5. Filter flagged metrics
flagged = report[
    report["severity"] != "Normal"
].copy()

# 6. Generate business insights
insights = []

for _, row in flagged.iterrows():

    insight = generate_insight(row)

    insights.append(insight)

cross_findings = analyze_cross_metrics(report)

print("\n" + "=" * 60)
print("HYBRID ANOMALY DETECTION REPORT")
print("=" * 60)

latest_date = hybrid_report["date"].max()

latest_report = hybrid_report[
    hybrid_report["date"] == latest_date
]

flagged = latest_report[
    latest_report["severity"] != "Normal"
]

if flagged.empty:

    print("No hybrid anomalies detected for the latest date.")

else:

    for _, row in flagged.iterrows():

        print("\nMetric:", row["metric"])
        print("Severity:", row["severity"])
        print("Current Value:", row["current_value"])
        print("Baseline:", row["baseline"])

        print(
            "Percentage Deviation:",
            round(row["percentage_deviation"], 2), "%"
        )

        print("Z-score:", round(row["zscore"], 2))

        print(
            "Modified Z-score:",
            round(row["modified_zscore"], 2)
        )

        print("Votes:", row["votes"], "/ 3")

        print("-" * 60)