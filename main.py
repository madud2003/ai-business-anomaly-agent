import sqlite3

from src.business_reasoning import (
    analyze_business_patterns,
    format_business_summary,
)
from src.config import ConfigurationError
from src.data_loader import DataLoadError, load_data
from src.data_validator import validate_data
from src.metric_analyzer import analyze_metrics
from src.hybrid_detector import detect_hybrid_anomalies
from src.alert_manager import (
    auto_resolve_alerts,
    get_alerts,
    get_pending_email_alerts,
    manage_alerts,
    mark_email_alert_sent,
)
from src.database import (
    get_anomaly_history,
    initialize_database,
    save_anomalies,
)
from src.email_notifier import (
    EmailConfigurationError,
    EmailDeliveryError,
    email_is_configured,
    send_anomaly_email,
    validate_email_configuration,
)
from src.agent_logger import logger


class PipelineExecutionError(RuntimeError):
    """Raised when a scheduled business analysis cannot complete."""


def persist_latest_results(
    hybrid_report,
    business_findings=(),
    *,
    require_email=False,
):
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
        pending_emails = get_pending_email_alerts(flagged)
        history = get_anomaly_history()
        alerts = get_alerts()
    except (ConfigurationError, OSError, sqlite3.Error) as error:
        logger.error(
            "SQLite persistence failed (%s). Continuing with analysis.",
            type(error).__name__,
        )
        return [], [], [], False

    if not email_is_configured():
        if require_email:
            validate_email_configuration()
        if pending_emails:
            logger.info(
                "Email notification skipped; configure SMTP settings to deliver alerts."
            )
    else:
        for alert in pending_emails:
            try:
                send_anomaly_email(alert, business_findings)
            except EmailDeliveryError as error:
                logger.error(
                    "Email delivery failed | metric=%s | error=%s",
                    alert["metric"],
                    error,
                )
                raise
            else:
                try:
                    mark_email_alert_sent(alert["alert_id"])
                except (ConfigurationError, OSError, sqlite3.Error) as error:
                    raise PipelineExecutionError(
                        "Email was delivered, but its delivery status could "
                        f"not be saved ({type(error).__name__})."
                    ) from error

    return alerts, new_alerts, history, True


def run_pipeline(*, require_email=False) -> None:
    if require_email:
        validate_email_configuration()

    try:
        df = load_data()
    except DataLoadError as error:
        raise PipelineExecutionError(str(error)) from error

    issues = validate_data(df)

    print("\nDATA QUALITY REPORT")

    if issues:
        for issue in issues:
            print("-", issue)
    else:
        print("No data quality issues detected.")

    if issues:
        raise PipelineExecutionError(
            "Analysis stopped because the dataset failed validation."
        )

    analyzed_df = analyze_metrics(df)
    hybrid_report = detect_hybrid_anomalies(analyzed_df)
    latest_date = hybrid_report["date"].max()
    latest_report = hybrid_report[hybrid_report["date"] == latest_date]
    flagged = latest_report[latest_report["severity"] != "Normal"]
    business_findings = analyze_business_patterns(latest_report)

    print("\nBUSINESS SUMMARY")
    print(format_business_summary(business_findings))

    print("\nEMAIL NOTIFICATION SYSTEM")

    alerts, new_alerts, history, database_available = persist_latest_results(
        hybrid_report,
        business_findings,
        require_email=require_email,
    )
    if not database_available:
        print(
            "SQLite is unavailable; continuing without saved history or alerts."
        )
        if require_email:
            raise PipelineExecutionError(
                "Scheduled monitoring requires SQLite persistence."
            )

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

    print("\n" + "=" * 60)
    print("HYBRID ANOMALY DETECTION REPORT")
    print("=" * 60)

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
                round(row["percentage_deviation"], 2),
                "%",
            )
            print("Z-score:", round(row["zscore"], 2))
            print("Modified Z-score:", round(row["modified_zscore"], 2))
            print("Votes:", row["votes"], "/ 3")
            print("-" * 60)


def main() -> None:
    try:
        run_pipeline()
    except (
        EmailConfigurationError,
        EmailDeliveryError,
        PipelineExecutionError,
    ) as error:
        print(f"PIPELINE ERROR: {error}")
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()