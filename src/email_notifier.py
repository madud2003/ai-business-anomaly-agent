import os
import smtplib
import ssl
from collections.abc import Sequence

import certifi
from email.message import EmailMessage
from dotenv import load_dotenv


class EmailConfigurationError(ValueError):
    """Raised when required SMTP settings are missing."""


class EmailDeliveryError(RuntimeError):
    """Raised when an email alert cannot be delivered."""


def _email_settings() -> tuple[str, str, str]:
    load_dotenv()
    settings = {
        "SMTP_EMAIL": os.getenv("SMTP_EMAIL", "").strip(),
        "SMTP_PASSWORD": os.getenv("SMTP_PASSWORD", "").strip(),
        "ALERT_RECEIVER": os.getenv("ALERT_RECEIVER", "").strip(),
    }
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise EmailConfigurationError(
            "Email settings are required: " + ", ".join(missing)
        )
    return (
        settings["SMTP_EMAIL"],
        settings["SMTP_PASSWORD"],
        settings["ALERT_RECEIVER"],
    )


def email_is_configured() -> bool:
    try:
        _email_settings()
    except EmailConfigurationError:
        return False
    return True


def validate_email_configuration() -> None:
    _email_settings()


def send_anomaly_email(alert, business_findings: Sequence[dict] = ()):
    sender, password, receiver = _email_settings()

    metric = alert["metric"]
    severity = alert["severity"]
    alert_date = alert.get("date", "latest dataset date")

    current_value = alert["current_value"]
    baseline = alert["baseline"]

    deviation = alert["percentage_deviation"]
    zscore = alert["zscore"]
    modified_zscore = alert["modified_zscore"]
    direction = "increased" if deviation >= 0 else "decreased"

    votes = alert["votes"]

    subject = f"Business Anomaly Alert: {metric}"

    explanation = ""
    if business_findings:
        from src.business_reasoning import format_business_summary

        explanation = (
            "\nBUSINESS SUMMARY\n\n"
            + format_business_summary(business_findings)
            + "\n"
        )

    body = f"""
BUSINESS ANOMALY DETECTED

Metric: {metric}
Severity: {severity}
Date: {alert_date}
Change: {metric} {direction} by {abs(deviation):.2f}% versus its baseline.

Current Value: {current_value}
Baseline: {baseline}

Percentage Deviation: {deviation:.2f}%
Z-Score: {zscore}
Modified Z-Score: {modified_zscore}

Detector Votes: {votes}/3

{explanation}
Please investigate this metric. Potential explanations are hypotheses,
not confirmed causes.
"""

    message = EmailMessage()

    message["Subject"] = subject
    message["From"] = sender
    message["To"] = receiver

    message.set_content(body)

    context = ssl.create_default_context(cafile=certifi.where())

    try:
        with smtplib.SMTP(
            "smtp.gmail.com",
            587,
            timeout=20
        ) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(sender, password)
            server.send_message(message)
    except (OSError, smtplib.SMTPException) as error:
        raise EmailDeliveryError(
            f"Unable to deliver the anomaly email ({type(error).__name__})."
        ) from error

    print(f"Email sent for {metric}")