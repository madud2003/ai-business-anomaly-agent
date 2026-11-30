import os
import smtplib
import ssl

import certifi
from email.message import EmailMessage
from dotenv import load_dotenv


load_dotenv()


SMTP_EMAIL = os.getenv("SMTP_EMAIL")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")
ALERT_RECEIVER = os.getenv("ALERT_RECEIVER")


def send_anomaly_email(alert):

    if not SMTP_EMAIL or not SMTP_PASSWORD or not ALERT_RECEIVER:
        raise ValueError("Email configuration is incomplete.")

    metric = alert["metric"]
    severity = alert["severity"]

    current_value = alert["current_value"]
    baseline = alert["baseline"]

    deviation = alert["percentage_deviation"]
    zscore = alert["zscore"]
    modified_zscore = alert["modified_zscore"]

    votes = alert["votes"]

    subject = f"Business Anomaly Alert: {metric}"

    body = f"""
BUSINESS ANOMALY DETECTED

Metric: {metric}
Severity: {severity}

Current Value: {current_value}
Baseline: {baseline}

Percentage Deviation: {deviation:.2f}%
Z-Score: {zscore}
Modified Z-Score: {modified_zscore}

Detector Votes: {votes}/3

Please investigate this metric.
"""

    message = EmailMessage()

    message["Subject"] = subject
    message["From"] = SMTP_EMAIL
    message["To"] = ALERT_RECEIVER

    message.set_content(body)

    context = ssl.create_default_context(cafile=certifi.where())

    with smtplib.SMTP(
        "smtp.gmail.com",
        587,
        timeout=20
    ) as server:

        server.ehlo()

        server.starttls(context=context)

        server.ehlo()

        server.login(
            SMTP_EMAIL,
            SMTP_PASSWORD
        )

        server.send_message(message)

    print(f"Email sent for {metric}")