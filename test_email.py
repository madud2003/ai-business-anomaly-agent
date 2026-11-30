from src.email_notifier import send_anomaly_email


test_alert = {
    "metric": "revenue",
    "severity": "Anomaly",
    "current_value": 5000,
    "baseline": 10000,
    "percentage_deviation": -50.0,
    "zscore": -3.5,
    "modified_zscore": -3.8,
    "votes": 3
}


send_anomaly_email(test_alert)