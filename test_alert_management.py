from src.alert_manager import (
    acknowledge_alert,
    resolve_alert,
    get_alerts
)


# Acknowledge an incident
acknowledge_alert("marketing_spend")


print("\nCURRENT ALERTS")

for alert in get_alerts():
    print(alert)


# Resolve an incident
resolve_alert("marketing_spend")


print("\nUPDATED ALERTS")

for alert in get_alerts():
    print(alert)