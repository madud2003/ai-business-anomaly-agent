def generate_insight(row):

    metric = row["metric"]
    deviation = row["deviation_pct"]
    severity = row["severity"]

    direction = (
        "increased"
        if deviation > 0
        else "decreased"
    )

    magnitude = abs(deviation)

    # Business interpretation
    explanations = {
        "revenue": {
            "increase": "Revenue growth may reflect increased sales or higher transaction values.",
            "decrease": "Revenue decline may indicate weaker sales performance."
        },
        "orders": {
            "increase": "Order volume has increased.",
            "decrease": "Order volume has declined."
        },
        "traffic": {
            "increase": "Website traffic has increased.",
            "decrease": "Website traffic has declined."
        },
        "conversion_rate": {
            "increase": "A larger proportion of visitors are converting.",
            "decrease": "A smaller proportion of visitors are converting."
        },
        "marketing_spend": {
            "increase": "Marketing expenditure has increased.",
            "decrease": "Marketing expenditure has decreased."
        },
        "refunds": {
            "increase": "Refund activity has increased, potentially affecting revenue quality.",
            "decrease": "Refund activity has decreased."
        }
    }

    explanation = explanations.get(
        metric,
        {}
    ).get(
        direction,
        "The metric has changed."
    )

    if severity == "Anomaly":
        priority = "High priority"
    elif severity == "Moderate":
        priority = "Monitor"
    else:
        priority = "Normal"

    insight = (
        f"{metric.replace('_', ' ').title()} {direction} "
        f"by {magnitude:.2f}% compared with its recent baseline. "
        f"{explanation}"
    )

    recommendation = {
        "revenue": {
            "increase": "Review sales drivers and determine whether the increase is sustainable.",
            "decrease": "Investigate sales volume, pricing and customer purchasing behavior."
        },
        "orders": {
            "increase": "Review demand, promotions and order sources.",
            "decrease": "Investigate demand, customer activity and purchase funnel performance."
        },
        "traffic": {
            "increase": "Review acquisition channels and traffic quality.",
            "decrease": "Check marketing activity, acquisition channels and website reach."
        },
        "conversion_rate": {
            "increase": "Review changes that may have improved the purchasing funnel.",
            "decrease": "Investigate landing pages, checkout flow and traffic sources."
        },
        "marketing_spend": {
            "increase": "Review campaign budgets and compare spending with revenue outcomes.",
            "decrease": "Check whether campaigns were paused or budgets reduced."
        },
        "refunds": {
            "increase": "Investigate refund reasons, product issues and customer complaints.",
            "decrease": "Review refund trends and ensure customer requests are being handled appropriately."
        }
    }

    action = recommendation.get(
        metric,
        {}
    ).get(
        direction,
        "Review the underlying business activity."
    )

    return {
        "metric": metric,
        "severity": priority,
        "direction": direction,
        "deviation_pct": round(deviation, 2),
        "insight": insight,
        "recommended_action": action
    }