
def analyze_cross_metrics(report):

    findings = []

    if report.empty:
        return findings

    latest_date = report["date"].max()

    latest = report[report["date"] == latest_date]

    metrics = {}

    for _, row in latest.iterrows():

        if row["deviation_pct"] is None:
            continue

        if not isinstance(row["deviation_pct"], (int, float)):
            continue

        if row["deviation_pct"] != row["deviation_pct"]:
            continue

        metrics[row["metric"]] = {
            "deviation": row["deviation_pct"],
            "severity": row["severity"]
        }

    # Pattern 1: Traffic and conversion mismatch

    if "traffic" in metrics and "conversion_rate" in metrics:

        traffic_change = metrics["traffic"]["deviation"]
        conversion_change = metrics["conversion_rate"]["deviation"]

        if traffic_change > 20 and conversion_change < -10:

            findings.append({
                "title": "Traffic and conversion mismatch",
                "severity": "High",
                "explanation": (
                    "Traffic increased significantly while "
                    "conversion rate declined."
                ),
                "recommendation": (
                    "Investigate traffic sources, campaign targeting "
                    "and the customer purchasing funnel."
                )
            })

    # Pattern 2: Marketing spend and revenue mismatch

    if "marketing_spend" in metrics and "revenue" in metrics:

        spend_change = metrics["marketing_spend"]["deviation"]
        revenue_change = metrics["revenue"]["deviation"]

        if spend_change > 10 and revenue_change < -10:

            findings.append({
                "title": "Marketing spend and revenue mismatch",
                "severity": "High",
                "explanation": (
                    "Marketing spend increased while revenue declined."
                ),
                "recommendation": (
                    "Review campaign performance, advertising channels "
                    "and revenue generated from marketing activity."
                )
            })

    # Pattern 3: Refunds and revenue

    if "refunds" in metrics and "revenue" in metrics:

        refund_change = metrics["refunds"]["deviation"]
        revenue_change = metrics["revenue"]["deviation"]

        if refund_change > 20 and revenue_change < -10:

            findings.append({
                "title": "Refund pressure on business performance",
                "severity": "High",
                "explanation": (
                    "Refunds increased while revenue declined."
                ),
                "recommendation": (
                    "Investigate refund reasons, product quality "
                    "and customer complaints."
                )
            })

    # Pattern 4: Orders and revenue

    if "orders" in metrics and "revenue" in metrics:

        orders_change = metrics["orders"]["deviation"]
        revenue_change = metrics["revenue"]["deviation"]

        if orders_change > 10 and revenue_change < -10:

            findings.append({
                "title": "Revenue and order value mismatch",
                "severity": "Moderate",
                "explanation": (
                    "Orders increased while revenue declined, "
                    "suggesting average order value may have decreased."
                ),
                "recommendation": (
                    "Compare average order value, pricing, "
                    "discounting and product mix."
                )
            })

    return findings
