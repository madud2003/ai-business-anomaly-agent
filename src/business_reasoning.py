import pandas as pd


def analyze_business_patterns(latest_report):

    findings = []

    # Create a dictionary of metric deviations
    deviations = {}

    for _, row in latest_report.iterrows():

        metric = row["metric"]

        deviation = row["percentage_deviation"]

        if pd.notna(deviation):

            deviations[metric] = deviation


    # ------------------------------------------
    # 1. Traffic increase + conversion decline
    # ------------------------------------------

    traffic = deviations.get("traffic")

    conversion = deviations.get("conversion_rate")

    if traffic is not None and conversion is not None:

        if traffic >= 20 and conversion <= -20:

            findings.append({
                "pattern": "Traffic-Conversion Mismatch",
                "severity": "High",
                "observation": (
                    "Traffic increased significantly "
                    "while conversion rate declined."
                ),
                "hypothesis": (
                    "The additional traffic may be less qualified, "
                    "or the purchasing funnel may have changed."
                ),
                "recommendation": (
                    "Review acquisition channels, landing pages, "
                    "traffic sources and the checkout funnel."
                )
            })


    # ------------------------------------------
    # 2. Marketing increase + revenue decline
    # ------------------------------------------

    marketing = deviations.get("marketing_spend")

    revenue = deviations.get("revenue")

    if marketing is not None and revenue is not None:

        if marketing >= 20 and revenue <= -20:

            findings.append({
                "pattern": "Marketing Efficiency Concern",
                "severity": "High",
                "observation": (
                    "Marketing spending increased while "
                    "revenue declined."
                ),
                "hypothesis": (
                    "Campaign performance may have weakened, "
                    "or spending may not be translating into sales."
                ),
                "recommendation": (
                    "Review campaign performance, channel ROI, "
                    "attribution and spending allocation."
                )
            })


    # ------------------------------------------
    # 3. Refund increase + revenue decline
    # ------------------------------------------

    refunds = deviations.get("refunds")

    if refunds is not None and revenue is not None:

        if refunds >= 20 and revenue <= -20:

            findings.append({
                "pattern": "Refund Pressure",
                "severity": "High",
                "observation": (
                    "Refunds increased while revenue declined."
                ),
                "hypothesis": (
                    "Refund activity may be contributing "
                    "to weaker business performance."
                ),
                "recommendation": (
                    "Review refund reasons, product quality, "
                    "customer complaints and refund trends."
                )
            })


    # ------------------------------------------
    # 4. Orders increase + revenue decline
    # ------------------------------------------

    orders = deviations.get("orders")

    if orders is not None and revenue is not None:

        if orders >= 20 and revenue <= -20:

            findings.append({
                "pattern": "Revenue-Order Divergence",
                "severity": "High",
                "observation": (
                    "Orders increased while revenue declined."
                ),
                "hypothesis": (
                    "Average order value may have decreased."
                ),
                "recommendation": (
                    "Compare average order value, product mix, "
                    "discounts and transaction sizes."
                )
            })


    # ------------------------------------------
    # 5. Traffic decline + orders decline
    # ------------------------------------------

    if traffic is not None and orders is not None:

        if traffic <= -20 and orders <= -20:

            findings.append({
                "pattern": "Demand or Acquisition Decline",
                "severity": "Moderate",
                "observation": (
                    "Traffic and order volume both declined."
                ),
                "hypothesis": (
                    "Reduced acquisition, demand or "
                    "website reach may be affecting sales."
                ),
                "recommendation": (
                    "Review acquisition channels, campaigns, "
                    "website availability and demand trends."
                )
            })


    # ------------------------------------------
    # 6. No matching patterns
    # ------------------------------------------

    if not findings:

        findings.append({
            "pattern": "No Combined Pattern Detected",
            "severity": "Informational",
            "observation": (
                "No predefined cross-metric pattern "
                "was identified."
            ),
            "hypothesis": (
                "The observed metric changes do not match "
                "the current rule set."
            ),
            "recommendation": (
                "Continue monitoring and review individual "
                "metric anomalies where necessary."
            )
        })


    return findings


def format_business_summary(findings):
    sections = []
    for finding in findings:
        sections.append(
            "\n".join(
                (
                    f"{finding['pattern']}: {finding['observation']}",
                    f"Priority: {finding['severity']}.",
                    (
                        "Potential explanation (hypothesis): "
                        f"{finding['hypothesis']}"
                    ),
                    f"Suggested action: {finding['recommendation']}",
                )
            )
        )
    return "\n\n".join(sections)