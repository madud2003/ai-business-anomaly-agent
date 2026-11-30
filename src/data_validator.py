import pandas as pd

REQUIRED_COLUMNS = [
    "date",
    "revenue",
    "orders",
    "traffic",
    "conversion_rate",
    "marketing_spend",
    "refunds"
]


def validate_data(df):

    issues = []

    # 1. Check required columns
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        issues.append(
            f"Missing columns: {missing_columns}"
        )

        return issues

    # 2. Check missing values
    missing_values = df.isnull().sum()

    for column, count in missing_values.items():

        if count > 0:
            issues.append(
                f"{column}: {count} missing values"
            )

    # 3. Check duplicate rows
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        issues.append(
            f"{duplicate_count} duplicate rows detected"
        )

    # 4. Validate date column
    invalid_dates = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).isna().sum()

    if invalid_dates > 0:
        issues.append(
            f"{invalid_dates} invalid dates detected"
        )

    # 5. Check negative values
    numeric_columns = [
        "revenue",
        "orders",
        "traffic",
        "conversion_rate",
        "marketing_spend",
        "refunds"
    ]

    for column in numeric_columns:

        negative_count = (
            df[column] < 0
        ).sum()

        if negative_count > 0:
            issues.append(
                f"{column}: {negative_count} negative values"
            )

    # 6. Validate conversion rate
    invalid_conversion = (
        (df["conversion_rate"] > 100) |
        (df["conversion_rate"] < 0)
    ).sum()

    if invalid_conversion > 0:
        issues.append(
            f"{invalid_conversion} invalid conversion rates"
        )

    # 7. Validate traffic
    zero_traffic = (
        df["traffic"] == 0
    ).sum()

    if zero_traffic > 0:
        issues.append(
            f"{zero_traffic} rows with zero traffic"
        )

    # 8. Validate orders
    non_integer_orders = (
        df["orders"] % 1 != 0
    ).sum()

    if non_integer_orders > 0:
        issues.append(
            f"{non_integer_orders} non-integer order values"
        )

    return issues