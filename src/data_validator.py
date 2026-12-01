import numpy as np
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

    if not isinstance(df, pd.DataFrame):
        return ["Input data must be a pandas DataFrame."]

    if df.empty:
        return ["Dataset is empty."]

    duplicate_columns = df.columns[df.columns.duplicated()].tolist()
    if duplicate_columns:
        return [f"Duplicate columns: {duplicate_columns}"]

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
    try:
        invalid_dates = pd.to_datetime(
            df["date"],
            errors="coerce",
            utc=True,
        ).isna().sum()
    except (TypeError, ValueError):
        invalid_dates = len(df)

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

    numeric_values = {}
    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce")
        numeric_values[column] = values

        invalid_numeric_count = (df[column].notna() & values.isna()).sum()
        if invalid_numeric_count > 0:
            issues.append(
                f"{column}: {invalid_numeric_count} non-numeric values"
            )

        finite_values = np.isfinite(
            values.to_numpy(dtype=float, na_value=np.nan)
        )
        non_finite_count = (
            values.notna().to_numpy() & ~finite_values
        ).sum()
        if non_finite_count > 0:
            issues.append(
                f"{column}: {non_finite_count} non-finite values"
            )

        negative_count = (
            values < 0
        ).sum()

        if negative_count > 0:
            issues.append(
                f"{column}: {negative_count} negative values"
            )

    # 6. Validate conversion rate
    invalid_conversion = (
        (numeric_values["conversion_rate"] > 100) |
        (numeric_values["conversion_rate"] < 0)
    ).sum()

    if invalid_conversion > 0:
        issues.append(
            f"{invalid_conversion} invalid conversion rates"
        )

    # 7. Validate traffic
    zero_traffic = (
        numeric_values["traffic"] == 0
    ).sum()

    if zero_traffic > 0:
        issues.append(
            f"{zero_traffic} rows with zero traffic"
        )

    # 8. Validate orders
    non_integer_orders = (
        numeric_values["orders"] % 1 != 0
    ).sum()

    if non_integer_orders > 0:
        issues.append(
            f"{non_integer_orders} non-integer order values"
        )

    return issues