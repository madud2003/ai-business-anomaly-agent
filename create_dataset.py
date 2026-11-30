import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

# Generate 90 proper daily dates
dates = pd.date_range(
    start="2026-09-01",
    periods=90,
    freq="D"
)

# Generate business metrics
traffic = np.random.randint(8000, 12000, 90)

conversion_rate = np.random.uniform(4.0, 6.0, 90)

orders = (traffic * conversion_rate / 100).astype(int)

average_order_value = np.random.uniform(90, 120, 90)

revenue = orders * average_order_value

marketing_spend = np.random.randint(5000, 10000, 90)

refunds = np.random.randint(500, 2000, 90)

# Create DataFrame
df = pd.DataFrame({
    "date": dates,
    "revenue": revenue.round(2),
    "orders": orders,
    "traffic": traffic,
    "conversion_rate": (orders / traffic * 100).round(2),
    "marketing_spend": marketing_spend,
    "refunds": refunds
})

# Inject synthetic anomaly
df.loc[85, "revenue"] *= 1.8
df.loc[85, "traffic"] *= 2
df.loc[85, "conversion_rate"] *= 0.5
df.loc[85, "refunds"] *= 3

# Ensure date column is proper datetime
df["date"] = pd.to_datetime(df["date"]).dt.normalize()

# Ensure data directory exists
Path("data").mkdir(exist_ok=True)

# Export Excel
output_file = "data/business_metrics.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
    df.to_excel(writer, index=False, sheet_name="Business Metrics")

    worksheet = writer.sheets["Business Metrics"]

    # Proper Excel date formatting
    for cell in worksheet["A"][2:]:
        cell.number_format = "yyyy-mm-dd"

    # Adjust column widths
    worksheet.column_dimensions["A"].width = 15

    for column in ["B", "C", "D", "E", "F", "G"]:
        worksheet.column_dimensions[column].width = 18

print("Dataset generated successfully!")
print(f"Saved to: {output_file}")
print("\nDate preview:")
print(df["date"].head())