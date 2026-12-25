"""
Extend the existing synthetic transaction dataset through 31-Dec-2026.

Run from the project root:
    python extend_dataset_to_dec2026.py

This script preserves the existing columns and original records. It creates
synthetic July-December 2026 rows by sampling each customer's daily activity
frequency and transaction characteristics from their existing records.

The generated rows are synthetic and must be described as such in the report.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path("dataset/integrated_transaction_data.csv")
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find {DATA_PATH}. Run this script from your project root."
    )

df = pd.read_csv(DATA_PATH)
required = {
    "transaction_id", "user_id", "timestamp", "amount",
    "merchant_category", "fraud_label"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

df["timestamp"] = pd.to_datetime(df["timestamp"])
last_date = df["timestamp"].max().normalize()

if last_date >= pd.Timestamp("2026-12-31"):
    print("Dataset already reaches 31-Dec-2026. No rows were added.")
    raise SystemExit(0)

# Only extend data that currently ends during 2026.
if last_date.year != 2026:
    raise ValueError(
        f"Expected the existing dataset to end in 2026; found {last_date.date()}."
    )

historical = df[df["timestamp"] < "2026-07-01"].copy()
if historical.empty:
    raise ValueError("No January-June 2026 history is available.")

# Preserve original rows and avoid duplicate transaction IDs.
existing_ids = set(df["transaction_id"].astype(str))
numeric_suffixes = []
for value in existing_ids:
    digits = "".join(ch for ch in value if ch.isdigit())
    if digits:
        numeric_suffixes.append(int(digits))
next_id = max(numeric_suffixes, default=0) + 1

# Learn customer daily activity counts from the existing first six months.
historical["day"] = historical["timestamp"].dt.normalize()
daily_by_customer = (
    historical.groupby(["user_id", "day"]).size().rename("count").reset_index()
)

new_rows = []
dates = pd.date_range(
    max(last_date + pd.Timedelta(days=1), pd.Timestamp("2026-07-01")),
    "2026-12-31",
    freq="D"
)

customers = sorted(historical["user_id"].dropna().unique())

for customer in customers:
    customer_rows = historical[historical["user_id"] == customer].copy()
    if customer_rows.empty:
        continue

    customer_daily = daily_by_customer[
        daily_by_customer["user_id"] == customer
    ]["count"].to_numpy()

    if len(customer_daily) == 0:
        continue

    # Sample a daily transaction count from this customer's observed days.
    sampled_counts = rng.choice(customer_daily, size=len(dates), replace=True)

    for day, count in zip(dates, sampled_counts):
        for _ in range(int(count)):
            # Copy a real row as a template so all original dataset columns remain.
            template = customer_rows.iloc[
                int(rng.integers(0, len(customer_rows)))
            ].copy()

            template["transaction_id"] = f"T{next_id:06d}"
            next_id += 1
            template["user_id"] = customer

            # Sample a time during the selected calendar day.
            seconds = int(rng.integers(0, 24 * 60 * 60))
            template["timestamp"] = day + pd.Timedelta(seconds=seconds)

            # Sample the amount/category from the same customer's history.
            sampled = customer_rows.iloc[
                int(rng.integers(0, len(customer_rows)))
            ]
            template["amount"] = float(sampled["amount"])
            template["merchant_category"] = sampled["merchant_category"]
            template["fraud_label"] = int(sampled["fraud_label"])

            new_rows.append(template)

if not new_rows:
    print("No synthetic rows were generated; original file was not changed.")
    raise SystemExit(0)

new_data = pd.DataFrame(new_rows, columns=df.columns)
combined = pd.concat([df, new_data], ignore_index=True)
combined["timestamp"] = pd.to_datetime(combined["timestamp"])
combined = combined.sort_values("timestamp").reset_index(drop=True)

# Keep transaction IDs unique.
if combined["transaction_id"].astype(str).duplicated().any():
    raise ValueError("Duplicate transaction IDs detected; original file not overwritten.")

backup_path = DATA_PATH.with_name("integrated_transaction_data_before_jul_dec2026_backup.csv")
if not backup_path.exists():
    df.to_csv(backup_path, index=False)

combined.to_csv(DATA_PATH, index=False)

print("Dataset extension complete.")
print(f"Original rows: {len(df):,}")
print(f"Added synthetic rows: {len(new_data):,}")
print(f"Total rows: {len(combined):,}")
print(f"First date: {combined['timestamp'].min()}")
print(f"Last date: {combined['timestamp'].max()}")
print(f"Backup saved to: {backup_path}")
print("Reminder: July-December 2026 records are synthetic.")
