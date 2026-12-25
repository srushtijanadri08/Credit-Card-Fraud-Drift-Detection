
import pandas as pd

# Step 1: Load cleaned transaction data
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Convert timestamp into datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Step 3: Create date column
df["date"] = df["timestamp"].dt.date

# DAILY ANALYSIS
daily = df.groupby("date").agg(
    total_transactions=("transaction_id", "count"),
    total_spending=("amount", "sum")
)

print("\nDAILY ANALYSIS")
print(daily.head(10))

# WEEKLY ANALYSIS
df["week"] = df["timestamp"].dt.to_period("W")

weekly = df.groupby("week").agg(
    total_transactions=("transaction_id", "count"),
    total_spending=("amount", "sum")
)

print("\nWEEKLY ANALYSIS")
print(weekly)

# MONTHLY ANALYSIS
df["month"] = df["timestamp"].dt.to_period("M")

monthly = df.groupby("month").agg(
    total_transactions=("transaction_id", "count"),
    total_spending=("amount", "sum")
)

print("\nMONTHLY ANALYSIS")
print(monthly)

# SAVE RESULTS
daily.to_csv("dataset/daily_analysis.csv")
weekly.to_csv("dataset/weekly_analysis.csv")
monthly.to_csv("dataset/monthly_analysis.csv")

print("\nDaily, Weekly and Monthly Analysis Completed!")
print("All results saved successfully!")
