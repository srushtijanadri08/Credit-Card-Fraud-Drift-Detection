
import pandas as pd

# Step 1: Load cleaned dataset
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Convert timestamp into datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Step 3: Extract transaction date
df["date"] = df["timestamp"].dt.date

# Step 4: Group transactions by customer and date
daily_features = df.groupby(
    ["user_id", "date"]
).agg(
    daily_transaction_count=("transaction_id", "count"),
    daily_total_spending=("amount", "sum"),
    daily_average_spending=("amount", "mean"),
    daily_max_spending=("amount", "max")
).reset_index()

# Step 5: Round spending values
daily_features["daily_total_spending"] = (
    daily_features["daily_total_spending"].round(2)
)

daily_features["daily_average_spending"] = (
    daily_features["daily_average_spending"].round(2)
)

daily_features["daily_max_spending"] = (
    daily_features["daily_max_spending"].round(2)
)

# Step 6: Save the daily features
daily_features.to_csv(
    "dataset/daily_features.csv",
    index=False
)

# Step 7: Display results
print("DAILY FEATURE ENGINEERING COMPLETED!")

print("\nDataset shape:")
print(daily_features.shape)

print("\nFirst 10 rows:")
print(daily_features.head(10))

print("\nColumn names:")
print(daily_features.columns.tolist())

print("\nDaily features saved successfully!")
