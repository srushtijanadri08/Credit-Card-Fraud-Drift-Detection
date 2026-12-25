
import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Step 3: Sort by customer and date
df = df.sort_values(["user_id", "date"])

# Step 4: Calculate 7-day rolling average
df["rolling_7day_avg"] = (
    df.groupby("user_id")["daily_total_spending"]
    .transform(lambda x: x.rolling(window=7, min_periods=1).mean())
)

# Step 5: Round rolling average
df["rolling_7day_avg"] = df["rolling_7day_avg"].round(2)

# Step 6: Select customers
normal_user = df[df["user_id"] == "U001"]
drift_user = df[df["user_id"] == "U003"]

# Step 7: Plot rolling averages
plt.figure(figsize=(12, 5))

plt.plot(
    normal_user["date"],
    normal_user["rolling_7day_avg"],
    label="Normal Customer (U001)"
)

plt.plot(
    drift_user["date"],
    drift_user["rolling_7day_avg"],
    label="Drift Customer (U003)"
)

plt.axvline(
    pd.Timestamp("2026-06-01"),
    color="red",
    linestyle="--",
    label="Drift Start Date"
)

plt.title("7-Day Rolling Average of Customer Spending")
plt.xlabel("Date")
plt.ylabel("7-Day Average Spending (INR)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 8: Save and display graph
plt.savefig("reports/rolling_average.png")
plt.show()

# Step 9: Save updated dataset
df.to_csv("dataset/rolling_features.csv", index=False)

print("ROLLING STATISTICS COMPLETED!")
print("\nDataset shape:", df.shape)
print("\nFirst 10 rows:")
print(df.head(10))
print("\nUpdated dataset saved successfully!")
