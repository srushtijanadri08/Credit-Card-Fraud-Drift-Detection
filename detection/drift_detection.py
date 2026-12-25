import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Step 3: Define earlier and recent periods
baseline_period = df[
    (df["date"] >= "2026-01-01") &
    (df["date"] <= "2026-01-31")
]

recent_period = df[
    (df["date"] >= "2026-06-01") &
    (df["date"] <= "2026-06-29")
]

# Step 4: Calculate baseline behaviour
baseline = baseline_period.groupby("user_id").agg(
    baseline_avg_transactions=("daily_transaction_count", "mean"),
    baseline_avg_spending=("daily_total_spending", "mean")
).reset_index()

# Step 5: Calculate recent behaviour
recent = recent_period.groupby("user_id").agg(
    recent_avg_transactions=("daily_transaction_count", "mean"),
    recent_avg_spending=("daily_total_spending", "mean")
).reset_index()

# Step 6: Combine both periods
comparison = baseline.merge(recent, on="user_id")

# Step 7: Calculate transaction frequency change
comparison["transaction_ratio"] = (
    comparison["recent_avg_transactions"] /
    comparison["baseline_avg_transactions"]
)

# Step 8: Calculate spending change
comparison["spending_ratio"] = (
    comparison["recent_avg_spending"] /
    comparison["baseline_avg_spending"]
)

# Step 9: Identify possible behaviour drift
comparison["possible_drift"] = (
    (comparison["transaction_ratio"] > 1.5) |
    (comparison["spending_ratio"] > 1.5)
)

# Step 10: Display results
print("SPENDING BEHAVIOUR DRIFT DETECTION COMPLETED!")

print("\nCustomer Comparison:")
print(comparison)

print("\nCustomers with Possible Drift:")
print(comparison[comparison["possible_drift"]])

print(
    "\nTotal Customers with Possible Drift:",
    comparison["possible_drift"].sum()
)

# Step 11: Plot spending comparison
plt.figure(figsize=(12, 6))

plt.bar(
    comparison["user_id"],
    comparison["baseline_avg_spending"],
    label="Baseline Spending"
)

plt.bar(
    comparison["user_id"],
    comparison["recent_avg_spending"],
    label="Recent Spending"
)

plt.title("Baseline vs Recent Average Daily Spending")
plt.xlabel("Customer ID")
plt.ylabel("Average Daily Spending")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 12: Save graph
plt.savefig("reports/drift_detection.png")

plt.show()

# Step 13: Save comparison results
comparison.to_csv(
    "dataset/drift_detection_results.csv",
    index=False
)

print("\nResults saved successfully!")