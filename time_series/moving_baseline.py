import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Step 3: Select customer U003
user_data = df[df["user_id"] == "U003"].copy()

# Step 4: Sort data by date
user_data = user_data.sort_values("date")

# Step 5: Calculate moving baseline using previous 7 days
user_data["baseline_mean"] = (
    user_data["daily_total_spending"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

user_data["baseline_std"] = (
    user_data["daily_total_spending"]
    .shift(1)
    .rolling(window=7)
    .std()
)

# Step 6: Calculate deviation from the baseline
user_data["baseline_z_score"] = (
    user_data["daily_total_spending"] - user_data["baseline_mean"]
) / user_data["baseline_std"]

# Step 7: Identify unusual days
user_data["unusual"] = (
    user_data["baseline_z_score"].abs() > 2
)

# Step 8: Plot daily spending and baseline
plt.figure(figsize=(12, 6))

plt.plot(
    user_data["date"],
    user_data["daily_total_spending"],
    label="Daily Spending"
)

plt.plot(
    user_data["date"],
    user_data["baseline_mean"],
    label="7-Day Moving Baseline"
)

# Step 9: Highlight unusual days
unusual = user_data[user_data["unusual"]]

plt.scatter(
    unusual["date"],
    unusual["daily_total_spending"],
    label="Unusual Days",
    marker="o"
)

# Step 10: Graph details
plt.title("Moving Baseline Analysis - U003")
plt.xlabel("Date")
plt.ylabel("Daily Spending")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 11: Save graph
plt.savefig("reports/moving_baseline.png")

plt.show()

# Step 12: Display results
print("MOVING BASELINE ANALYSIS COMPLETED!")

print("\nUnusual Spending Days:")
print(
    user_data[user_data["unusual"]][
        ["date", "daily_total_spending", "baseline_mean", "baseline_z_score"]
    ]
)

print("\nTotal Unusual Days:", unusual.shape[0])