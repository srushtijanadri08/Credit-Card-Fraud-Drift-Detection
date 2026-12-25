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

# Step 5: Calculate current 14-day average
user_data["current_mean"] = (
    user_data["daily_total_spending"]
    .rolling(window=14)
    .mean()
)

# Step 6: Calculate previous 14-day average
user_data["previous_mean"] = (
    user_data["daily_total_spending"]
    .shift(14)
    .rolling(window=14)
    .mean()
)

# Step 7: Calculate difference between the averages
user_data["mean_difference"] = (
    user_data["current_mean"] - user_data["previous_mean"]
)

# Step 8: Find the largest change
valid_data = user_data.dropna(subset=["mean_difference"])

change_point = valid_data.loc[
    valid_data["mean_difference"].abs().idxmax()
]

# Step 9: Plot daily spending
plt.figure(figsize=(12, 6))

plt.plot(
    user_data["date"],
    user_data["daily_total_spending"],
    label="Daily Spending"
)

# Step 10: Plot current 14-day average
plt.plot(
    user_data["date"],
    user_data["current_mean"],
    label="14-Day Moving Average"
)

# Step 11: Mark candidate change point
plt.axvline(
    change_point["date"],
    linestyle="--",
    label="Candidate Change Point"
)

# Step 12: Graph details
plt.title("Change Point Analysis - U003")
plt.xlabel("Date")
plt.ylabel("Daily Spending")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 13: Save graph
plt.savefig("reports/change_point_analysis.png")

plt.show()

# Step 14: Print result
print("CHANGE POINT ANALYSIS COMPLETED!")

print("\nCandidate Change Point:")
print(change_point["date"])

print("\nPrevious 14-Day Average:")
print(change_point["previous_mean"])

print("\nCurrent 14-Day Average:")
print(change_point["current_mean"])

print("\nDifference:")
print(change_point["mean_difference"])