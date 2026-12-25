import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Step 3: Select customer U003
user_data = df[df["user_id"] == "U003"].copy()

# Step 4: Calculate mean spending
mean_spending = user_data["daily_total_spending"].mean()

# Step 5: Calculate standard deviation
std_spending = user_data["daily_total_spending"].std()

# Step 6: Calculate Z-score
user_data["z_score"] = (
    user_data["daily_total_spending"] - mean_spending
) / std_spending

# Step 7: Identify unusual spending values
user_data["unusual_spending"] = user_data["z_score"].abs() > 2

# Step 8: Plot daily spending
plt.figure(figsize=(12, 6))

plt.plot(
    user_data["date"],
    user_data["daily_total_spending"],
    label="Daily Spending"
)

# Step 9: Highlight unusual spending days
unusual = user_data[user_data["unusual_spending"]]

plt.scatter(
    unusual["date"],
    unusual["daily_total_spending"],
    label="Unusual Spending",
    marker="o"
)

# Step 10: Add graph details
plt.title("Z-Score Spending Analysis - U003")
plt.xlabel("Date")
plt.ylabel("Daily Spending")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 11: Save graph
plt.savefig("reports/zscore_analysis.png")

plt.show()

# Step 12: Print results
print("Z-SCORE ANALYSIS COMPLETED!")

print("\nMean Spending:", mean_spending)
print("Standard Deviation:", std_spending)

print("\nUnusual Spending Days:")
print(user_data[user_data["unusual_spending"]][
    ["date", "daily_total_spending", "z_score"]
])

print("\nTotal Unusual Days:", unusual.shape[0])