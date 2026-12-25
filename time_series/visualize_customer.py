
import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date column
df["date"] = pd.to_datetime(df["date"])

# Step 3: Select two customers
normal_user = df[df["user_id"] == "U001"]
drift_user = df[df["user_id"] == "U003"]

# Step 4: Create the graph
plt.figure(figsize=(12, 5))

plt.plot(
    normal_user["date"],
    normal_user["daily_total_spending"],
    label="Normal Customer (U001)"
)

plt.plot(
    drift_user["date"],
    drift_user["daily_total_spending"],
    label="Drift Customer (U003)"
)

# Step 5: Mark the drift starting date
plt.axvline(
    pd.Timestamp("2026-06-01"),
    color="red",
    linestyle="--",
    label="Drift Start Date"
)

# Step 6: Add graph details
plt.title("Customer Spending Behavior Comparison")
plt.xlabel("Date")
plt.ylabel("Daily Total Spending (INR)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

# Step 7: Save and display
plt.savefig("reports/customer_spending_comparison.png")
plt.show()

print("CUSTOMER BEHAVIOR VISUALIZATION COMPLETED!")
print("Normal customer records:", len(normal_user))
print("Drift customer records:", len(drift_user))
