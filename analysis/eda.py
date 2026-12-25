
import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load cleaned dataset
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Step 3: Create daily transaction count
daily_count = df.set_index("timestamp").resample("D").size()

# Step 4: Create daily spending total
daily_spending = (
    df.set_index("timestamp")["amount"]
    .resample("D")
    .sum()
)

# Step 5: Category-wise spending
category_spending = df.groupby(
    "merchant_category"
)["amount"].sum()

# Step 6: Customer-wise transaction count
customer_count = df.groupby("user_id").size()

# Graph 1: Daily transaction count
plt.figure(figsize=(12, 5))
plt.plot(daily_count.index, daily_count.values)
plt.title("Daily Transaction Count")
plt.xlabel("Date")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/daily_transaction_count.png")
plt.show()

# Graph 2: Daily spending trend
plt.figure(figsize=(12, 5))
plt.plot(daily_spending.index, daily_spending.values)
plt.title("Daily Spending Trend")
plt.xlabel("Date")
plt.ylabel("Total Spending (INR)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/daily_spending.png")
plt.show()

# Graph 3: Category-wise spending
plt.figure(figsize=(10, 5))
category_spending.plot(kind="bar")
plt.title("Category-wise Spending")
plt.xlabel("Merchant Category")
plt.ylabel("Total Spending (INR)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/category_spending.png")
plt.show()

# Graph 4: Customer-wise transaction count
plt.figure(figsize=(10, 5))
customer_count.plot(kind="bar")
plt.title("Customer-wise Transaction Count")
plt.xlabel("Customer ID")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/customer_transactions.png")
plt.show()

# Step 7: Display analysis results
print("\nEDA COMPLETED!")

print("\nTotal Transactions:", len(df))
print("Total Spending:", round(df["amount"].sum(), 2))

print("\nAverage Transaction Amount:")
print(round(df["amount"].mean(), 2))

print("\nDaily Transaction Count:")
print(daily_count.describe())

print("\nCategory-wise Spending:")
print(category_spending)

print("\nCustomer-wise Transactions:")
print(customer_count)

print("\nAll graphs saved inside reports folder.")
