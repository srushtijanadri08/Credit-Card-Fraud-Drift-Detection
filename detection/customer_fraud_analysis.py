import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load cleaned transaction data
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Calculate total transactions per customer
total_count = df.groupby("user_id").size()

# Step 3: Filter fraud-labelled transactions
fraud_data = df[df["fraud_label"] == 1]

# Step 4: Calculate fraud-labelled transactions per customer
fraud_count = fraud_data.groupby("user_id").size()

# Step 5: Combine both counts
customer_fraud = pd.DataFrame({
    "total_transactions": total_count,
    "fraud_transactions": fraud_count
})

# Step 6: Replace missing fraud counts with zero
customer_fraud["fraud_transactions"] = (
    customer_fraud["fraud_transactions"].fillna(0).astype(int)
)

# Step 7: Calculate non-fraud-labelled transaction counts
customer_fraud["non_fraud_transactions"] = (
    customer_fraud["total_transactions"] -
    customer_fraud["fraud_transactions"]
)

# Step 8: Calculate fraud-label percentage per customer
customer_fraud["fraud_percentage"] = (
    customer_fraud["fraud_transactions"] /
    customer_fraud["total_transactions"] * 100
)

# Step 9: Display results
print("CUSTOMER-WISE FRAUD ANALYSIS COMPLETED!")

print("\nCustomer Fraud Summary:")
print(customer_fraud)

# Step 10: Display customers with fraud-labelled transactions
print("\nCustomers with Fraud-Labelled Transactions:")
print(customer_fraud[customer_fraud["fraud_transactions"] > 0])

# Step 11: Save results
customer_fraud.to_csv(
    "dataset/customer_fraud_results.csv"
)

# Step 12: Plot customer-wise fraud counts
plt.figure(figsize=(12, 6))

plt.bar(
    customer_fraud.index,
    customer_fraud["fraud_transactions"]
)

plt.title("Customer-wise Fraud-Labelled Transaction Count")
plt.xlabel("Customer ID")
plt.ylabel("Fraud-Labelled Transactions")

plt.xticks(rotation=45)
plt.tight_layout()

# Step 13: Save graph
plt.savefig("reports/customer_fraud_analysis.png")

plt.show()

print("\nResults and graph saved successfully!")