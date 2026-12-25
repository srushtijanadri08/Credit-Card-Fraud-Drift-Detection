import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Load cleaned transaction data
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Calculate total transactions
total_transactions = len(df)

# Step 3: Separate fraud-labelled transactions
fraud_transactions = df[df["fraud_label"] == 1]

# Step 4: Separate non-fraud-labelled transactions
non_fraud_transactions = df[df["fraud_label"] == 0]

# Step 5: Calculate counts
fraud_count = len(fraud_transactions)
non_fraud_count = len(non_fraud_transactions)

# Step 6: Calculate fraud-label percentage
fraud_percentage = (fraud_count / total_transactions) * 100

# Step 7: Display summary
print("TRANSACTION-LEVEL FRAUD ANALYSIS COMPLETED!")

print("\nTotal Transactions:", total_transactions)
print("Fraud-Labelled Transactions:", fraud_count)
print("Non-Fraud-Labelled Transactions:", non_fraud_count)

print("\nFraud-Label Percentage:", round(fraud_percentage, 2), "%")

# Step 8: Display fraud-labelled transaction details
print("\nFraud-Labelled Transaction Details:")

print(
    fraud_transactions[
        ["transaction_id", "user_id", "timestamp", "amount", "merchant_category"]
    ]
)

# Step 9: Analyse fraud labels by merchant category
fraud_by_category = fraud_transactions.groupby(
    "merchant_category"
).size().sort_values(ascending=False)

print("\nFraud-Labelled Transactions by Category:")
print(fraud_by_category)

# Step 10: Plot fraud and non-fraud counts
plt.figure(figsize=(8, 5))

plt.bar(
    ["Fraud-Labelled", "Non-Fraud-Labelled"],
    [fraud_count, non_fraud_count]
)

plt.title("Fraud Label Distribution")
plt.xlabel("Transaction Type")
plt.ylabel("Number of Transactions")

plt.tight_layout()

# Step 11: Save graph
plt.savefig("reports/fraud_distribution.png")

plt.show()

# Step 12: Plot fraud labels by merchant category
plt.figure(figsize=(10, 6))

fraud_by_category.plot(kind="bar")

plt.title("Fraud-Labelled Transactions by Merchant Category")
plt.xlabel("Merchant Category")
plt.ylabel("Number of Fraud-Labelled Transactions")

plt.xticks(rotation=45)
plt.tight_layout()

# Step 13: Save category graph
plt.savefig("reports/fraud_by_category.png")

plt.show()

print("\nGraphs saved successfully!")