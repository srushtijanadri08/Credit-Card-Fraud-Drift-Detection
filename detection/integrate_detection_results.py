
import pandas as pd

# Step 1: Load existing results
fraud = pd.read_csv(
    "dataset/customer_fraud_results.csv",
    index_col=0
).reset_index()

drift = pd.read_csv(
    "dataset/drift_detection_results.csv",
    index_col=0
).reset_index()

# Step 2: Make sure both files use user_id
fraud = fraud.rename(columns={"index": "user_id"})
drift = drift.rename(columns={"index": "user_id"})

# Step 3: Combine fraud and drift results
customer_summary = pd.merge(
    fraud,
    drift,
    on="user_id",
    how="left"
)

# Step 4: Save combined customer results
customer_summary.to_csv(
    "dataset/customer_detection_summary.csv",
    index=False
)

# Step 5: Load original transaction data
transactions = pd.read_csv(
    "dataset/cleaned_transactions.csv"
)

# Step 6: Add customer detection results to transactions
integrated_data = pd.merge(
    transactions,
    customer_summary,
    on="user_id",
    how="left"
)

# Step 7: Save integrated transaction data
integrated_data.to_csv(
    "dataset/integrated_transaction_data.csv",
    index=False
)

# Step 8: Display results
print("DETECTION RESULTS INTEGRATION COMPLETED!")

print("\nCustomer Summary Shape:")
print(customer_summary.shape)

print("\nIntegrated Transaction Data Shape:")
print(integrated_data.shape)

print("\nCustomer Detection Summary:")
print(customer_summary.head())

print("\nIntegrated Transaction Data:")
print(integrated_data.head())

print("\nBoth integrated files saved successfully!")
