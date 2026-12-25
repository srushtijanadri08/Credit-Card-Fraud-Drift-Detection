
import pandas as pd

# Step 1: Load cleaned transaction data
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Convert timestamp into datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Step 3: Ask for customer ID
user_id = input("Enter Customer ID: ").strip().upper()

# Step 4: Filter customer transactions
customer_data = df[df["user_id"] == user_id]

# Step 5: Check whether customer exists
if not customer_data.empty:

    print("\nCUSTOMER FOUND!")

    # Step 6: Calculate customer statistics
    total_transactions = len(customer_data)
    total_spending = customer_data["amount"].sum()
    average_amount = customer_data["amount"].mean()
    fraud_count = (customer_data["fraud_label"] == 1).sum()

    # Step 7: Find transaction date range
    first_transaction = customer_data["timestamp"].min()
    last_transaction = customer_data["timestamp"].max()

    # Step 8: Display summary
    print("\nCUSTOMER SUMMARY")
    print("Customer ID:", user_id)
    print("Total Transactions:", total_transactions)
    print("Total Spending: ₹", round(total_spending, 2))
    print("Average Transaction: ₹", round(average_amount, 2))
    print("Fraud-Labelled Transactions:", fraud_count)
    print("First Transaction:", first_transaction)
    print("Last Transaction:", last_transaction)

else:
    print("\nCUSTOMER ID NOT FOUND!")

print("\nCustomer search completed!")
