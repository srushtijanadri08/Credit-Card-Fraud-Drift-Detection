
import pandas as pd

# Step 1: Load cleaned transaction data
df = pd.read_csv("dataset/cleaned_transactions.csv")

# Step 2: Ask the user to enter a transaction ID
transaction_id = input("Enter Transaction ID: ")

# Step 3: Search for the transaction
result = df[df["transaction_id"].astype(str) == transaction_id]

# Step 4: Display transaction details
if not result.empty:
    print("\nTRANSACTION FOUND!")

    print("\nTransaction Details:")
    print(result.to_string(index=False))

else:
    print("\nTransaction ID NOT FOUND!")

print("\nTransaction search completed!")
