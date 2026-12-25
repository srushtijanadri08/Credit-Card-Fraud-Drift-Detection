
import pandas as pd
import numpy as np
import random

# Step 1: Set random seed
np.random.seed(42)
random.seed(42)

# Step 2: Define customers
users = [f"U{i:03d}" for i in range(1, 21)]

# Step 3: Define transaction categories
categories = [
    "Shopping",
    "Food",
    "Travel",
    "Grocery",
    "Entertainment",
    "Healthcare",
    "Fuel",
    "Electronics"
]

# Step 4: Define date range (180 days)
dates = pd.date_range(
    start="2026-01-01",
    periods=180,
    freq="D"
)

# Step 5: Select customers for simulated spending drift
drift_users = ["U003", "U008", "U015"]

transactions = []

transaction_number = 1

# Step 6: Generate transactions
for user in users:

    for date in dates:

        # Normal daily transaction count
        count = random.randint(2, 4)

        # Simulate increased spending activity
        drift_active = (
            user in drift_users
            and date >= pd.Timestamp("2026-06-01")
        )

        if drift_active:
            count = random.randint(5, 8)

        for _ in range(count):

            # Generate transaction time
            hour = random.randint(8, 22)
            minute = random.randint(0, 59)
            second = random.randint(0, 59)

            timestamp = (
                date
                + pd.Timedelta(hours=hour)
                + pd.Timedelta(minutes=minute)
                + pd.Timedelta(seconds=second)
            )

            # Select merchant category
            category = random.choice(categories)

            # Generate transaction amount
            amount = round(
                np.random.lognormal(mean=5.5, sigma=0.8),
                2
            )

            # Simulate higher spending during drift
            if drift_active:
                amount = round(amount * 1.8, 2)

            # Simulate a few unusual transactions
            fraud_label = 0

            if random.random() < 0.003:
                amount = round(amount * 8, 2)
                fraud_label = 1

            # Store transaction
            transactions.append({
                "transaction_id": f"T{transaction_number:06d}",
                "user_id": user,
                "timestamp": timestamp,
                "amount": amount,
                "merchant_category": category,
                "fraud_label": fraud_label,
                "drift_label": int(drift_active)
            })

            transaction_number += 1

# Step 7: Create DataFrame
df = pd.DataFrame(transactions)

# Step 8: Sort transactions by timestamp
df = df.sort_values(
    by=["user_id", "timestamp"]
)

# Step 9: Save dataset as CSV
df.to_csv(
    "dataset/transactions.csv",
    index=False
)

# Step 10: Display dataset information
print("Dataset generated successfully!")

print("\nFirst 5 transactions:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nFraud transactions:")
print(df["fraud_label"].sum())

print("\nDrift transactions:")
print(df["drift_label"].sum())
