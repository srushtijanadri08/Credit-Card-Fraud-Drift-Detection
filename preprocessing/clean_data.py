
import pandas as pd

# Step 1: Load the original dataset
df = pd.read_csv("dataset/transactions.csv")

print("Original dataset shape:", df.shape)

# Step 2: Convert timestamp into datetime format
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Step 3: Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Step 4: Remove duplicate transactions
df = df.drop_duplicates(subset="transaction_id")

# Step 5: Remove rows with missing important values
df = df.dropna(
    subset=[
        "transaction_id",
        "user_id",
        "timestamp",
        "amount",
        "merchant_category"
    ]
)

# Step 6: Convert amount into numeric format
df["amount"] = pd.to_numeric(
    df["amount"],
    errors="coerce"
)

# Remove rows with invalid amounts
df = df.dropna(subset=["amount"])

# Step 7: Sort transactions chronologically
df = df.sort_values(
    by=["user_id", "timestamp"]
).reset_index(drop=True)

# Step 8: Save cleaned dataset
df.to_csv(
    "dataset/cleaned_transactions.csv",
    index=False
)

# Step 9: Display final results
print("\nDATA CLEANING COMPLETED!")

print("Cleaned dataset shape:", df.shape)

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)

print("\nFirst 5 cleaned transactions:")
print(df.head())

print("\nCleaned dataset saved successfully!")
