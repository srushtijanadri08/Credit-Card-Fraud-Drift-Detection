
import pandas as pd

# Step 1: Load the dataset
df = pd.read_csv("dataset/transactions.csv")

# Step 2: Display first 5 rows
print("FIRST 5 TRANSACTIONS")
print(df.head())

# Step 3: Display dataset information
print("\nDATASET INFORMATION")
print(df.info())

# Step 4: Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 5: Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 6: Display statistical summary
print("\nSTATISTICAL SUMMARY")
print(df.describe())

# Step 7: Display number of customers
print("\nNUMBER OF CUSTOMERS")
print(df["user_id"].nunique())

# Step 8: Display transaction categories
print("\nMERCHANT CATEGORIES")
print(df["merchant_category"].value_counts())

# Step 9: Display fraud and drift counts
print("\nFRAUD LABEL COUNTS")
print(df["fraud_label"].value_counts())

print("\nDRIFT LABEL COUNTS")
print(df["drift_label"].value_counts())

# Step 10: Display date range
df["timestamp"] = pd.to_datetime(df["timestamp"])

print("\nTRANSACTION DATE RANGE")
print("Start:", df["timestamp"].min())
print("End:", df["timestamp"].max())

print("\nDATASET INSPECTION COMPLETED!")
