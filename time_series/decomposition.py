
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# Step 1: Load daily features
df = pd.read_csv("dataset/daily_features.csv")

# Step 2: Convert date into datetime
df["date"] = pd.to_datetime(df["date"])

# Step 3: Select customer U003
user_data = df[df["user_id"] == "U003"].copy()

# Step 4: Set date as index
user_data = user_data.set_index("date")

# Step 5: Extract daily spending series
spending = user_data["daily_total_spending"]

# Step 6: Perform time series decomposition
result = seasonal_decompose(
    spending,
    model="additive",
    period=7
)

# Step 7: Plot decomposition
result.plot()
plt.suptitle("Time Series Decomposition - Customer U003")
plt.tight_layout()

# Step 8: Save graph
plt.savefig("reports/time_series_decomposition.png")
plt.show()

print("TIME SERIES DECOMPOSITION COMPLETED!")

print("\nTrend values:")
print(result.trend.head(10))

print("\nSeasonal values:")
print(result.seasonal.head(10))

print("\nResidual values:")
print(result.resid.head(10))
