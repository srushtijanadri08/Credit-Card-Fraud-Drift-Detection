
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

# Load daily transaction data
df = pd.read_csv("dataset/daily_features.csv")
df["date"] = pd.to_datetime(df["date"])

# Select customer U003
customer = df[df["user_id"] == "U003"].copy()
customer = customer.sort_values("date")

series = (
    customer.set_index("date")["daily_transaction_count"]
    .asfreq("D")
    .fillna(0)
)

# Split into training and testing
split = int(len(series) * 0.8)

train = series.iloc[:split].tolist()
test = series.iloc[split:]

predictions = []

# Rolling one-day-ahead forecasting
for actual in test:

    model = ARIMA(train, order=(1, 1, 1))
    fitted_model = model.fit()

    prediction = fitted_model.forecast(steps=1)[0]

    predictions.append(prediction)

    # Add actual observation before predicting next day
    train.append(actual)

# Calculate accuracy
results = pd.DataFrame({
    "actual": test.values,
    "predicted": predictions
}, index=test.index)

mae = np.mean(
    np.abs(results["actual"] - results["predicted"])
)

print("ARIMA ROLLING VALIDATION - U003")
print("--------------------------------")
print("Testing days:", len(results))
print("Mean Absolute Error:", round(mae, 4))

print("\nFirst 10 predictions:")
print(results.head(10))

# Save results
results.to_csv(
    "dataset/u003_arima_validation.csv",
    index_label="date"
)

print("\nResults saved successfully!")
