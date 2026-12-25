
import pandas as pd
import numpy as np

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA

# Load daily transaction features
df = pd.read_csv("dataset/daily_features.csv")

df["date"] = pd.to_datetime(df["date"])

all_results = []

# Analyse each customer separately
for user_id in df["user_id"].unique():

    customer = df[df["user_id"] == user_id].copy()

    customer = customer.sort_values("date")

    series = customer.set_index("date")[
        "daily_transaction_count"
    ].asfreq("D").fillna(0)

    # Split data into training and testing
    split = int(len(series) * 0.8)

    train = series.iloc[:split]
    test = series.iloc[split:]

    if len(train) < 30 or len(test) == 0:
        continue

    # Exponential Smoothing
    try:
        exp_model = ExponentialSmoothing(
            train,
            trend="add",
            damped_trend=True,
            seasonal=None
        )

        exp_fit = exp_model.fit()

        exp_forecast = exp_fit.forecast(len(test))

    except Exception as error:
        print(f"Exponential Smoothing failed for {user_id}: {error}")
        exp_forecast = pd.Series(
            np.nan, index=test.index
        )

    # ARIMA Forecasting
    try:
        arima_model = ARIMA(
            train,
            order=(1, 1, 1)
        )

        arima_fit = arima_model.fit()

        arima_forecast = arima_fit.forecast(
            steps=len(test)
        )

        # Calculate residual threshold using training residuals
        residuals = np.asarray(arima_fit.resid)

        residual_std = np.std(residuals)

        threshold = 3 * residual_std

        # Calculate forecast errors
        forecast_errors = test - arima_forecast

        # Identify unusual transaction-count days
        anomaly = (
            forecast_errors.abs() > threshold
        )

    except Exception as error:
        print(f"ARIMA failed for {user_id}: {error}")
        arima_forecast = pd.Series(
            np.nan, index=test.index
        )
        forecast_errors = pd.Series(
            np.nan, index=test.index
        )
        threshold = np.nan
        anomaly = pd.Series(
            False, index=test.index
        )

    # Store results
    result = pd.DataFrame({
        "user_id": user_id,
        "date": test.index,
        "actual_transaction_count": test.values,
        "exponential_smoothing_forecast": exp_forecast.values,
        "arima_forecast": arima_forecast.values,
        "arima_residual": forecast_errors.values,
        "residual_threshold": threshold,
        "unusual_transaction_day": anomaly.values
    })

    all_results.append(result)

# Combine all customer results
if all_results:

    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    final_results.to_csv(
        "dataset/forecasting_results.csv",
        index=False
    )

    print("TIME SERIES FORECASTING COMPLETED!")

    print(
        "Total records:",
        len(final_results)
    )

    print(
        "Unusual transaction days:",
        final_results["unusual_transaction_day"].sum()
    )

    print(
        "Results saved to dataset/forecasting_results.csv"
    )

else:
    print("No forecasting results generated.")
