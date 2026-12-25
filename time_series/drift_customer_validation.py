
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA

print("STARTING ALL CUSTOMER ARIMA VALIDATION...", flush=True)

# 1. Load daily transaction data
df = pd.read_csv("dataset/daily_features.csv")
df["date"] = pd.to_datetime(df["date"])

all_results = []
summary = []

customers = df["user_id"].unique()

print("Total customers:", len(customers), flush=True)

# 2. Process each customer
for user_id, customer in df.groupby("user_id"):

    print(f"\nProcessing customer: {user_id}", flush=True)

    customer = customer.sort_values("date")

    series = (
        customer.set_index("date")["daily_transaction_count"]
        .asfreq("D")
        .fillna(0)
    )

    # 80% training and 20% testing
    split = int(len(series) * 0.8)

    train = series.iloc[:split].tolist()
    test = series.iloc[split:]

    predictions = []

    # 3. Fit initial ARIMA model
    initial_model = ARIMA(train, order=(1, 1, 1))
    initial_fit = initial_model.fit()

    training_residuals = np.asarray(initial_fit.resid)

    threshold = 3 * np.std(training_residuals, ddof=1)

    # 4. Rolling one-day-ahead forecasting
    for day_number, actual in enumerate(test, start=1):

        model = ARIMA(train, order=(1, 1, 1))
        fitted_model = model.fit()

        prediction = float(
            fitted_model.forecast(steps=1)[0]
        )

        predictions.append(prediction)

        # Add actual observation to training history
        train.append(actual)

    # 5. Calculate forecast errors
    actual_values = test.to_numpy()
    predictions = np.array(predictions)

    errors = actual_values - predictions

    # 6. Naive baseline prediction
    baseline_predictions = series.iloc[
        split - 1:-1
    ].to_numpy()

    baseline_mae = np.mean(
        np.abs(actual_values - baseline_predictions)
    )

    # 7. Calculate ARIMA MAE
    arima_mae = np.mean(np.abs(errors))

    # 8. Detect unusual transaction days
    unusual_days = np.abs(errors) > threshold

    # 9. Store customer results
    result = pd.DataFrame({
        "user_id": user_id,
        "date": test.index,
        "actual_transaction_count": actual_values,
        "arima_prediction": predictions,
        "arima_residual": errors,
        "residual_threshold": threshold,
        "unusual_transaction_day": unusual_days
    })

    all_results.append(result)

    # 10. Store customer summary
    summary.append({
        "user_id": user_id,
        "arima_mae": arima_mae,
        "baseline_mae": baseline_mae,
        "unusual_days": int(unusual_days.sum()),
        "threshold": threshold
    })

    print(
        f"Completed {user_id} | "
        f"ARIMA MAE: {arima_mae:.4f} | "
        f"Baseline MAE: {baseline_mae:.4f}",
        flush=True
    )

# 11. Combine all customer results
print("\nAll customers processed. Preparing results...", flush=True)

final_results = pd.concat(
    all_results,
    ignore_index=True
)

summary_df = pd.DataFrame(summary)

# 12. Save output files
final_results.to_csv(
    "dataset/all_customer_arima_validation.csv",
    index=False
)

summary_df.to_csv(
    "dataset/arima_validation_summary.csv",
    index=False
)

# 13. Display final results
print("\n========== ALL CUSTOMER ARIMA VALIDATION ==========")

print("\nTotal customers:", len(summary_df))
print("Total testing records:", len(final_results))

print("\nCUSTOMER-WISE RESULTS")

print(
    summary_df.round(4).to_string(index=False)
)

print(
    "\nTOTAL UNUSUAL DAYS:",
    int(final_results["unusual_transaction_day"].sum())
)

print(
    "\nOVERALL ARIMA MAE:",
    round(summary_df["arima_mae"].mean(), 4)
)

print(
    "OVERALL BASELINE MAE:",
    round(summary_df["baseline_mae"].mean(), 4)
)

print("\nOUTPUT FILES SAVED SUCCESSFULLY!")
print("1. dataset/all_customer_arima_validation.csv")
print("2. dataset/arima_validation_summary.csv")
