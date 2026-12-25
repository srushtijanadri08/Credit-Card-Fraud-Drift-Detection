import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Credit Card Fraud & Drift Detection",
    page_icon="💳",
    layout="wide"
)


# =====================================================
# 2. LOAD TRANSACTION DATA
# =====================================================

@st.cache_data
def load_data():

    data = pd.read_csv(
        "dataset/integrated_transaction_data.csv"
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"]
    )

    return data


df = load_data()


TRANSACTION_COLUMNS = [
    "transaction_id",
    "timestamp",
    "amount",
    "merchant_category",
    "fraud_label"
]


SEARCH_COLUMNS = [
    "transaction_id",
    "user_id",
    "timestamp",
    "amount",
    "merchant_category",
    "fraud_label"
]


# =====================================================
# 3. HELPER FUNCTION FOR TRANSACTION TRENDS
# =====================================================

def show_period_analysis(data, period, period_name):

    analysis = data.groupby(
        data["timestamp"].dt.to_period(period)
    ).agg(
        total_transactions=("transaction_id", "count"),
        total_spending=("amount", "sum")
    )

    analysis.index = analysis.index.astype(str)

    st.subheader(
        f"{period_name} Transaction Count"
    )

    st.line_chart(
        analysis["total_transactions"],
        width="stretch"
    )

    st.subheader(
        f"{period_name} Spending"
    )

    st.bar_chart(
        analysis["total_spending"],
        width="stretch"
    )

    with st.expander(
        f"View {period_name} Summary Table"
    ):

        display_data = analysis.reset_index()

        display_data.columns = [
            period_name,
            "Total Transactions",
            "Total Spending (₹)"
        ]

        st.dataframe(
            display_data,
            width="stretch",
            hide_index=True
        )


# =====================================================
# 3A. EXTEND MAIN DASHBOARD DATA TO JANUARY 2027
# =====================================================

@st.cache_data
def extend_to_jan2027(data):

    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    actual = data[data["timestamp"] < "2027-01-01"]
    last_day = actual["timestamp"].max().normalize()
    days = actual["timestamp"].dt.normalize()
    all_days = pd.date_range(days.min(), last_day, freq="D")
    rows = []

    # Synthetic data from the day after the last record to 31 Dec 2026:
    # each new day copies a random real day with the same weekday
    gap = pd.date_range(
        last_day + pd.Timedelta(days=1), "2026-12-31", freq="D"
    )

    for i, day in enumerate(gap):
        same_weekday = all_days[all_days.dayofweek == day.dayofweek]
        source_day = same_weekday.to_series().sample(
            1, random_state=i
        ).iloc[0]
        block = actual[days == source_day].copy()
        block["timestamp"] = day + (block["timestamp"] - source_day)
        rows.append(block)

    history = pd.concat([actual] + rows)

    # Forecast daily transaction counts for January 2027
    daily_counts = (
        history.set_index("timestamp")
        .resample("D")["transaction_id"]
        .count()
        .loc["2026-01-01":]
        .astype(float)
    )

    model = ExponentialSmoothing(
        daily_counts,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=7,
        initialization_method="estimated"
    ).fit()

    forecast = model.forecast(31).clip(lower=0).round().astype(int)

    # Create sample records that match the forecast counts
    for i, (day, count) in enumerate(forecast.items()):
        block = actual.sample(count, replace=True, random_state=i).copy()
        block["timestamp"] = day + (
            block["timestamp"] - block["timestamp"].dt.normalize()
        )
        rows.append(block)

    if not rows:
        return data

    added = pd.concat(rows, ignore_index=True)
    added["transaction_id"] = [
        f"SYN{n:06d}" for n in range(1, len(added) + 1)
    ]

    return pd.concat([actual, added], ignore_index=True)


# =====================================================
# 4. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title(
    "💳 Fraud & Drift Detection"
)

menu = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Customer Analysis",
        "Transaction Search",
        "Fraud Analysis",
        "Spending Drift Analysis",
        "Transaction Trends",
        "Theory-Based Time Series Analysis",
        "January 2027 Transaction Forecast"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Academic Time Series Analysis Project"
)


# =====================================================
# 5. PAGE HEADER
# =====================================================

st.title(
    "💳 Credit Card Fraud & Spending Behavior Drift Detection"
)

st.caption(
    "Interactive analysis of transaction patterns, "
    "fraud-labelled records and customer spending changes."
)

st.divider()


# =====================================================
# 6. PROJECT OVERVIEW
# =====================================================

if menu == "Project Overview":

    st.header("Project Overview")

    st.write(
        "Get a quick overview of transaction activity, "
        "customer spending and detected patterns."
    )

    dashboard_df = extend_to_jan2027(df)

    min_date = df["timestamp"].min().date()

    actual_end = df["timestamp"].max().date()

    max_date = dashboard_df["timestamp"].max().date()

    selected_dates = st.date_input(
        "Select transaction date range",
        value=(min_date, actual_end),
        min_value=min_date,
        max_value=max_date
    )

    if len(selected_dates) == 2:

        start_date, end_date = selected_dates

        overview_data = dashboard_df[
            (dashboard_df["timestamp"].dt.date >= start_date) &
            (dashboard_df["timestamp"].dt.date <= end_date)
        ]

        if end_date > actual_end:

            st.info(
                f"Data after {actual_end} is synthetic. January 2027 "
                "daily transaction counts are forecasts, and their "
                "amounts, customers and fraud labels are sampled "
                "from past records."
            )

    else:

        overview_data = dashboard_df.iloc[0:0]

    if overview_data.empty:

        st.warning(
            "No transactions found for this date range."
        )

    else:

        total_transactions = len(overview_data)

        total_customers = overview_data[
            "user_id"
        ].nunique()

        fraud_count = (
            overview_data["fraud_label"] == 1
        ).sum()

        drift_count = overview_data.loc[
            overview_data["possible_drift"].eq(True),
            "user_id"
        ].nunique()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Transactions",
            f"{total_transactions:,}"
        )

        col2.metric(
            "Total Customers",
            total_customers
        )

        col3.metric(
            "Fraud-Labelled",
            fraud_count
        )

        col4.metric(
            "Possible Drift Customers",
            drift_count
        )

        st.divider()

        st.subheader("Daily Transaction Activity")

        daily_transactions = overview_data.groupby(
            overview_data["timestamp"].dt.date
        ).size()

        st.line_chart(
            daily_transactions,
            width="stretch"
        )

        st.subheader("Daily Spending Trend")

        daily_spending = overview_data.groupby(
            overview_data["timestamp"].dt.date
        )["amount"].sum()

        st.line_chart(
            daily_spending,
            width="stretch"
        )

        st.subheader("Spending by Merchant Category")

        category_spending = overview_data.groupby(
            "merchant_category"
        )["amount"].sum().sort_values(
            ascending=False
        )

        st.bar_chart(
            category_spending,
            width="stretch"
        )

        with st.expander("View Recent Transactions"):

            recent_data = overview_data.sort_values(
                "timestamp",
                ascending=False
            ).head(10)

            st.dataframe(
                recent_data[SEARCH_COLUMNS],
                width="stretch",
                hide_index=True
            )


# =====================================================
# 7. CUSTOMER ANALYSIS
# =====================================================

elif menu == "Customer Analysis":

    st.header("Customer Analysis")

    st.write(
        "Search for a customer to view their transaction "
        "history and spending behaviour."
    )

    user_id = st.text_input(
        "Enter Customer ID",
        placeholder="Example: U001"
    )

    if user_id:

        customer_data = df[
            df["user_id"] == user_id.strip().upper()
        ].copy()

        if customer_data.empty:

            st.error(
                "Customer ID not found. Please check the ID."
            )

        else:

            st.success("Customer found!")

            total_transactions = len(customer_data)

            total_spending = customer_data[
                "amount"
            ].sum()

            average_amount = customer_data[
                "amount"
            ].mean()

            fraud_count = (
                customer_data["fraud_label"] == 1
            ).sum()

            possible_drift = bool(
                customer_data["possible_drift"].iloc[0]
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Transactions",
                f"{total_transactions:,}"
            )

            col2.metric(
                "Total Spending",
                f"₹{total_spending:,.2f}"
            )

            col3.metric(
                "Average Transaction",
                f"₹{average_amount:,.2f}"
            )

            col4, col5 = st.columns(2)

            col4.metric(
                "Fraud-Labelled Transactions",
                fraud_count
            )

            col5.metric(
                "Possible Spending Drift",
                "Yes" if possible_drift else "No"
            )

            st.divider()

            st.subheader("Customer Activity Period")

            col1, col2 = st.columns(2)

            col1.write(
                f"**First transaction:** "
                f"{customer_data['timestamp'].min()}"
            )

            col2.write(
                f"**Last transaction:** "
                f"{customer_data['timestamp'].max()}"
            )

            st.divider()

            st.subheader("Daily Spending")

            daily_customer = customer_data.groupby(
                customer_data["timestamp"].dt.date
            )["amount"].sum()

            st.line_chart(
                daily_customer,
                width="stretch"
            )

            st.subheader("Weekly Spending")

            weekly_customer = customer_data.groupby(
                customer_data["timestamp"].dt.to_period("W")
            )["amount"].sum()

            weekly_customer.index = (
                weekly_customer.index.astype(str)
            )

            st.bar_chart(
                weekly_customer,
                width="stretch"
            )

            st.subheader("Monthly Spending")

            monthly_customer = customer_data.groupby(
                customer_data["timestamp"].dt.to_period("M")
            )["amount"].sum()

            monthly_customer.index = (
                monthly_customer.index.astype(str)
            )

            st.bar_chart(
                monthly_customer,
                width="stretch"
            )

            st.divider()

            with st.expander(
                "View Customer Transaction History"
            ):

                history = customer_data.sort_values(
                    "timestamp",
                    ascending=False
                )

                st.dataframe(
                    history[TRANSACTION_COLUMNS],
                    width="stretch",
                    hide_index=True
                )

            with st.expander(
                "View Fraud-Labelled Transactions"
            ):

                fraud_data = customer_data[
                    customer_data["fraud_label"] == 1
                ]

                if not fraud_data.empty:

                    st.dataframe(
                        fraud_data[TRANSACTION_COLUMNS],
                        width="stretch",
                        hide_index=True
                    )

                else:

                    st.info(
                        "No fraud-labelled transactions for this customer."
                    )


# =====================================================
# 8. TRANSACTION SEARCH
# =====================================================

elif menu == "Transaction Search":

    st.header("Transaction Search")

    st.write(
        "Search for an individual transaction using its transaction ID."
    )

    transaction_id = st.text_input(
        "Enter Transaction ID",
        placeholder="Example: T000003"
    )

    if transaction_id:

        transaction_data = df[
            df["transaction_id"].astype(str)
            == transaction_id.strip().upper()
        ]

        if not transaction_data.empty:

            st.success("Transaction found!")

            transaction = transaction_data.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Transaction Amount",
                f"₹{transaction['amount']:,.2f}"
            )

            col2.metric(
                "Customer ID",
                transaction["user_id"]
            )

            col3.metric(
                "Fraud Status",
                "Yes" if transaction["fraud_label"] == 1 else "No"
            )

            st.divider()

            st.subheader("Transaction Details")

            st.dataframe(
                transaction_data[SEARCH_COLUMNS],
                width="stretch",
                hide_index=True
            )

            if transaction["fraud_label"] == 1:

                st.warning(
                    "This transaction has a simulated fraud label."
                )

            else:

                st.success(
                    "This transaction has no fraud label."
                )

        else:

            st.error("Transaction ID not found.")


# =====================================================
# 9. FRAUD ANALYSIS
# =====================================================

elif menu == "Fraud Analysis":

    st.header("Fraud Analysis")

    st.write(
        "Explore fraud-labelled transactions in the dataset."
    )

    fraud_data = df[
        df["fraud_label"] == 1
    ]

    total_fraud = len(fraud_data)

    total_transactions = len(df)

    fraud_percentage = (
        total_fraud / total_transactions * 100
        if total_transactions > 0 else 0
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Fraud-Labelled Transactions",
        total_fraud
    )

    col2.metric(
        "Fraud-Label Percentage",
        f"{fraud_percentage:.2f}%"
    )

    st.divider()

    st.subheader("Fraud by Merchant Category")

    fraud_by_category = fraud_data.groupby(
        "merchant_category"
    ).size().sort_values(
        ascending=False
    )

    st.bar_chart(
        fraud_by_category,
        width="stretch"
    )

    st.subheader("Customer-wise Fraud Records")

    customer_fraud = fraud_data.groupby(
        "user_id"
    ).size().sort_values(
        ascending=False
    )

    st.bar_chart(
        customer_fraud,
        width="stretch"
    )

    with st.expander(
        "View Fraud-Labelled Transaction Records"
    ):

        if not fraud_data.empty:

            st.dataframe(
                fraud_data[SEARCH_COLUMNS],
                width="stretch",
                hide_index=True
            )

        else:

            st.info(
                "No fraud-labelled transactions found."
            )

    st.caption(
        "Note: Fraud labels in this academic project are simulated."
    )


# =====================================================
# 10. SPENDING DRIFT ANALYSIS
# =====================================================

elif menu == "Spending Drift Analysis":

    st.header("Customer Spending Drift Analysis")

    st.write(
        "Compare historical baseline spending with recent spending "
        "to identify customers whose spending patterns have changed."
    )

    customer_drift = df[
        [
            "user_id",
            "baseline_avg_transactions",
            "recent_avg_transactions",
            "baseline_avg_spending",
            "recent_avg_spending",
            "transaction_ratio",
            "spending_ratio",
            "possible_drift"
        ]
    ].drop_duplicates(
        subset="user_id"
    ).copy()

    total_customers = len(customer_drift)

    drift_customers = customer_drift[
        customer_drift["possible_drift"] == True
    ]

    normal_customers = customer_drift[
        customer_drift["possible_drift"] == False
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        total_customers
    )

    col2.metric(
        "Possible Drift Customers",
        len(drift_customers)
    )

    col3.metric(
        "Customers Without Drift Flag",
        len(normal_customers)
    )

    st.divider()

    st.subheader("Baseline vs Recent Average Spending")

    spending_comparison = customer_drift.set_index(
        "user_id"
    )[
        [
            "baseline_avg_spending",
            "recent_avg_spending"
        ]
    ]

    st.bar_chart(
        spending_comparison,
        width="stretch"
    )

    st.subheader("Customers with Possible Spending Drift")

    if not drift_customers.empty:

        display_drift = drift_customers[
            [
                "user_id",
                "baseline_avg_spending",
                "recent_avg_spending",
                "possible_drift"
            ]
        ].rename(
            columns={
                "user_id": "Customer ID",
                "baseline_avg_spending": "Baseline Avg Spending",
                "recent_avg_spending": "Recent Avg Spending",
                "possible_drift": "Possible Drift"
            }
        )

        st.dataframe(
            display_drift,
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "No customers with possible spending drift."
        )

    with st.expander("View Advanced Drift Details"):

        st.write(
            "These ratios compare recent customer behaviour "
            "with the historical baseline."
        )

        st.subheader("Transaction Ratio")

        transaction_ratio = customer_drift.set_index(
            "user_id"
        )["transaction_ratio"]

        st.bar_chart(
            transaction_ratio,
            width="stretch"
        )

        st.subheader("Spending Ratio")

        spending_ratio = customer_drift.set_index(
            "user_id"
        )["spending_ratio"]

        st.bar_chart(
            spending_ratio,
            width="stretch"
        )

        st.subheader("Complete Drift Results")

        st.dataframe(
            customer_drift.sort_values(
                "spending_ratio",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

    st.caption(
        "Drift flags are based on the project's exploratory "
        "baseline and recent-period comparison."
    )


# =====================================================
# 11. TRANSACTION TRENDS
# =====================================================

elif menu == "Transaction Trends":

    st.header(
        "Daily, Weekly & Monthly Transaction Analysis"
    )

    st.write(
        "Analyse how transaction counts and spending amounts "
        "change over different time periods."
    )

    st.divider()

    daily_tab, weekly_tab, monthly_tab = st.tabs(
        [
            "Daily Analysis",
            "Weekly Analysis",
            "Monthly Analysis"
        ]
    )

    with daily_tab:

        st.subheader("Daily Transaction Trends")

        show_period_analysis(
            df,
            "D",
            "Daily"
        )

    with weekly_tab:

        st.subheader("Weekly Transaction Trends")

        show_period_analysis(
            df,
            "W",
            "Weekly"
        )

    with monthly_tab:

        st.subheader("Monthly Transaction Trends")

        show_period_analysis(
            df,
            "M",
            "Monthly"
        )


# =====================================================
# 12. THEORY-BASED TIME SERIES ANALYSIS
# =====================================================

elif menu == "Theory-Based Time Series Analysis":

    st.header("Theory-Based Time Series Analysis")

    st.write(
        "Explore transaction forecasting using Exponential Smoothing "
        "and ARIMA, together with residual analysis and unusual "
        "transaction-day detection."
    )

    st.divider()

    # Load forecasting results

    try:

        forecast_data = pd.read_csv(
            "dataset/forecasting_results.csv"
        )

    except FileNotFoundError:

        st.error(
            "Forecasting results file not found. "
            "Please run time_series/forecasting_analysis.py first."
        )

        st.stop()

    required_columns = [
        "user_id",
        "date",
        "actual_transaction_count",
        "exponential_smoothing_forecast",
        "arima_forecast",
        "arima_residual",
        "residual_threshold",
        "unusual_transaction_day"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in forecast_data.columns
    ]

    if missing_columns:

        st.error(
            f"Missing columns in forecasting results: {missing_columns}"
        )

        st.stop()

    if forecast_data.empty:

        st.warning(
            "The forecasting results file is empty."
        )

        st.stop()

    forecast_data["date"] = pd.to_datetime(
        forecast_data["date"]
    )

    # Customer selection

    customers = sorted(
        forecast_data["user_id"].dropna().unique()
    )

    selected_customer = st.selectbox(
        "Select Customer",
        customers
    )

    customer_forecast = forecast_data[
        forecast_data["user_id"] == selected_customer
    ].copy()

    customer_forecast = customer_forecast.sort_values(
        "date"
    )

    st.divider()

    # -------------------------------------------------
    # 12.1 EXPONENTIAL SMOOTHING
    # -------------------------------------------------

    st.subheader("1. Exponential Smoothing Forecast")

    st.write(
        "Exponential Smoothing uses previous observations "
        "to estimate future transaction activity."
    )

    fig_es = go.Figure()

    fig_es.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["actual_transaction_count"],
            mode="lines",
            name="Actual Transactions"
        )
    )

    fig_es.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["exponential_smoothing_forecast"],
            mode="lines",
            name="Exponential Smoothing Forecast"
        )
    )

    fig_es.update_layout(
        title=f"Exponential Smoothing - {selected_customer}",
        xaxis_title="Date",
        yaxis_title="Transaction Count",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_es,
        width="stretch"
    )

    st.divider()

    # -------------------------------------------------
    # 12.2 ARIMA FORECAST
    # -------------------------------------------------

    st.subheader("2. ARIMA Forecast")

    st.write(
        "ARIMA (AutoRegressive Integrated Moving Average) "
        "uses past observations and forecast errors to "
        "estimate future transaction activity."
    )

    fig_arima = go.Figure()

    fig_arima.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["actual_transaction_count"],
            mode="lines",
            name="Actual Transactions"
        )
    )

    fig_arima.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["arima_forecast"],
            mode="lines",
            name="ARIMA Forecast"
        )
    )

    fig_arima.update_layout(
        title=f"ARIMA Forecast - {selected_customer}",
        xaxis_title="Date",
        yaxis_title="Transaction Count",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_arima,
        width="stretch"
    )

    st.divider()

    # -------------------------------------------------
    # 12.3 ARIMA RESIDUAL ANALYSIS
    # -------------------------------------------------

    st.subheader("3. ARIMA Residual Analysis")

    st.write(
        "Residuals represent the difference between actual "
        "transaction counts and ARIMA forecast values."
    )

    fig_residual = go.Figure()

    fig_residual.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["arima_residual"],
            mode="lines+markers",
            name="ARIMA Residual"
        )
    )

    fig_residual.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=customer_forecast["residual_threshold"],
            mode="lines",
            name="Upper Threshold",
            line=dict(dash="dash")
        )
    )

    fig_residual.add_trace(
        go.Scatter(
            x=customer_forecast["date"],
            y=-customer_forecast["residual_threshold"],
            mode="lines",
            name="Lower Threshold",
            line=dict(dash="dash")
        )
    )

    fig_residual.add_hline(
        y=0,
        line_dash="dot",
        annotation_text="Zero Residual"
    )

    fig_residual.update_layout(
        title=f"ARIMA Residuals - {selected_customer}",
        xaxis_title="Date",
        yaxis_title="Residual",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_residual,
        width="stretch"
    )

    st.divider()

    # -------------------------------------------------
    # 12.4 RESIDUAL DISTRIBUTION
    # -------------------------------------------------

    st.subheader("4. Residual Distribution")

    st.write(
        "The histogram shows how ARIMA residual values "
        "are distributed for the selected customer."
    )

    fig_histogram = px.histogram(
        customer_forecast,
        x="arima_residual",
        nbins=20,
        title=f"Residual Distribution - {selected_customer}",
        labels={
            "arima_residual": "ARIMA Residual"
        }
    )

    st.plotly_chart(
        fig_histogram,
        width="stretch"
    )

    st.divider()

    # -------------------------------------------------
    # 12.5 UNUSUAL TRANSACTION DAYS
    # -------------------------------------------------

    st.subheader("5. Unusual Transaction Days")

    unusual_days = customer_forecast[
        customer_forecast["unusual_transaction_day"].astype(str).str.lower()
        .isin(["true", "1"])
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Forecasting Records",
        len(customer_forecast)
    )

    col2.metric(
        "Unusual Transaction Days",
        len(unusual_days)
    )

    if not unusual_days.empty:

        st.warning(
            "Unusual transaction activity was detected "
            "on some days for this customer."
        )

        st.dataframe(
            unusual_days[
                [
                    "date",
                    "actual_transaction_count",
                    "arima_forecast",
                    "arima_residual",
                    "residual_threshold"
                ]
            ],
            width="stretch",
            hide_index=True
        )

    else:

        st.success(
            "No unusual transaction days were flagged "
            "for this customer."
        )

    st.divider()

    # -------------------------------------------------
    # 12.6 MODEL MAE COMPARISON
    # -------------------------------------------------

    st.subheader("6. Fixed-Horizon Model MAE Comparison")

    st.write(
        "Mean Absolute Error (MAE) measures the average "
        "absolute difference between actual and forecast "
        "transaction counts. A lower MAE indicates smaller "
        "forecasting errors."
    )

    actual_values = forecast_data[
        "actual_transaction_count"
    ]

    es_values = forecast_data[
        "exponential_smoothing_forecast"
    ]

    arima_values = forecast_data[
        "arima_forecast"
    ]

    es_mae = (
        actual_values - es_values
    ).abs().mean()

    arima_mae = (
        actual_values - arima_values
    ).abs().mean()

    col1, col2 = st.columns(2)

    col1.metric(
        "Exponential Smoothing MAE",
        f"{es_mae:.4f}"
    )

    col2.metric(
        "ARIMA MAE",
        f"{arima_mae:.4f}"
    )

    mae_comparison = pd.DataFrame(
        {
            "Model": [
                "Exponential Smoothing",
                "ARIMA"
            ],
            "MAE": [
                es_mae,
                arima_mae
            ]
        }
    )

    fig_mae = px.bar(
        mae_comparison,
        x="Model",
        y="MAE",
        title="Fixed-Horizon Forecasting Model Comparison",
        text="MAE"
    )

    st.plotly_chart(
        fig_mae,
        width="stretch"
    )

    if es_mae < arima_mae:

        st.info(
            "Exponential Smoothing has a lower MAE "
            "than ARIMA in this fixed-horizon comparison."
        )

    elif arima_mae < es_mae:

        st.info(
            "ARIMA has a lower MAE than Exponential Smoothing "
            "in this fixed-horizon comparison."
        )

    else:

        st.info(
            "Both models have the same MAE "
            "in this fixed-horizon comparison."
        )

    st.caption(
        "Note: These results represent forecasting performance. "
        "An unusual time-series observation is not automatically "
        "a confirmed fraudulent transaction."
    )




# =====================================================
# 13. JANUARY 2027 TRANSACTION FORECAST
# =====================================================

elif menu == "January 2027 Transaction Forecast":

    st.header("January 2027 Transaction Forecast")

    st.write(
        "Forecast daily transaction counts for January 2027 "
        "using the completed January–December 2026 synthetic dataset."
    )

    st.info(
        "January 2027 values are model forecasts, not actual transactions. "
        "The forecast is based on synthetic historical data."
    )

    historical = df[
        (df["timestamp"] >= "2026-01-01") &
        (df["timestamp"] < "2027-01-01")
    ].copy()

    if historical.empty:
        st.error("No 2026 historical transactions were found.")
        st.stop()

    history_start = historical["timestamp"].min().date()
    history_end = historical["timestamp"].max().date()

    if history_end < pd.Timestamp("2026-12-31").date():
        st.warning(
            f"The dataset currently ends on {history_end}. "
            "Run extend_dataset_to_dec2026.py first so this forecast "
            "uses all twelve months of 2026."
        )
        st.stop()

    daily_counts = (
        historical.set_index("timestamp")
        .resample("D")["transaction_id"]
        .count()
        .asfreq("D", fill_value=0)
    )
    daily_counts.index = pd.date_range(
        start="2026-01-01", periods=len(daily_counts), freq="D"
    )
    daily_counts = daily_counts.astype(float)

    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        from statsmodels.tsa.arima.model import ARIMA

        es_model = ExponentialSmoothing(
            daily_counts,
            trend="add",
            damped_trend=True,
            seasonal=None,
            initialization_method="estimated"
        ).fit()

        arima_model = ARIMA(
            daily_counts,
            order=(1, 1, 1)
        ).fit()

        forecast_dates = pd.date_range(
            "2027-01-01", "2027-01-31", freq="D"
        )

        es_forecast = es_model.forecast(31)
        arima_forecast = arima_model.forecast(31)

        forecast_result = pd.DataFrame({
            "Date": forecast_dates,
            "Exponential Smoothing": es_forecast.to_numpy(),
            "ARIMA": arima_forecast.to_numpy()
        })

        forecast_result["Exponential Smoothing"] = (
            forecast_result["Exponential Smoothing"].clip(lower=0)
        )
        forecast_result["ARIMA"] = (
            forecast_result["ARIMA"].clip(lower=0)
        )

    except Exception as error:
        st.error(f"Unable to fit the forecasting models: {error}")
        st.stop()

    st.subheader("Historical Data Used")
    col1, col2, col3 = st.columns(3)
    col1.metric("Historical Transactions", f"{len(historical):,}")
    col2.metric("Historical Start", str(history_start))
    col3.metric("Historical End", str(history_end))

    st.divider()
    st.subheader("Daily Transaction Forecast — January 2027")

    fig_future = go.Figure()
    fig_future.add_trace(go.Scatter(
        x=forecast_result["Date"],
        y=forecast_result["Exponential Smoothing"],
        mode="lines+markers",
        name="Exponential Smoothing"
    ))
    fig_future.add_trace(go.Scatter(
        x=forecast_result["Date"],
        y=forecast_result["ARIMA"],
        mode="lines+markers",
        name="ARIMA"
    ))
    fig_future.update_layout(
        title="Predicted Daily Transaction Counts (1–31 January 2027)",
        xaxis_title="Date",
        yaxis_title="Predicted Transaction Count",
        hovermode="x unified"
    )
    st.plotly_chart(fig_future, width="stretch")

    es_total = forecast_result["Exponential Smoothing"].sum()
    arima_total = forecast_result["ARIMA"].sum()

    col1, col2 = st.columns(2)
    col1.metric("Exponential Smoothing — January Total", f"{es_total:,.0f}")
    col2.metric("ARIMA — January Total", f"{arima_total:,.0f}")

    st.subheader("Daily Forecast Values")
    display_forecast = forecast_result.copy()
    display_forecast["Exponential Smoothing"] = (
        display_forecast["Exponential Smoothing"].round(2)
    )
    display_forecast["ARIMA"] = display_forecast["ARIMA"].round(2)
    st.dataframe(display_forecast, width="stretch", hide_index=True)

    csv_data = forecast_result.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download January 2027 Forecast CSV",
        data=csv_data,
        file_name="january_2027_transaction_forecast.csv",
        mime="text/csv"
    )

    st.caption(
        "Forecasts are estimates based on synthetic 2026 daily transaction "
        "counts. They are not actual future transactions or guaranteed values."
    )



# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.caption(
    "Credit Card Fraud & Spending Behavior Drift Detection | "
    "Academic Project | Simulated Dataset"
)