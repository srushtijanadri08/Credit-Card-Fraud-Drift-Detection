# Credit Card Fraud and Spending Behaviour Drift Detection

A data science project that combines fraud detection, customer spending behaviour analysis, and time series forecasting to identify unusual transaction patterns and monitor changes in customer spending.

## Project Overview

This project analyzes credit card transactions to identify fraudulent activities and detect changes in customer spending behaviour over time.

It uses time series analysis techniques to understand transaction trends, detect unusual patterns, and forecast future transaction activity.

## Dashboard Screenshots

### 1. Project Overview
![Project Overview](screenshots/project_overview.png)

### 2. Customer Analysis
![Customer Analysis](screenshots/customer_analysis.png)

### 3. Fraud Analysis
![Fraud Analysis](screenshots/fraud_analysis.png)

### 4. Time Series Analysis
![Time Series Analysis](screenshots/time_series_analysis.png)

### 5. January 2027 Transaction Forecast
![January 2027 Forecast](screenshots/january_2027_forecast.png)

## Key Features

- Customer-wise transaction analysis.
- Credit card fraud analysis.
- Spending behaviour drift detection.
- Daily and monthly transaction trend analysis.
- Time series forecasting.
- ARIMA forecasting.
- Exponential Smoothing forecasting.
- Interactive Streamlit dashboard.
- January 2027 transaction count forecasting.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Plotly
- Statsmodels
- Scikit-learn
- Streamlit

## Project Structure

```text
Credit-Card-Fraud-Drift-Detection/
│
├── analysis/
├── dashboard/
│   ├── app.py
│   └── app_updated.py
│
├── dataset/
├── detection/
├── preprocessing/
├── reports/
├── screenshots/
├── time_series/
│
├── extend_dataset_to_dec2026.py
├── requirements.txt
└── README.md
```

## Time Series Techniques

The project uses the following techniques:

1. Exponential Smoothing
2. ARIMA
3. Moving Average
4. Rolling Statistics
5. Change Point Detection
6. Z-Score Analysis
7. Time Series Decomposition

## Dataset Information

The project uses synthetic credit card transaction data.

- Customer transaction records.
- Transaction amounts and timestamps.
- Merchant categories.
- Fraud labels.
- Spending behaviour indicators.

**Note:** July–December 2026 records are synthetically generated to extend the original dataset. January 2027 values are forecasts, not actual transactions.

## Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/srushtijanadri08/Credit-Card-Fraud-Drift-Detection.git
```

### Step 2: Open the project folder

```bash
cd Credit-Card-Fraud-Drift-Detection
```

### Step 3: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

## Future Enhancements

- Improve fraud detection performance.
- Explore additional machine learning models.
- Improve spending behaviour drift detection.
- Enhance forecasting accuracy.
- Add more interactive dashboard features.

## Author

**Srushti Janadri**

Data Science Engineering Student

GitHub: [@srushtijanadri08](https://github.com/srushtijanadri08)

---

*This project was developed as part of Applied Machine Learning and Time Series Analysis learning.*