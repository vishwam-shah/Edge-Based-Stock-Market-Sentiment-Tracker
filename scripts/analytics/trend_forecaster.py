# scripts/analytics/trend_forecaster.py

from pymongo import MongoClient
import pandas as pd
from datetime import datetime
from statsmodels.tsa.arima.model import ARIMA

def get_daily_sentiment_series(collection, source="NewsAPI"):
    cursor = collection.find(
        {"source": source},
        {"timestamp": 1, "sentiment": 1, "_id": 0}
    )

    data = list(cursor)
    if not data:
        return pd.DataFrame()

    df = pd.DataFrame(data)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["sentiment_score"] = df["sentiment"].map({
        "positive": 1,
        "neutral": 0,
        "negative": -1
    })

    # Pivot to wide format
    pivot_df = (
        df.pivot_table(index="date", columns="sentiment", values="sentiment_score", aggfunc="count")
        .fillna(0)
        .astype(int)
    )

    # Ensure consistent column names
    for col in ["positive", "neutral", "negative"]:
        if col not in pivot_df:
            pivot_df[col] = 0

    pivot_df = pivot_df.sort_index()
    return pivot_df


def forecast_sentiment_trend(series, sentiment_type="positive", steps=7):
    if sentiment_type not in series.columns:
        raise ValueError(f"{sentiment_type} not found in data.")

    ts = series[sentiment_type]

    # Fill missing dates
    ts = ts.asfreq("D", fill_value=0)

    # Fit ARIMA
    model = ARIMA(ts, order=(2, 1, 2))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=steps)

    return forecast
