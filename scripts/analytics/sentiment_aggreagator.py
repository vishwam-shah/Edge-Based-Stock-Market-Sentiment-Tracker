# scripts/analytics/sentiment_aggregator.py

import pandas as pd

def get_daily_sentiment_series(collection, source="NewsAPI"):
    cursor = collection.find(
        {"source": source},
        {"timestamp": 1, "sentiment": 1, "_id": 0}
    )
    df = pd.DataFrame(list(cursor))
    if df.empty: return pd.Series(dtype=float)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["score"] = df["sentiment"].map({"positive":1, "neutral":0, "negative":-1})
    daily = df.groupby("date")["score"].mean()
    daily.index = pd.to_datetime(daily.index)
    return daily.asfreq("D", fill_value=0)
