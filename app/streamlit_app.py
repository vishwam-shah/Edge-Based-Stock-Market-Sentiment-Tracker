# import sys
# import os
# sys.path.append(os.path.abspath(".")) 

# import streamlit as st
# import pandas as pd
# from datetime import datetime, date
# from streamlit_autorefresh import st_autorefresh
# import plotly.express as px
# import plotly.graph_objects as go
# from collections import Counter
# import re
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import MinMaxScaler
# from keras.models import Sequential
# from keras.layers import LSTM, Dense

# from app.model.sentiment_model import FinBERTSentimentAnalyzer
# from scripts.fetch_news import get_live_headlines
# from scripts.fetch_twitter import fetch_tweets
# from scripts.fetch_reddit import fetch_reddit_posts
# from app.db.logger import log_predictions_batch
# from app.db.mongo_client import collection
# from scripts.analytics.trend_forecaster import get_daily_sentiment_series, forecast_sentiment_trend
# import yfinance as yf

# # Page config
# st.set_page_config(page_title="Market Sentiment Tracker", layout="wide")
# st.title("📈 Real-Time Market Sentiment Tracker")
# st.markdown("Using FinBERT to analyze sentiment of live financial news, tweets, and Reddit posts.")



# def color_sentiment(val):
#     val = val.lower()
#     return {
#         "positive": "background-color: #d4edda; color: black",
#         "negative": "background-color: #f8d7da; color: black",
#         "neutral": "background-color: #fff3cd; color: black"
#     }.get(val, "")

# # NEWS
# st.header("📰 News Sentiment Analysis")
# if st.button("🔄 Refresh News"):
#     st.rerun()
# headlines = get_live_headlines()
# news_preds = model.predict(headlines)
# news_df = pd.DataFrame({
#     "text": headlines,
#     "sentiment": news_preds,
#     "emoji": [emoji_map.get(p, "") for p in news_preds],
#     "source": "News",
#     "timestamp": datetime.utcnow()
# })
# log_predictions_batch(news_df)
# st.session_state.combined_sentiment = pd.concat([st.session_state.combined_sentiment, news_df], ignore_index=True)

# # Show News Table
# st.dataframe(news_df[["timestamp", "text", "sentiment", "emoji"]].style.map(color_sentiment, subset=["sentiment"]), use_container_width=True)







# # FORECASTING
# st.subheader("📈 Sentiment Trend Forecasting")
# sentiment_series = get_daily_sentiment_series(collection)
# if sentiment_series.shape[0] < 30:
#     st.warning("⚠️ Not enough data for reliable ARIMA forecast. Minimum 30 days recommended.")
# else:
#     if "avg_sentiment" not in sentiment_series.columns:
#         sentiment_series["avg_sentiment"] = sentiment_series["positive"] - sentiment_series["negative"]
#     forecast = forecast_sentiment_trend(sentiment_series, sentiment_type="avg_sentiment", steps=7)
#     last_date = sentiment_series.index[-1]
#     future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=7)
#     fig = go.Figure()
#     fig.add_trace(go.Scatter(x=sentiment_series.index, y=sentiment_series["positive"], name="Historical Positive"))
#     fig.add_trace(go.Scatter(x=future_dates, y=forecast, name="Forecast (ARIMA)", line=dict(dash='dash')))
#     st.plotly_chart(fig, use_container_width=True)

# # PRICE-SENTIMENT LSTM
# price_df = yf.download("^NSEI", start="2015-01-01", end=date.today().strftime("%Y-%m-%d"))[["Close"]]

# # Fix multi-level columns if any
# if isinstance(price_df.columns, pd.MultiIndex):
#     price_df.columns = price_df.columns.get_level_values(-1)

# sent_df = get_daily_sentiment_series(collection, source="NewsAPI")

# if sent_df is None or sent_df.empty:
#     st.warning("⚠️ No sentiment data from NewsAPI found in DB. Skipping LSTM training.")
# else:
#     if isinstance(sent_df.columns, pd.MultiIndex):
#         sent_df.columns = sent_df.columns.get_level_values(-1)

#     sent_df = sent_df.copy()
#     sent_df.index = pd.to_datetime(sent_df.index)
#     price_df.index = pd.to_datetime(price_df.index)

#     df = price_df.join(sent_df, how='inner')
    
#     sentiment_series = get_daily_sentiment_series(collection, source="NewsAPI")

# if len(sentiment_series) < 30:
#     st.warning("Not enough historical data for reliable forecasting. Try again later.")
# else:
#     forecast = forecast_sentiment_trend(sentiment_series, steps=7)

#     last_date = sentiment_series.index[-1]
#     future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=7)

#     fig = go.Figure()
#     fig.add_trace(go.Scatter(x=sentiment_series.index, y=sentiment_series, name="Avg Daily Sentiment"))
#     fig.add_trace(go.Scatter(x=future_dates, y=forecast, name="7-day Forecast", line=dict(dash="dash")))
#     fig.update_layout(title="Daily Sentiment + Forecast", xaxis_title="Date", yaxis_title="Avg Sentiment Score")
#     st.plotly_chart(fig, use_container_width=True)

import streamlit as st

st.set_page_config(page_title="Market Sentiment Tracker", layout="wide")

st.title("📊 Real-Time Market Sentiment Suite")
st.markdown("""
Welcome to the Market Sentiment Tracker powered by FinBERT and LSTM models.

👉 Use the **sidebar** to navigate:
- 📰 News Sentiment
- 🐦 Twitter Analysis
- 👽 Reddit Trends
- 📈 Forecasting
- 💡 Economic Indicators
""")
