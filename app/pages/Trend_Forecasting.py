import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh
from app.model.sentiment_model import FinBERTSentimentAnalyzer
import matplotlib.pyplot as plt

# Page config
st.set_page_config(page_title="📈 Sentiment Trend Forecast", layout="wide")
st.title("📊 Sentiment Trend Forecasting using FinBERT")
st.markdown("Upload your time-stamped text data and analyze sentiment trend using your fine-tuned FinBERT model.")

# Auto refresh every 10 min
st_autorefresh(interval=600000, key="trend_refresh")

# Load model
try:
    model = FinBERTSentimentAnalyzer()
except Exception as e:
    st.error(f"❌ Could not load model: {e}")
    st.stop()

# Upload CSV
uploaded_file = st.file_uploader("📄 Upload a CSV with 'text' and 'date' columns", type=["csv"])
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns or "date" not in df.columns:
            st.error("CSV must contain 'text' and 'date' columns.")
            st.stop()

        df["date"] = pd.to_datetime(df["date"])
        df["sentiment"] = model.predict(df["text"].astype(str).tolist())

        st.subheader("🧾 Sample Data with Sentiment")
        st.dataframe(df.head())

        # Sentiment Trend
        sentiment_counts = df.groupby([df["date"].dt.date, "sentiment"]).size().unstack(fill_value=0)
        st.subheader("📈 Sentiment Over Time")
        st.line_chart(sentiment_counts)

        # Forecast: Simple Moving Average
        st.subheader("🔮 Simple Sentiment Forecast (Moving Average)")

        daily_scores = df.copy()
        sentiment_score_map = {"negative": -1, "neutral": 0, "positive": 1}
        daily_scores["score"] = daily_scores["sentiment"].map(sentiment_score_map)

        trend_df = daily_scores.groupby(daily_scores["date"].dt.date)["score"].mean().rolling(window=3).mean()
        trend_df = trend_df.dropna()

        st.line_chart(trend_df)

        # Download option
        df["date"] = df["date"].astype(str)
        st.download_button(
            label="⬇️ Download Sentiment CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"sentiment_trend_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Processing failed: {e}")

else:
    st.info("📥 Upload a dataset to get started.")
