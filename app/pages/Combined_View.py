import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime
from collections import Counter
import re
from streamlit_autorefresh import st_autorefresh
from app.model.sentiment_model import FinBERTSentimentAnalyzer
from app.utils.sentiment_loader import load_combined_sentiment

# App config and refresh
st.set_page_config(page_title="📊 Combined Sentiment View", layout="wide")
st_autorefresh(interval=60000, key="refresh")
model = FinBERTSentimentAnalyzer()

# Session defaults
if "sentiment_history" not in st.session_state:
    st.session_state.sentiment_history = []
if "combined_sentiment" not in st.session_state:
    st.session_state.combined_sentiment = pd.DataFrame()
if "reddit_df" not in st.session_state:
    st.session_state.reddit_df = None

st.header("📊 Unified Sentiment Overview")

# Try session or fallback to MongoDB
combined_data = st.session_state.get("combined_sentiment")
if combined_data is None or combined_data.empty:
    st.info("📡 Loading sentiment data from MongoDB...")
    try:
        combined_data = load_combined_sentiment(sources=["News", "Reddit", "Twitter"], days=7)
        st.session_state.combined_sentiment = combined_data
    except Exception as e:
        st.error(f"❌ Failed to load data from MongoDB: {str(e)}")
        combined_data = pd.DataFrame()

# Fallback demo data if no proper data
if combined_data.empty or "timestamp" not in combined_data.columns:
    st.warning("⚠️ No valid sentiment data found. Displaying mock data.")
    combined_data = pd.DataFrame({
        "text": ["Markets rally", "Recession fears rise", "Tech sector stable"],
        "sentiment": ["positive", "negative", "neutral"],
        "timestamp": [datetime.utcnow()] * 3,
        "source": ["News", "Reddit", "Twitter"]
    })

if isinstance(combined_data, pd.DataFrame) and not combined_data.empty:
    combined_df = combined_data.copy()

    # Validate required columns
    if "timestamp" not in combined_df.columns or "sentiment" not in combined_df.columns:
        st.warning("⚠️ Required columns missing in data.")
        st.write("Available columns:", combined_df.columns.tolist())
    else:
        combined_df["timestamp"] = pd.to_datetime(combined_df["timestamp"])
        st.write("### Total Records:", len(combined_df))

        # Pie chart
        pie_data = combined_df["sentiment"].value_counts().reset_index()
        pie_data.columns = ["Sentiment", "Count"]
        st.plotly_chart(
            px.pie(pie_data, names="Sentiment", values="Count",
                   color_discrete_map={"positive": "green", "neutral": "gold", "negative": "red"}),
            use_container_width=True
        )

        # Sentiment over time
        combined_df["hour"] = combined_df["timestamp"].dt.strftime("%H:%M")
        trend_df = combined_df.groupby(["hour", "sentiment"]).size().unstack(fill_value=0)
        for col in ["positive", "negative", "neutral"]:
            if col not in trend_df.columns:
                trend_df[col] = 0
        trend_df = trend_df.reset_index()
        st.plotly_chart(
            px.line(trend_df, x="hour", y=["positive", "negative", "neutral"], markers=True,
                    title="Sentiment Trends by Hour"),
            use_container_width=True
        )

        # Keyword frequency
        all_text = " ".join(combined_df["text"].astype(str).tolist()).lower()
        words = re.findall(r"\b\w+\b", all_text)
        stopwords = set(["the", "is", "a", "to", "and", "of", "for", "on", "in", "at", "this", "that", "with", "as", "by"])
        keywords = [w for w in words if w not in stopwords]
        top_kws = Counter(keywords).most_common(10)
        st.write("### 🔍 Top Keywords")
        st.bar_chart(pd.DataFrame(top_kws, columns=["Keyword", "Frequency"]).set_index("Keyword"))

        # Download
        st.download_button("⬇️ Download All Sentiment CSV",
                           combined_df.to_csv(index=False).encode("utf-8"),
                           f"all_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", "text/csv")

        # Alert
        neg_ratio = (combined_df["sentiment"].str.lower() == "negative").sum() / len(combined_df) * 100
        if neg_ratio > 60:
            st.error(f"🚨 High Negative Sentiment Detected! ({neg_ratio:.1f}%)")
else:
    st.info("ℹ️ No combined sentiment data found.")
