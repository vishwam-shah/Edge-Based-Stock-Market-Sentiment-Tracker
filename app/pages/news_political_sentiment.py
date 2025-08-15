import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import requests
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from app.model.sentiment_model import FinBERTSentimentAnalyzer

# Page config
st.set_page_config(page_title="🗳️ Political Seasonality", layout="wide")
st.title("🗳️ Political Seasonality Sentiment Analysis")
st.markdown("Analyze sentiment of political news across time and election cycles.")

# Helper
def color_sentiment(val):
    val = val.lower()
    return {
        "positive": "background-color: #d4edda; color: black",
        "negative": "background-color: #f8d7da; color: black",
        "neutral": "background-color: #fff3cd; color: black"
    }.get(val, "")

# Load FinBERT model
try:
    model = FinBERTSentimentAnalyzer()
except Exception as e:
    st.error(f"❌ Failed to load FinBERT: {e}")
    st.stop()

# ==== LIVE API FETCH ====

st.subheader("📡 Live Political News Sentiment")
finnhub_api_key = os.getenv("FINNHUB_API_KEY") or st.text_input("🔐 Enter your Finnhub API Key", type="password")
country = st.selectbox("🌍 Country", options=["IN", "US", "GB", "CA", "AU"], index=0)
n_articles = st.slider("📰 Number of Headlines", min_value=5, max_value=100, value=20)

if st.button("📥 Fetch & Analyze News"):
    with st.spinner("Fetching headlines..."):
        try:
            headers = {"X-Finnhub-Token": finnhub_api_key}
            res = requests.get("https://finnhub.io/api/v1/news?category=general", headers=headers)

            if res.status_code != 200:
                raise Exception(res.text)

            news = res.json()
            headlines = [item["headline"] for item in news if "headline" in item][:n_articles]
            timestamps = [datetime.fromtimestamp(item["datetime"]) for item in news if "datetime" in item][:n_articles]

            if not headlines:
                st.warning("No headlines retrieved.")
            else:
                sentiments = model.predict(headlines)
                df_live = pd.DataFrame({"date": timestamps, "text": headlines, "sentiment": sentiments})
                df_live["year"] = pd.to_datetime(df_live["date"]).dt.year
                df_live["month"] = pd.to_datetime(df_live["date"]).dt.month
                df_live["quarter"] = pd.to_datetime(df_live["date"]).dt.quarter

                st.success(f"✅ Fetched and analyzed {len(df_live)} articles.")

                # Display table
                st.dataframe(df_live[["date", "text", "sentiment"]].style.applymap(color_sentiment, subset=["sentiment"]),
        use_container_width=True)

                # Sentiment count
                st.bar_chart(df_live["sentiment"].value_counts())

                # Optional tagging
                with st.expander("🗳️ Tag Election Period"):
                    election_start = st.date_input("Election Start Date", datetime.now() - timedelta(days=30))
                    election_end = st.date_input("Election End Date", datetime.now())
                    label = st.text_input("Tag Label", "Election Period")

                    if st.button("🏷️ Apply Election Tag"):
                        df_live["season"] = df_live["date"].dt.date.apply(
                            lambda d: label if election_start <= d <= election_end else "Other"
                        )
                        seasonal_chart = df_live.groupby(["season", "sentiment"]).size().unstack(fill_value=0)
                        st.bar_chart(seasonal_chart)

                # Download
                st.download_button(
                    "⬇️ Download News Sentiment CSV",
                    df_live.to_csv(index=False).encode("utf-8"),
                    file_name=f"live_political_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Error fetching news: {e}")
