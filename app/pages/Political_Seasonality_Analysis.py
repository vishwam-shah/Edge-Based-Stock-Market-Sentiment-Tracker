import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
from app.model.sentiment_model import FinBERTSentimentAnalyzer

# Page config
st.set_page_config(page_title="🗳️ Political Seasonality", layout="wide")
st.title("🗳️ Political Seasonality Sentiment Analysis")
st.markdown("Upload time-tagged political or financial data and analyze how sentiment varies during election cycles.")

# Load model
try:
    model = FinBERTSentimentAnalyzer()
except Exception as e:
    st.error(f"❌ Failed to load FinBERT: {e}")
    st.stop()

# Upload
uploaded_file = st.file_uploader("📄 Upload CSV with 'text' and 'date' columns", type=["csv"])
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns or "date" not in df.columns:
            st.error("CSV must have 'text' and 'date' columns.")
            st.stop()

        df["date"] = pd.to_datetime(df["date"])
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month
        df["quarter"] = df["date"].dt.quarter

        st.success(f"📦 {len(df)} records loaded.")
        st.subheader("📅 Date Range")
        st.write(f"From **{df['date'].min().date()}** to **{df['date'].max().date()}**")

        # Sentiment prediction
        df["sentiment"] = model.predict(df["text"].astype(str).tolist())

        # Show sentiment counts per year/quarter
        st.subheader("📊 Sentiment Distribution Over Years")
        yearly_sentiment = df.groupby(["year", "sentiment"]).size().unstack(fill_value=0)
        st.bar_chart(yearly_sentiment)

        st.subheader("📉 Quarterly Sentiment Trends")
        qtr_sentiment = df.groupby(["year", "quarter", "sentiment"]).size().reset_index(name="count")
        pivot_qtr = qtr_sentiment.pivot_table(index=["year", "quarter"], columns="sentiment", values="count", fill_value=0)
        st.line_chart(pivot_qtr)

        # Optional election tagging
        st.subheader("🗳️ Optional: Add Political Events")
        with st.expander("➕ Tag Election Periods"):
            election_start = st.date_input("Election Start Date")
            election_end = st.date_input("Election End Date")
            tag_label = st.text_input("Label for Election Period (e.g., 'Pre-Election')", "Election Period")

            if st.button("Apply Tag"):
                df["season"] = df["date"].apply(
                    lambda x: tag_label if election_start <= x.date() <= election_end else "Other"
                )

                season_df = df.groupby(["season", "sentiment"]).size().unstack(fill_value=0)
                st.subheader("📘 Sentiment by Season Tag")
                st.bar_chart(season_df)

        # Download
        st.download_button(
            "⬇️ Download Labeled Data",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"political_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"❌ Error processing file: {e}")
else:
    st.info("📥 Upload CSV file to start analysis.")
