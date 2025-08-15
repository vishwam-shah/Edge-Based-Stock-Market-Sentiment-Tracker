import sys
import os
sys.path.append(os.path.abspath(".")) 

import streamlit as st
import pandas as pd
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
from collections import Counter
import re

from scripts.fetch_reddit import fetch_reddit_posts
from app.db.logger import log_reddit_sentiment_batch
from app.model.sentiment_model import FinBERTSentimentAnalyzer

# Wide layout
st.set_page_config(page_title="Reddit Sentiment", layout="wide")

# Auto refresh every 60 seconds
st_autorefresh(interval=60000, key="refresh")

# Model initialization
model = FinBERTSentimentAnalyzer()

# Session state setup
if "reddit_df" not in st.session_state:
    st.session_state.reddit_df = None
if "combined_sentiment" not in st.session_state:
    st.session_state.combined_sentiment = pd.DataFrame()

# Title
st.title("👽 Reddit Sentiment Analysis")
st.markdown("Analyze recent Reddit posts from any subreddit using FinBERT for sentiment scoring.")

# Helper
def color_sentiment(val):
    val = val.lower()
    return {
        "positive": "background-color: #d4edda; color: black",
        "negative": "background-color: #f8d7da; color: black",
        "neutral": "background-color: #fff3cd; color: black"
    }.get(val, "")

# REDDIT FORM
with st.form("reddit_form"):
    subreddit = st.text_input("📥 Enter a subreddit", value="stocks")
    reddit_limit = st.slider("🧵 Number of Reddit Posts", 10, 100, 25)
    reddit_submit = st.form_submit_button("🔍 Fetch and Analyze")

# REDDIT ANALYSIS
if reddit_submit:
    with st.spinner("Fetching Reddit posts..."):
        reddit_df = fetch_reddit_posts(subreddit=subreddit, limit=reddit_limit)

    if reddit_df.empty:
        st.warning("⚠️ No posts found.")
    else:
        texts = reddit_df["text"].astype(str).fillna("").tolist()
        reddit_df["sentiment"] = model.predict(texts)
        reddit_df["source"] = "Reddit"
        reddit_df["timestamp"] = datetime.utcnow()
        st.session_state.reddit_df = reddit_df
        
        # Log to MongoDB with specific schema
        success = log_reddit_sentiment_batch(reddit_df)
        if success:
            st.success(f"✅ Logged {len(reddit_df)} Reddit posts to MongoDB")
        else:
            st.warning("⚠️ Failed to log to MongoDB")

        # Merge with session state
        st.session_state.combined_sentiment = pd.concat(
            [st.session_state.combined_sentiment, reddit_df],
            ignore_index=True
        )
        st.success(f"✅ Logged {len(reddit_df)} Reddit posts")

# REDDIT RESULTS TABLE
if st.session_state.reddit_df is not None:
    rdf = st.session_state.reddit_df.copy()
    rdf["timestamp"] = pd.to_datetime(rdf["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")

    st.subheader("🧾 Analyzed Reddit Posts")
    st.dataframe(
        rdf[["timestamp", "title", "sentiment"]]
        .style.applymap(color_sentiment, subset=["sentiment"]),
        use_container_width=True
    )

    # Download Button
    st.download_button(
        "⬇️ Download Reddit CSV",
        rdf.to_csv(index=False).encode("utf-8"),
        f"reddit_sentiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        "text/csv"
    )

    # Top keywords
    all_text = " ".join(rdf["text"].astype(str).tolist()).lower()
    words = re.findall(r"\b\w+\b", all_text)
    stopwords = set(["the", "is", "a", "to", "and", "of", "for", "on", "in", "at", "this", "that", "with", "as", "by"])
    keywords = [w for w in words if w not in stopwords]
    top_kws = Counter(keywords).most_common(10)

    st.subheader("🔍 Top Keywords")
    st.bar_chart(pd.DataFrame(top_kws, columns=["Keyword", "Frequency"]).set_index("Keyword"))
