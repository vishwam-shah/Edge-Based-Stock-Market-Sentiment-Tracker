# TWITTER
import sys
import os
sys.path.append(os.path.abspath(".")) 

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from streamlit_autorefresh import st_autorefresh
from collections import Counter
import tweepy
import time
import json
import pickle
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from scripts.fetch_twitter import fetch_tweets
from app.db.logger import log_twitter_sentiment_batch
from app.model.sentiment_model import FinBERTSentimentAnalyzer

# Create cache directory
cache_dir = "cache"
if not os.path.exists(cache_dir):
    os.makedirs(cache_dir)

def clear_all_cache():
    """Clear all cached data"""
    try:
        cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
        for cache_file in cache_files:
            os.remove(os.path.join(cache_dir, cache_file))
        return len(cache_files)
    except Exception as e:
        print(f"Cache clear failed: {e}")
        return 0

def get_cache_filename(keyword):
    """Generate cache filename for keyword"""
    safe_keyword = "".join(c for c in keyword if c.isalnum() or c in (' ', '-', '_')).rstrip()
    safe_keyword = safe_keyword.replace(' ', '_')
    return os.path.join(cache_dir, f"twitter_{safe_keyword}.pkl")

def save_to_cache(keyword, data):
    """Save data to cache with timestamp"""
    try:
        cache_data = {
            'timestamp': datetime.now(),
            'data': data
        }
        with open(get_cache_filename(keyword), 'wb') as f:
            pickle.dump(cache_data, f)
    except Exception as e:
        print(f"Cache save failed: {e}")

def load_from_cache(keyword, max_age_minutes=30):
    """Load data from cache if it's fresh enough"""
    try:
        cache_file = get_cache_filename(keyword)
        if not os.path.exists(cache_file):
            return None
        
        with open(cache_file, 'rb') as f:
            cache_data = pickle.load(f)
        
        # Check if cache is still fresh
        age = datetime.now() - cache_data['timestamp']
        if age.total_seconds() < max_age_minutes * 60:
            return cache_data['data']
        else:
            # Cache is stale
            return None
    except Exception as e:
        print(f"Cache load failed: {e}")
        return None

# Wide layout
st.set_page_config(page_title="Twitter Sentiment", layout="wide")

# Auto refresh every 10 minutes instead of 1 minute to avoid rate limits
st_autorefresh(interval=600000, key="refresh")

# Model initialization
model = FinBERTSentimentAnalyzer()

class TwitterAPIClient:
    def __init__(self):
        # Load credentials from .env file
        self.api_key = os.getenv("TWITTER_API_KEY")
        self.api_secret = os.getenv("TWITTER_API_SECRET_KEY")
        self.bearer_token = os.getenv("TWITTER_BEARER")
        self.access_token = os.getenv("TWITTER_ACCESS_TOKEN")
        self.access_token_secret = os.getenv("TWITTER_ACCESS_TOKEN_SECRET")
        
        self.client = None
        self.api_v1 = None
        self.rate_limit_status = {"remaining": 0, "reset_time": None}
        
        # Debug: Show if credentials are loaded
        self.credentials_loaded = all([
            self.api_key, self.api_secret, self.bearer_token, 
            self.access_token, self.access_token_secret
        ])
        
    def initialize_client(self):
        """Initialize Twitter API client with your credentials"""
        try:
            if not self.credentials_loaded:
                st.error("❌ Twitter credentials not found in .env file")
                return False
            
            # Initialize Twitter API v2 client WITHOUT wait_on_rate_limit
            self.client = tweepy.Client(
                bearer_token=self.bearer_token,
                consumer_key=self.api_key,
                consumer_secret=self.api_secret,
                access_token=self.access_token,
                access_token_secret=self.access_token_secret,
                wait_on_rate_limit=False  # We'll handle rate limits manually
            )
            
            # Initialize API v1.1 for additional features
            auth = tweepy.OAuth1UserHandler(
                self.api_key, self.api_secret, 
                self.access_token, self.access_token_secret
            )
            self.api_v1 = tweepy.API(auth, wait_on_rate_limit=False)  # Manual rate limit handling
            
            # Test the connection
            try:
                # Test API v2
                me = self.client.get_me()
                if me.data:
                    st.success(f"✅ Connected as @{me.data.username}")
                    return True
                else:
                    st.warning("⚠️ API v2 connection issue, trying v1.1...")
            except Exception as e:
                st.warning(f"⚠️ API v2 failed: {e}")
            
            # Test API v1.1 as fallback
            try:
                user = self.api_v1.verify_credentials()
                if user:
                    st.success(f"✅ Connected via API v1.1 as @{user.screen_name}")
                    return True
            except Exception as e:
                st.error(f"❌ API v1.1 also failed: {e}")
                return False
                
        except Exception as e:
            st.error(f"❌ Twitter API initialization failed: {e}")
            return False
    
    def get_rate_limit_status(self):
        """Get current rate limit status with error handling"""
        try:
            if self.api_v1:
                # Get actual rate limit status from API v1.1
                rate_limit = self.api_v1.rate_limit_status()  # Correct method name
                search_limits = rate_limit['resources']['search']['/search/tweets']
                return {
                    "search_remaining": search_limits['remaining'],
                    "reset_time": datetime.fromtimestamp(search_limits['reset']),
                    "limit": search_limits['limit']
                }
            return {"search_remaining": 0, "reset_time": datetime.now(), "limit": 180}
        except tweepy.TooManyRequests:
            # Rate limit exceeded when checking rate limits
            return {"search_remaining": 0, "reset_time": datetime.now() + timedelta(minutes=15), "limit": 180}
        except Exception as e:
            # Return conservative estimates if we can't check
            print(f"Rate limit check failed: {e}")
            return {"search_remaining": 5, "reset_time": datetime.now() + timedelta(minutes=15), "limit": 180}
    
    def search_tweets_v2(self, keyword, limit=50):
        """Search tweets using Twitter API v2 with improved rate limit handling"""
        try:
            if not self.client:
                raise Exception("Twitter API v2 client not initialized")
            
            # Use very conservative limits for v2 API
            actual_limit = min(limit, 10)  # Very small limit to avoid rate limiting
            
            # Enhanced search query
            search_query = f"({keyword}) -is:retweet -is:reply lang:en"
            
            # Search for tweets with minimal requests
            tweets = self.client.search_recent_tweets(
                query=search_query,
                tweet_fields=['created_at', 'author_id', 'public_metrics', 'lang'],
                max_results=actual_limit
            )
            
            tweet_data = []
            if tweets.data:
                for tweet in tweets.data:
                    tweet_data.append({
                        'id': tweet.id,
                        'text': tweet.text,
                        'created_at': tweet.created_at,
                        'author_id': tweet.author_id,
                        'retweet_count': tweet.public_metrics.get('retweet_count', 0) if tweet.public_metrics else 0,
                        'like_count': tweet.public_metrics.get('like_count', 0) if tweet.public_metrics else 0,
                        'reply_count': tweet.public_metrics.get('reply_count', 0) if tweet.public_metrics else 0,
                        'quote_count': tweet.public_metrics.get('quote_count', 0) if tweet.public_metrics else 0,
                        'keyword': keyword,
                        'api_version': 'v2'
                    })
            
            st.success(f"✅ Fetched {len(tweet_data)} tweets via API v2")
            return pd.DataFrame(tweet_data)
            
        except tweepy.TooManyRequests:
            st.warning("⏳ Rate limit reached for API v2")
            return pd.DataFrame()
        except Exception as e:
            if "rate limit" in str(e).lower():
                st.warning(f"⏳ API v2 rate limit reached: {e}")
            else:
                st.error(f"❌ Twitter API v2 search failed: {e}")
            return pd.DataFrame()
    
    def search_tweets_v1(self, keyword, limit=50):
        """Search tweets using Twitter API v1.1 with rate limit handling"""
        try:
            if not self.api_v1:
                raise Exception("Twitter API v1.1 not initialized")
            
            # Check rate limits before making requests
            rate_status = self.get_rate_limit_status()
            if rate_status["search_remaining"] <= 1:
                wait_time = (rate_status["reset_time"] - datetime.now()).total_seconds()
                if wait_time > 0:
                    st.warning(f"⏳ Rate limit reached. Next reset in {wait_time/60:.1f} minutes")
                    raise tweepy.TooManyRequests("Rate limit exceeded")
            
            # Use smaller batches to avoid hitting limits
            actual_limit = min(limit, 15, rate_status["search_remaining"] * 10)
            
            # Search tweets with conservative parameters
            tweets = tweepy.Cursor(
                self.api_v1.search_tweets,
                q=f"{keyword} -filter:retweets -filter:replies",
                lang="en",
                result_type="recent",  # Changed from "mixed" to "recent" for better rate limit efficiency
                tweet_mode="extended",
                count=15  # Conservative batch size
            ).items(actual_limit)
            
            tweet_data = []
            for tweet in tweets:
                tweet_data.append({
                    'id': tweet.id,
                    'text': tweet.full_text,
                    'created_at': tweet.created_at,
                    'author_id': tweet.user.id,
                    'username': tweet.user.screen_name,
                    'verified': tweet.user.verified,
                    'retweet_count': tweet.retweet_count,
                    'like_count': tweet.favorite_count,
                    'reply_count': 0,  # Not available in v1.1
                    'quote_count': 0,  # Not available in v1.1
                    'keyword': keyword,
                    'api_version': 'v1.1'
                })
            
            st.success(f"✅ Fetched {len(tweet_data)} tweets via API v1.1")
            return pd.DataFrame(tweet_data)
            
        except tweepy.TooManyRequests:
            st.warning("⏳ Rate limit reached for API v1.1")
            return pd.DataFrame()
        except Exception as e:
            if "rate limit" in str(e).lower():
                st.warning(f"⏳ API v1.1 rate limit: {e}")
            else:
                st.error(f"❌ Twitter API v1.1 search failed: {e}")
            return pd.DataFrame()
    
    def search_tweets(self, keyword, limit=50):
        """Search tweets with cache and rate limit management"""
        # First, try to load from cache
        cached_data = load_from_cache(keyword, max_age_minutes=30)
        if cached_data is not None and len(cached_data) >= limit:
            st.info(f"📦 Using cached data ({len(cached_data)} tweets)")
            return cached_data.head(limit)
        
        # Try to check rate limits (this itself might fail due to rate limits)
        try:
            rate_status = self.get_rate_limit_status()
            if rate_status["search_remaining"] <= 1:
                wait_time = (rate_status["reset_time"] - datetime.now()).total_seconds()
                if wait_time > 0:
                    st.warning(f"⏳ Rate limit reached. Using cached data or sample data.")
                    if cached_data is not None:
                        return cached_data.head(limit)
                    else:
                        return pd.DataFrame()  # Will trigger sample data
        except:
            # If we can't even check rate limits, we're probably rate limited
            st.warning("⏳ Unable to check rate limits. Using cached data or sample data.")
            if cached_data is not None:
                return cached_data.head(limit)
            else:
                return pd.DataFrame()
        
        # Try API v1.1 first (more reliable for search)
        df = self.search_tweets_v1(keyword, limit)
        
        # If v1.1 fails, try v2 as fallback
        if len(df) == 0:
            st.info("🔄 Trying API v2 as fallback...")
            df = self.search_tweets_v2(keyword, limit)
        
        # Save successful results to cache
        if len(df) > 0:
            save_to_cache(keyword, df)
        
        return df

def get_sample_tweets(keyword, limit=30):
    """Generate sample tweets for demonstration when API is not available"""
    
    financial_keywords = {
        "stock market": [
            "Stock market hitting new highs today! 📈 #investing #stocks",
            "Market volatility is crazy right now. Time to buy or sell? 🤔 #trading",
            "Just saw the Dow drop 200 points. What's happening? 😰 #stockmarket",
            "Bull market continues! My portfolio is looking good 💰 #finance",
            "Market correction incoming? Better be careful out there 📉 #investing",
            "S&P 500 breaking resistance levels! 🚀 #SPY #trading",
            "Fed meeting tomorrow. Expecting rate cuts? 🏦 #federalreserve",
            "Tech stocks leading the rally today 💻 #NASDAQ #technology"
        ],
        "AAPL": [
            "Apple just announced amazing quarterly earnings! 🍎📈 #AAPL #Apple",
            "iPhone sales are through the roof! Bullish on $AAPL 📱💚",
            "Apple stock looking weak today. Should I hold or sell? 🤷‍♂️ #AAPL",
            "Tim Cook's vision for Apple is incredible. Long $AAPL 🚀 #Apple",
            "Apple services revenue growing fast. This is huge! 📊 #AAPL",
            "New iPhone launch event was disappointing 😞 $AAPL #Apple",
            "Apple hitting all-time highs! 🎯 $AAPL #investing",
            "Loving my new MacBook Pro! Apple ecosystem is unbeatable 💻 #AAPL"
        ],
        "TSLA": [
            "Tesla deliveries beat expectations again! 🚗⚡ #TSLA #Tesla",
            "Elon Musk's latest tweet moved Tesla stock 5%! 😂 #TSLA #ElonMusk",
            "Tesla's autonomous driving is the future 🤖🚙 #TSLA #AI",
            "Tesla stock too volatile for my taste 📉📈 #TSLA",
            "Electric vehicle revolution led by Tesla! 🌱⚡ #TSLA #EV",
            "Tesla Cybertruck production finally starting! 🛻 #TSLA #Cybertruck",
            "Supercharger network expanding globally 🔌 #TSLA #Tesla",
            "Tesla energy business is undervalued 🔋 #TSLA #renewable"
        ],
        "Bitcoin": [
            "Bitcoin to the moon! 🚀🌙 #Bitcoin #BTC",
            "Cryptocurrency market is so unpredictable 😵‍💫 #crypto #Bitcoin",
            "Bitcoin breaking $50k resistance! 💎 #BTC #cryptocurrency",
            "Just bought the Bitcoin dip! Time to HODL 💎🙌 #Bitcoin",
            "Bitcoin adoption by institutions is accelerating 🏦 #BTC",
            "Bitcoin halving event approaching! 📅 #Bitcoin #halving",
            "Lightning network making Bitcoin payments faster ⚡ #BTC",
            "Bitcoin ETF approval could be huge! 📈 #Bitcoin #ETF"
        ]
    }
    
    # Find matching keywords
    sample_tweets = []
    for key, tweets in financial_keywords.items():
        if keyword.lower() in key.lower() or key.lower() in keyword.lower():
            sample_tweets.extend(tweets)
    
    # If no specific match, use general financial tweets
    if not sample_tweets:
        sample_tweets = [
            f"Great analysis on {keyword} market trends today! 📊 #finance",
            f"Bullish on {keyword} for the long term 📈 #investing",
            f"{keyword} looking volatile today, what's your take? 🤔 #trading",
            f"Just bought more {keyword} on this dip! 💰 #investing",
            f"Bearish sentiment on {keyword} - time to sell? 📉 #trading",
            f"{keyword} fundamentals look strong 💪 #analysis",
            f"Technical analysis shows {keyword} breakout pattern 📈 #TA",
            f"News about {keyword} is everywhere today 📰 #news"
        ]
    
    # Create sample dataframe
    import random
    selected_tweets = random.sample(sample_tweets * 3, min(limit, len(sample_tweets) * 3))
    
    tweet_data = []
    for i, tweet in enumerate(selected_tweets):
        tweet_data.append({
            'id': f"sample_{i}",
            'text': tweet,
            'created_at': datetime.now() - timedelta(minutes=random.randint(1, 180)),
            'author_id': f"user_{random.randint(1000, 9999)}",
            'username': f"trader_{random.randint(100, 999)}",
            'verified': random.choice([True, False]),
            'retweet_count': random.randint(0, 100),
            'like_count': random.randint(0, 500),
            'reply_count': random.randint(0, 50),
            'quote_count': random.randint(0, 25),
            'keyword': keyword,
            'api_version': 'sample',
            'source': 'sample'
        })
    
    return pd.DataFrame(tweet_data)

def validate_and_clean_predictions(predictions):
    """Clean and validate sentiment predictions"""
    if not predictions:
        return []
    
    cleaned = []
    label_mapping = {
        'LABEL_0': 'negative', '0': 'negative', 0: 'negative',
        'LABEL_1': 'neutral', '1': 'neutral', 1: 'neutral', 
        'LABEL_2': 'positive', '2': 'positive', 2: 'positive',
        'positive': 'positive', 'pos': 'positive',
        'negative': 'negative', 'neg': 'negative',
        'neutral': 'neutral', 'neu': 'neutral'
    }
    
    for pred in predictions:
        pred_str = str(pred).lower().strip()
        if pred_str in label_mapping:
            cleaned.append(label_mapping[pred_str])
        elif 'positive' in pred_str or 'pos' in pred_str:
            cleaned.append('positive')
        elif 'negative' in pred_str or 'neg' in pred_str:
            cleaned.append('negative')
        else:
            cleaned.append('neutral')
    
    return cleaned

def safe_log_predictions(log_data):
    """Safely log Twitter predictions with error handling"""
    try:
        if hasattr(log_twitter_sentiment_batch, '__call__'):
            success = log_twitter_sentiment_batch(log_data)
            if success:
                st.success("✅ Twitter predictions logged to MongoDB")
            else:
                st.warning("⚠️ Failed to log to MongoDB")
        else:
            st.info("ℹ️ Twitter logging function not available")
    except Exception as e:
        st.warning(f"⚠️ Twitter logging failed: {e}")

# Initialize Twitter client
twitter_client = TwitterAPIClient()

# Main UI
st.title("🐤 Twitter Sentiment Analysis")
st.markdown("*Powered by your Twitter API credentials*")

# API Status Panel
st.subheader("🔑 API Status")
col1, col2, col3, col4 = st.columns(4)

with col1:
    if twitter_client.credentials_loaded:
        st.success("✅ Credentials Loaded")
    else:
        st.error("❌ Missing Credentials")

with col2:
    if twitter_client.initialize_client():
        st.success("✅ API Connected")
        api_connected = True
    else:
        st.error("❌ Connection Failed")
        api_connected = False

with col3:
    if api_connected:
        rate_limit = twitter_client.get_rate_limit_status()
        remaining = rate_limit.get('search_remaining', 0)
        reset_time = rate_limit.get('reset_time', datetime.now())
        
        if remaining > 10:
            st.success(f"🔄 Searches: {remaining}")
        elif remaining > 0:
            st.warning(f"⚠️ Searches: {remaining}")
        else:
            minutes_until_reset = (reset_time - datetime.now()).total_seconds() / 60
            st.error(f"❌ Rate Limited ({minutes_until_reset:.0f}m)")
    else:
        st.warning("⚠️ Rate Limit Unknown")

with col4:
    if api_connected:
        st.success("🔥 Live Data")
    else:
        st.warning("🧪 Sample Data")

# Enhanced Information Panel
st.info("""
💡 **Real Twitter API Integration:**
- 🔑 **Your API Keys**: Uses credentials from your .env file
- 📊 **Live Data**: Real-time tweets from Twitter API v2 & v1.1
- 🎯 **Smart Search**: Filters retweets, replies, and non-English tweets
- 📈 **Full Metrics**: Likes, retweets, replies, quotes, and engagement
- 🔄 **Auto Fallback**: API v2 → API v1.1 → Cache → Sample data
- 💾 **Rate Limit Handling**: Uses cache when limits reached (resets every 15 minutes)
- ⚡ **Performance**: Caches results for 30 minutes to reduce API calls
""")

# Enhanced Tweet Fetching Form
with st.form("twitter_search_form"):
    st.subheader("🔍 Tweet Search Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        keyword = st.text_input("🔎 Search Keyword", "stock market", 
                               help="Enter stock symbols (AAPL, TSLA) or financial terms")
        tweet_limit = st.slider("📊 Number of Tweets", 5, 50, 15)  # Reduced default and max
    
    with col2:
        popular_keywords = st.selectbox("🔥 Popular Keywords", 
                                      ["Custom", "stock market", "AAPL", "TSLA", "Bitcoin", "SPY", "Federal Reserve", "inflation"])
        if popular_keywords != "Custom":
            keyword = popular_keywords
        
        # Show cache status
        cached_data = load_from_cache(keyword, max_age_minutes=30)
        if cached_data is not None:
            st.info(f"📦 Cache: {len(cached_data)} tweets")
        else:
            st.warning("📦 No cache available")
    
    twitter_submit = st.form_submit_button("🚀 Fetch and Analyze Tweets", type="primary")

# Cache controls outside the form
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🗑️ Clear Cache"):
        try:
            cache_file = get_cache_filename(keyword)
            if os.path.exists(cache_file):
                os.remove(cache_file)
                st.success("✅ Cache cleared")
            else:
                st.warning("⚠️ No cache to clear")
        except Exception as e:
            st.error(f"❌ Cache clear failed: {e}")

with col2:
    if st.button("🔄 Force Refresh"):
        try:
            cache_file = get_cache_filename(keyword)
            if os.path.exists(cache_file):
                os.remove(cache_file)
            st.success("✅ Cache cleared, refresh the page")
        except Exception as e:
            st.error(f"❌ Refresh failed: {e}")

with col3:
    if st.button("ℹ️ Cache Status"):
        try:
            cache_files = [f for f in os.listdir(cache_dir) if f.endswith('.pkl')]
            st.info(f"📦 {len(cache_files)} cache files found")
        except Exception as e:
            st.error(f"❌ Cache status check failed: {e}")

# Main Analysis Logic
if twitter_submit:
    with st.spinner(f"Fetching {tweet_limit} tweets about '{keyword}'..."):
        
        # Check if we should use API or cache/sample data
        use_api = api_connected
        
        # Check rate limits if API is connected
        if api_connected:
            rate_status = twitter_client.get_rate_limit_status()
            remaining = rate_status.get('search_remaining', 0)
            
            if remaining <= 1:
                reset_time = rate_status.get('reset_time', datetime.now())
                wait_minutes = (reset_time - datetime.now()).total_seconds() / 60
                st.warning(f"⏳ API rate limit reached. Reset in {wait_minutes:.1f} minutes")
                use_api = False
        
        # Try to get tweets
        if use_api:
            try:
                twitter_df = twitter_client.search_tweets(keyword, tweet_limit)
                if len(twitter_df) > 0:
                    data_source = f"Twitter API {twitter_df.iloc[0]['api_version']}"
                else:
                    data_source = "API (No Results)"
                    use_api = False  # Fall back to other methods
            except Exception as e:
                st.warning(f"⚠️ API Error: {e}")
                use_api = False
                twitter_df = pd.DataFrame()
        
        # Fallback to cache or sample data
        if not use_api or len(twitter_df) == 0:
            # Try cache first
            cached_data = load_from_cache(keyword, max_age_minutes=60)  # Longer cache time when rate limited
            if cached_data is not None:
                twitter_df = cached_data.head(tweet_limit)
                data_source = "Cached Data"
                st.info(f"📦 Using cached tweets ({len(twitter_df)} available)")
            else:
                # Try existing fetch_tweets function
                try:
                    twitter_df = fetch_tweets(keyword=keyword, limit=tweet_limit)
                    data_source = "Fetch Function"
                except Exception as e:
                    st.warning(f"⚠️ Fetch function failed: {e}")
                    # Final fallback to sample data
                    twitter_df = get_sample_tweets(keyword, tweet_limit)
                    data_source = "Sample Data"

    if len(twitter_df) == 0:
        st.error("❌ No tweets found. Please try:")
        st.write("- Different keyword (e.g., 'AAPL', 'Bitcoin', 'Federal Reserve')")
        st.write("- Check your Twitter API credentials in .env file")
        st.write("- Wait for Twitter API rate limit reset")
        st.write("- Try again in 15 minutes")
        
    else:
        # Sentiment Analysis
        with st.spinner("🤖 Analyzing sentiment..."):
            try:
                raw_predictions = model.predict(twitter_df["text"].tolist())
                cleaned_predictions = validate_and_clean_predictions(raw_predictions)
                
                # Add sentiment analysis results
                twitter_df["sentiment"] = cleaned_predictions
                twitter_df["emoji"] = twitter_df["sentiment"].map({
                    "positive": "😄", "negative": "😠", "neutral": "😐"
                })
                twitter_df["analysis_timestamp"] = datetime.utcnow()
                
                # Calculate engagement score
                twitter_df["engagement_score"] = (
                    twitter_df.get("like_count", 0) + 
                    (twitter_df.get("retweet_count", 0) * 2) + 
                    (twitter_df.get("reply_count", 0) * 1.5) + 
                    (twitter_df.get("quote_count", 0) * 1.5)
                )
                
            except Exception as e:
                st.error(f"❌ Sentiment analysis failed: {e}")
                twitter_df["sentiment"] = "neutral"
                twitter_df["emoji"] = "😐"
                twitter_df["engagement_score"] = 0
        
        # Safe logging
        safe_log_predictions(twitter_df)
        
        # Display Results
        st.success(f"✅ Analyzed {len(twitter_df)} tweets from {data_source}")
        
        # Enhanced Metrics Display
        st.subheader("📊 Twitter Sentiment Analysis Results")
        
        # Calculate sentiment distribution
        sentiment_counts = twitter_df["sentiment"].value_counts()
        total_tweets = len(twitter_df)
        
        positive_count = sentiment_counts.get('positive', 0)
        neutral_count = sentiment_counts.get('neutral', 0)
        negative_count = sentiment_counts.get('negative', 0)
        
        positive_pct = (positive_count / total_tweets) * 100 if total_tweets > 0 else 0
        neutral_pct = (neutral_count / total_tweets) * 100 if total_tweets > 0 else 0
        negative_pct = (negative_count / total_tweets) * 100 if total_tweets > 0 else 0
        
        # Display enhanced metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("📱 Total Tweets", total_tweets, f"Keyword: {keyword}")
        
        with col2:
            st.metric("😄 Positive", positive_count, f"{positive_pct:.1f}%")
        
        with col3:
            st.metric("😐 Neutral", neutral_count, f"{neutral_pct:.1f}%")
        
        with col4:
            st.metric("😠 Negative", negative_count, f"{negative_pct:.1f}%")
        
        with col5:
            avg_engagement = twitter_df["engagement_score"].mean()
            st.metric("📈 Avg Engagement", f"{avg_engagement:.1f}", "Weighted Score")
        
        # Sentiment Distribution Chart
        st.subheader("📈 Sentiment Distribution")
        chart_data = pd.DataFrame({
            'Sentiment': ['Positive', 'Neutral', 'Negative'],
            'Count': [positive_count, neutral_count, negative_count],
            'Percentage': [positive_pct, neutral_pct, negative_pct]
        })
        
        col1, col2 = st.columns(2)
        with col1:
            st.bar_chart(chart_data.set_index('Sentiment')['Count'])
        with col2:
            st.bar_chart(chart_data.set_index('Sentiment')['Percentage'])
        
        # Top Engaging Tweets
        st.subheader("🔥 Top Engaging Tweets")
        top_tweets = twitter_df.nlargest(5, 'engagement_score')
        
        for idx, tweet in top_tweets.iterrows():
            with st.expander(f"{tweet['emoji']} {tweet['text'][:100]}..."):
                st.write(f"**Full Tweet:** {tweet['text']}")
                st.write(f"**Sentiment:** {tweet['sentiment'].title()} {tweet['emoji']}")
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.write(f"❤️ **Likes:** {tweet.get('like_count', 0)}")
                with col2:
                    st.write(f"🔄 **Retweets:** {tweet.get('retweet_count', 0)}")
                with col3:
                    st.write(f"💬 **Replies:** {tweet.get('reply_count', 0)}")
                with col4:
                    st.write(f"📈 **Engagement:** {tweet['engagement_score']:.1f}")
                st.write(f"**Posted:** {tweet['created_at']}")
                if 'username' in tweet:
                    st.write(f"**Author:** @{tweet['username']}")
        
        # Enhanced Download Options
        st.subheader("📥 Download Results")
        
        col1, col2 = st.columns(2)
        with col1:
            csv_data = twitter_df.to_csv(index=False)
            st.download_button(
                "📊 Download Full Analysis CSV",
                csv_data,
                f"twitter_sentiment_{keyword.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                help="Download complete analysis with all metrics"
            )
        
        with col2:
            summary_df = pd.DataFrame({
                'Metric': ['Keyword', 'Total Tweets', 'Positive %', 'Neutral %', 'Negative %', 'Avg Engagement', 'Data Source'],
                'Value': [keyword, total_tweets, f"{positive_pct:.1f}%", f"{neutral_pct:.1f}%", f"{negative_pct:.1f}%", f"{avg_engagement:.1f}", data_source]
            })
            summary_csv = summary_df.to_csv(index=False)
            st.download_button(
                "📋 Download Summary CSV",
                summary_csv,
                f"twitter_summary_{keyword.replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                "text/csv",
                help="Download summary statistics only"
            )

# Footer
st.markdown("---")
st.markdown("*Powered by Twitter API v2 & v1.1 with your credentials*")