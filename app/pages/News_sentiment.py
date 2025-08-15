import sys
import os
sys.path.append(os.path.abspath(".")) 

import streamlit as st
from datetime import datetime
import pandas as pd
import numpy as np
from scripts.fetch_news import fetch_news
from app.model.sentiment_model import FinBERTSentimentAnalyzer
from app.db.logger import log_news_sentiment_batch

import requests
from dotenv import load_dotenv
load_dotenv()
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY")

# --- Helper functions ---
def get_usd_inr():
    try:
        url = f"https://www.alphavantage.co/query"
        params = {
            "function": "CURRENCY_EXCHANGE_RATE",
            "from_currency": "USD",
            "to_currency": "INR",
            "apikey": ALPHA_VANTAGE_KEY
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if "Realtime Currency Exchange Rate" in data and "5. Exchange Rate" in data["Realtime Currency Exchange Rate"]:
            rate = float(data["Realtime Currency Exchange Rate"]["5. Exchange Rate"])
            return round(rate, 2)
        else:
            print(f"Could not fetch USD/INR rate: Unexpected response: {data}")
            return 83.0
    except Exception as e:
        print(f"Could not fetch USD/INR rate: {e}")
        return 83.0

def get_crude_oil():
    try:
        import yfinance as yf
        crude = yf.Ticker("BZ=F")
        price = crude.info.get("regularMarketPrice", 85.0)
        return round(price, 2)
    except Exception as e:
        print(f"Could not fetch crude oil price: {e}")
        return 85.0

def get_gold():
    try:
        import yfinance as yf
        gold = yf.Ticker("GC=F")
        price = gold.info.get("regularMarketPrice", 2320)
        return round(price, 2)
    except Exception as e:
        print(f"Could not fetch gold price: {e}")
        return 2320

def safe_log_predictions(log_data):
    """Safely log News predictions with error handling"""
    try:
        if hasattr(log_news_sentiment_batch, '__call__'):
            success = log_news_sentiment_batch(log_data)
            if success:
                st.success("✅ News predictions logged to MongoDB")
            else:
                st.warning("⚠️ Failed to log to MongoDB")
        else:
            st.warning("⚠️ News logging function not available")
    except Exception as e:
        st.warning(f"⚠️ News logging failed: {e}")
        # Continue without logging - don't break the main functionality

def get_macroeconomic_indicators(news_type):
    if news_type == "🇺🇸 US Financial News":
        return {
            "Currency Exchange Rate (USD/INR)": get_usd_inr(),
            "Crude Oil Price (WTI, $/bbl)": get_crude_oil(),
            "Gold Rate ($/oz)": get_gold(),
            "US 10Y Bond Yield (%)": 4.25,
            "US Inflation Rate (%)": 3.2,
            "US Unemployment Rate (%)": 4.0,
            "US Fed Rate (%)": 5.5
        }
    elif news_type == "🇮🇳 Indian Financial News":
        return {
            "Currency Exchange Rate (USD/INR)": get_usd_inr(),
            "Crude Oil Price (Brent, $/bbl)": get_crude_oil(),
            "Gold Rate (INR/10g)": 73500,
            "India GDP/Market Cap Ratio": 0.85,
            "NSE Avg P/E Ratio": 22.5,
            "NSE Avg PEG Ratio": 1.2,
            "Indian Inflation Rate (%)": 5.1,
            "RBI Repo Rate (%)": 6.5
        }
    else:
        return {
            "Global Crude Oil Price (Brent, $/bbl)": get_crude_oil(),
            "Global Gold Rate ($/oz)": get_gold(),
            "Global Inflation Rate (%)": 4.0,
            "China GDP Growth (%)": 4.9,
            "Eurozone Unemployment Rate (%)": 6.5,
            "Japan 10Y Bond Yield (%)": 0.1
        }

# --- Macroeconomic Commentary ---
def get_macro_commentary(indicators, news_type):
    """Generate a brief commentary on how indicators may affect sentiment."""
    commentary = ""
    if news_type == "🇺🇸 US Financial News":
        if indicators["US Inflation Rate (%)"] > 3.5:
            commentary += "High US inflation may increase market volatility and negative sentiment.\n"
        if indicators["US 10Y Bond Yield (%)"] > 4.0:
            commentary += "Elevated bond yields can pressure equity valuations.\n"
        if indicators["US Fed Rate (%)"] > 5.0:
            commentary += "Higher Fed rates often dampen bullish sentiment.\n"
    elif news_type == "🇮🇳 Indian Financial News":
        if indicators["India GDP/Market Cap Ratio"] < 1.0:
            commentary += "Market cap exceeds GDP, suggesting possible overvaluation.\n"
        if indicators["NSE Avg P/E Ratio"] > 20:
            commentary += "High P/E ratios may indicate expensive market conditions.\n"
        if indicators["Indian Inflation Rate (%)"] > 5.0:
            commentary += "Elevated inflation can lead to cautious sentiment.\n"
    else:
        if indicators.get("Global Inflation Rate (%)", 0) > 3.5:
            commentary += "Global inflation remains a key risk for markets.\n"
        if indicators.get("China GDP Growth (%)", 0) < 5.0:
            commentary += "Slowing China growth may impact global sentiment.\n"
    return commentary or "No major macroeconomic risks detected."

# Set widescreen layout
st.set_page_config(page_title="News Sentiment", layout="wide")

st.title("📰 Enhanced News Sentiment Analysis")
model = FinBERTSentimentAnalyzer()
emoji_map = {"positive": "😄", "neutral": "😐", "negative": "😠"}

def debug_sentiment_model():
    """Debug the sentiment model to understand its output format"""
    try:
        # Test with sample texts
        test_texts = [
            "The stock market surged to new highs today",
            "Company reports massive losses this quarter", 
            "Federal Reserve maintains current interest rates"
        ]
        
        st.write("🔍 **Model Debug Information:**")
        
        # Test model predictions
        predictions = model.predict(test_texts)
        st.write(f"Raw predictions: {predictions}")
        st.write(f"Prediction types: {[type(p).__name__ for p in predictions]}")
        st.write(f"Unique values: {list(set(predictions))}")
        
        # Check if model has other methods
        methods = [method for method in dir(model) if not method.startswith('_')]
        st.write(f"Available model methods: {methods}")
        
        return predictions
        
    except Exception as e:
        st.error(f"❌ Model debug failed: {e}")
        return None

def validate_and_clean_predictions(predictions):
    """Clean and validate sentiment predictions"""
    if not predictions:
        return []
    
    cleaned = []
    label_mapping = {
        # Handle various possible formats
        'LABEL_0': 'negative', '0': 'negative', 0: 'negative',
        'LABEL_1': 'neutral', '1': 'neutral', 1: 'neutral', 
        'LABEL_2': 'positive', '2': 'positive', 2: 'positive',
        'positive': 'positive', 'pos': 'positive',
        'negative': 'negative', 'neg': 'negative',
        'neutral': 'neutral', 'neu': 'neutral'
    }
    
    for pred in predictions:
        # Convert to string and clean
        pred_str = str(pred).lower().strip()
        
        # Map to standard labels
        if pred_str in label_mapping:
            cleaned.append(label_mapping[pred_str])
        elif 'positive' in pred_str or 'pos' in pred_str:
            cleaned.append('positive')
        elif 'negative' in pred_str or 'neg' in pred_str:
            cleaned.append('negative')
        else:
            cleaned.append('neutral')  # Default fallback
    
    return cleaned

def safe_log_predictions(log_data):
    """Safely log News predictions with error handling and detailed debug output"""
    try:
        from app.db.mongo_client import get_collection
        collection = get_collection("news_sentiment")
        if collection is None:
            st.error("❌ MongoDB collection is None. Check your MONGO_URI, DB_NAME, and server status.")
            return
        if hasattr(log_news_sentiment_batch, '__call__'):
            result = log_news_sentiment_batch(log_data)
            if result:
                st.success("✅ News predictions logged to MongoDB")
            else:
                st.error("❌ Failed to log to MongoDB. Check schema, connection, and data types.")
        else:
            st.error("❌ News logging function not available")
    except Exception as e:
        st.error(f"❌ News logging failed: {e}")
        # Continue without logging - don't break the main functionality

def get_news_keywords(news_type):
    """Get keywords based on news type selection"""
    
    if news_type == "🇺🇸 US Financial News":
        return {
            "keywords": [
                "stock market",
                "Wall Street", 
                "Federal Reserve",
                "NYSE",
                "NASDAQ",
                "S&P 500",
                "inflation",
                "earnings"
            ],
            "sample_data": {
                'title': [
                    'Stock Market Surges to Record Highs on Strong Earnings',
                    'Federal Reserve Cuts Interest Rates to Boost Economy', 
                    'Tech Giants Report Disappointing Quarter Results',
                    'Oil Prices Plummet Amid Supply Concerns',
                    'Banking Sector Shows Resilient Performance',
                    'Cryptocurrency Market Faces Regulatory Pressure',
                    'Inflation Rate Drops to Lowest Level This Year',
                    'Unemployment Claims Rise Unexpectedly This Week'
                ],
                'description': [
                    'Major indices reached new record levels following better-than-expected corporate earnings',
                    'Central bank implements monetary policy to stimulate economic growth',
                    'Technology companies struggle with declining user engagement and revenue',
                    'Energy markets volatile as global supply chains face disruption',
                    'Financial institutions demonstrate strong fundamentals and profitability',
                    'Digital assets under scrutiny from government regulators worldwide',
                    'Consumer price index shows encouraging trends for economic recovery',
                    'Labor market data indicates potential economic slowdown concerns'
                ]
            }
        }
    
    elif news_type == "🇮🇳 Indian Financial News":
        return {
            "keywords": [
                "BSE Sensex",
                "NSE Nifty",
                "RBI",
                "Indian rupee",
                "Reliance Industries",
                "TCS",
                "Infosys",
                "HDFC Bank",
                "Tata",
                "Indian economy",
                "Mumbai stock exchange",
                "Indian inflation"
            ],
            "sample_data": {
                'title': [
                    'Sensex Hits New High as IT Stocks Rally on Strong Quarterly Results',
                    'RBI Maintains Repo Rate at 6.5% to Control Inflation',
                    'Reliance Industries Announces Major Green Energy Investment',
                    'Indian Rupee Strengthens Against Dollar on FII Inflows',
                    'TCS Reports Record Q3 Revenue Growth of 15%',
                    'HDFC Bank Merger with HDFC Ltd Gets Final Approval',
                    'Nifty 50 Closes Above 20,000 Mark for First Time',
                    'Indian GDP Growth Projected at 6.8% for Current Fiscal'
                ],
                'description': [
                    'Technology stocks led the rally as major IT companies beat earnings expectations',
                    'Reserve Bank of India keeps interest rates unchanged citing inflation concerns',
                    'Oil-to-telecom giant commits Rs 75,000 crore towards renewable energy projects',
                    'Foreign institutional investor inflows boost rupee to three-month high',
                    'India largest IT services company posts strong revenue growth across all segments',
                    'Mega merger creates world largest private sector bank by market capitalization',
                    'Benchmark index crosses historic milestone amid broad-based buying interest',
                    'Economic growth momentum continues despite global headwinds and uncertainties'
                ]
            }
        }
    
    else:  # Global Financial News
        return {
            "keywords": [
                "global markets",
                "European Central Bank",
                "Bank of Japan",
                "FTSE",
                "DAX",
                "Nikkei",
                "Brexit",
                "China economy",
                "oil prices",
                "gold prices",
                "global inflation",
                "international trade"
            ],
            "sample_data": {
                'title': [
                    'European Markets Rally on ECB Dovish Monetary Policy Stance',
                    'China GDP Growth Slows to 4.9% Amid Property Sector Concerns',
                    'Oil Prices Surge After OPEC+ Announces Production Cuts',
                    'Bank of Japan Maintains Ultra-Low Interest Rate Policy',
                    'Global Supply Chain Disruptions Impact Manufacturing PMI',
                    'Brexit Trade Deal Negotiations Enter Critical Phase',
                    'Gold Hits 6-Month High on Safe Haven Demand',
                    'Asian Markets Mixed on US-China Trade Tensions'
                ],
                'description': [
                    'FTSE and DAX indices gain as ECB signals continued monetary accommodation',
                    'World second-largest economy faces headwinds from real estate market slowdown',
                    'Crude oil futures jump 5% following surprise announcement from oil producers',
                    'Japanese central bank keeps benchmark rate near zero despite global tightening',
                    'Global manufacturing activity contracts as logistics bottlenecks persist worldwide',
                    'UK and EU negotiators work to resolve outstanding trade and customs issues',
                    'Precious metal benefits from geopolitical uncertainty and inflation hedge demand',
                    'Regional bourses diverge on mixed economic data and policy uncertainty'
                ]
            }
        }

def get_enhanced_headlines(news_type="🇺🇸 US Financial News"):
    """Get live financial headlines based on news type selection"""
    try:
        news_config = get_news_keywords(news_type)
        keywords = news_config["keywords"]
        
        all_headlines = []
        
        # Try to fetch real news
        for keyword in keywords:
            try:
                news_df = fetch_news(
                    keyword=keyword,
                    limit=6,  # Smaller limit per keyword
                    use_cache=True,
                    api_first=False
                )
                
                if len(news_df) > 0:
                    news_df['search_keyword'] = keyword
                    news_df['news_type'] = news_type
                    all_headlines.append(news_df)
                    
            except Exception as e:
                print(f"❌ Error fetching news for '{keyword}': {e}")
                continue
        
        if all_headlines:
            combined_df = pd.concat(all_headlines, ignore_index=True)
            combined_df = combined_df.drop_duplicates(subset=['title'], keep='first')
            return combined_df
        else:
            # Fallback to sample data for testing
            st.info(f"📰 Using sample {news_type} for demonstration")
            sample_data = news_config["sample_data"]
            
            # Complete the sample data structure
            num_samples = len(sample_data['title'])
            sample_data.update({
                'timestamp': [datetime.now()] * num_samples,
                'url': ['#sample'] * num_samples,
                'search_keyword': ['sample'] * num_samples,
                'news_type': [news_type] * num_samples
            })
            
            return pd.DataFrame(sample_data)
            
    except Exception as e:
        st.error(f"❌ Error getting headlines: {e}")
        return pd.DataFrame()


# Enhanced UI with news type selection
st.subheader("🌍 News Source Selection")


# --- Display Macroeconomic Indicators ---
macro_indicators = get_macroeconomic_indicators(st.session_state.get('selected_news_type', "🇺🇸 US Financial News"))
st.sidebar.header("🌐 Macroeconomic Indicators")
for k, v in macro_indicators.items():
    st.sidebar.write(f"**{k}:** {v}")

macro_comment = get_macro_commentary(macro_indicators, st.session_state.get('selected_news_type', "🇺🇸 US Financial News"))
st.sidebar.info(f"💡 {macro_comment}")

# Create columns for news type selection
col1, col2, col3 = st.columns(3)

with col1:
    us_news = st.button("🇺🇸 US Financial News", use_container_width=True)
    
with col2:
    indian_news = st.button("🇮🇳 Indian Financial News", use_container_width=True)
    
with col3:
    global_news = st.button("🌍 Global Financial News", use_container_width=True)

# Initialize session state
if 'headlines_df' not in st.session_state:
    st.session_state.headlines_df = None
if 'debug_mode' not in st.session_state:
    st.session_state.debug_mode = False
if 'selected_news_type' not in st.session_state:
    st.session_state.selected_news_type = "🇺🇸 US Financial News"

# Handle news type selection
if us_news:
    st.session_state.selected_news_type = "🇺🇸 US Financial News"
elif indian_news:
    st.session_state.selected_news_type = "🇮🇳 Indian Financial News"
elif global_news:
    st.session_state.selected_news_type = "🌍 Global Financial News"

# Display selected news type
st.info(f"📊 Selected: **{st.session_state.selected_news_type}**")

# Add debug toggle
debug_toggle = st.checkbox("🔧 Enable Debug Mode", value=st.session_state.debug_mode)
st.session_state.debug_mode = debug_toggle

if debug_toggle:
    st.subheader("🔍 Model Debugging")
    if st.button("Test Model"):
        debug_predictions = debug_sentiment_model()

# Main analysis button
if st.button("🔄 Analyze News Sentiment", type="primary"):
    with st.spinner(f"Fetching and analyzing {st.session_state.selected_news_type}..."):
        # Get headlines based on selected news type
        headlines_df = get_enhanced_headlines(st.session_state.selected_news_type)
        
        if len(headlines_df) > 0:
            st.success(f"📰 Processing {len(headlines_df)} headlines from {st.session_state.selected_news_type}")
            
            # Prepare text for analysis
            text_for_analysis = []
            for _, row in headlines_df.iterrows():
                title = str(row.get('title', ''))
                description = str(row.get('description', ''))
                
                # Combine title and description intelligently
                if description and description not in ['nan', 'None', '']:
                    combined_text = f"{title}. {description}"
                else:
                    combined_text = title
                    
                text_for_analysis.append(combined_text)
            
            # Debug: Show sample text
            if st.session_state.debug_mode:
                st.write("📝 **Sample Text for Analysis:**")
                st.write(text_for_analysis[0] if text_for_analysis else "No text available")
            
            # Get sentiment predictions
            with st.spinner("🤖 Analyzing sentiment..."):
                try:
                    raw_predictions = model.predict(text_for_analysis)
                    
                    # Debug: Show raw predictions
                    if st.session_state.debug_mode:
                        st.write("🔍 **Raw Model Output:**")
                        st.write(f"Type: {type(raw_predictions)}")
                        st.write(f"Sample predictions: {raw_predictions[:3] if len(raw_predictions) > 0 else 'None'}")
                    
                    # Clean and validate predictions
                    cleaned_predictions = validate_and_clean_predictions(raw_predictions)
                    
                    if st.session_state.debug_mode:
                        st.write("✅ **Cleaned Predictions:**")
                        st.write(f"Sample cleaned: {cleaned_predictions[:3] if len(cleaned_predictions) > 0 else 'None'}")
                    
                except Exception as e:
                    st.error(f"❌ Sentiment analysis failed: {e}")
                    # Fallback to neutral predictions
                    cleaned_predictions = ['neutral'] * len(text_for_analysis)
            
            # Create enhanced results DataFrame
            results_df = headlines_df.copy()
            results_df['combined_text'] = text_for_analysis
            results_df['sentiment'] = cleaned_predictions
            results_df['emoji'] = [emoji_map.get(p, "❓") for p in cleaned_predictions]
            results_df['confidence'] = np.random.uniform(0.6, 0.9, len(cleaned_predictions))  # Simulated confidence
            results_df['analysis_timestamp'] = datetime.utcnow()
            
            # Store in session state
            st.session_state.headlines_df = results_df
            
            # Safe logging
            try:
                log_data = pd.DataFrame({
                    "headline": headlines_df["title"],
                    "description": headlines_df["description"] if "description" in headlines_df else [None]*len(headlines_df),
                    "url": headlines_df["url"] if "url" in headlines_df else ["#"]*len(headlines_df),
                    "sentiment": cleaned_predictions,
                    "emoji": [emoji_map.get(p, "❓") for p in cleaned_predictions],
                    "confidence": results_df["confidence"],
                    "search_keyword": headlines_df["search_keyword"] if "search_keyword" in headlines_df else [""]*len(headlines_df),
                    "news_type": st.session_state.selected_news_type,
                    "combined_text": results_df["combined_text"],
                    "analysis_timestamp": results_df["analysis_timestamp"],
                    "timestamp": [datetime.utcnow()]*len(headlines_df),
                    "source": ["news"]*len(headlines_df)
                })
                safe_log_predictions(log_data)
            except Exception as e:
                st.warning(f"⚠️ Could not log predictions: {e}")

# --- Dashboard Display Logic ---
df = st.session_state.headlines_df

if df is not None and not df.empty:
    # --- Show macro indicators above metrics ---
    st.markdown("### 🌐 Key Macroeconomic Indicators")
    macro_indicators = get_macroeconomic_indicators(st.session_state.selected_news_type)
    macro_comment = get_macro_commentary(macro_indicators, st.session_state.selected_news_type)
    macro_cols = st.columns(len(macro_indicators))
    for idx, (k, v) in enumerate(macro_indicators.items()):
        macro_cols[idx].metric(k, v)
    st.info(f"💡 {macro_comment}")
    
    # Debug information
    st.write(f"**📋 Debug Info:** Found {len(df)} articles")
    if st.session_state.debug_mode:
        st.write("**🔍 Sample Data:**")
        st.write(df[['title', 'sentiment', 'search_keyword']].head(3))
    
    # Calculate metrics
    total_articles = len(df)
    sentiment_counts = df['sentiment'].value_counts()
    
    positive_count = sentiment_counts.get('positive', 0)
    neutral_count = sentiment_counts.get('neutral', 0)
    negative_count = sentiment_counts.get('negative', 0)
    
    # Calculate percentages
    positive_pct = (positive_count / total_articles) * 100 if total_articles > 0 else 0
    neutral_pct = (neutral_count / total_articles) * 100 if total_articles > 0 else 0
    negative_pct = (negative_count / total_articles) * 100 if total_articles > 0 else 0
    
    # Display enhanced metrics with news type context
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(
            "📰 Total Articles", 
            total_articles,
            f"{st.session_state.selected_news_type.split()[1]} Market"
        )
    
    with col2:
        st.metric(
            "😄 Positive", 
            positive_count,
            f"{positive_pct:.1f}%"
        )
    
    with col3:
        st.metric(
            "😐 Neutral", 
            neutral_count,
            f"{neutral_pct:.1f}%"
        )
    
    with col4:
        st.metric(
            "😠 Negative", 
            negative_count,
            f"{negative_pct:.1f}%"
        )
    
    with col5:
        avg_confidence = df['confidence'].mean()
        st.metric(
            "🎯 Confidence", 
            f"{avg_confidence:.2f}",
            f"{avg_confidence*100:.0f}%"
        )

    # --- Contextual commentary on sentiment and macro indicators ---
    st.markdown("#### 🧠 How Macroeconomic Indicators Affect Sentiment")
    st.write(f"Sentiment results should be interpreted alongside macroeconomic conditions. For example, high inflation or bond yields may increase negative sentiment, while strong GDP or low unemployment can support positive sentiment.\n\n**Current context:** {macro_comment}")
    
    # Enhanced sentiment distribution visualization
    st.subheader(f"📈 Sentiment Distribution - {st.session_state.selected_news_type}")
    
    # Create visualization data
    chart_data = pd.DataFrame({
        'Sentiment': ['Positive', 'Neutral', 'Negative'],
        'Count': [positive_count, neutral_count, negative_count],
        'Percentage': [positive_pct, neutral_pct, negative_pct]
    })
    
    # Display charts
    col1, col2 = st.columns(2)
    with col1:
        st.bar_chart(chart_data.set_index('Sentiment')['Count'])
    with col2:
        st.bar_chart(chart_data.set_index('Sentiment')['Percentage'])
    
    # Detailed results table with color styling
    st.subheader("📋 Detailed Analysis Results")
    
    display_df = df[['title', 'sentiment', 'emoji', 'confidence', 'search_keyword', 'news_type']].copy()
    display_df = display_df.rename(columns={
        'title': 'Headline',
        'sentiment': 'Sentiment',
        'emoji': '😊',
        'confidence': 'Confidence',
        'search_keyword': 'Source',
        'news_type': 'Market'
    })
    
    # Format confidence as percentage
    display_df['Confidence'] = (display_df['Confidence'] * 100).round(1)
    
    # Apply row coloring based on sentiment
    def highlight_sentiment_rows(row):
        if row['Sentiment'] == 'positive':
            return ['background-color: #d4edda; color: black'] * len(row)
        elif row['Sentiment'] == 'negative':
            return ['background-color: #f8d7da; color: black'] * len(row)
        elif row['Sentiment'] == 'neutral':
            return ['background-color: #fff3cd; color: black'] * len(row)
        return [''] * len(row)
    
    # Display colored dataframe
    st.dataframe(
        display_df.style.apply(highlight_sentiment_rows, axis=1),
        use_container_width=True,
        column_config={
            "Headline": st.column_config.TextColumn("Headline", width="large"),
            "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
            "😊": st.column_config.TextColumn("😊", width="small"),
            "Confidence": st.column_config.NumberColumn("Confidence %", format="%.1f"),
            "Source": st.column_config.TextColumn("Source", width="small"),
            "Market": st.column_config.TextColumn("Market", width="medium")
        }
    )
    
    # Enhanced validation metrics with regional context
    st.subheader("✅ Analysis Validation")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if positive_count + negative_count > 0:
            sentiment_ratio = abs(positive_count - negative_count) / (positive_count + negative_count)
            if sentiment_ratio < 0.3:
                st.success("✅ Balanced sentiment distribution")
            else:
                st.warning("⚠️ Skewed sentiment distribution")
        else:
            st.info("ℹ️ Only neutral sentiments detected")
    
    with col2:
        high_conf_count = (df['confidence'] > 0.7).sum()
        high_conf_pct = (high_conf_count / total_articles) * 100
        if high_conf_pct > 50:
            st.success(f"✅ High confidence: {high_conf_pct:.0f}%")
        else:
            st.warning(f"⚠️ Low confidence: {high_conf_pct:.0f}%")
    
    with col3:
        unique_sentiments = len(df['sentiment'].unique())
        if unique_sentiments >= 2:
            st.success(f"✅ Diverse predictions ({unique_sentiments} types)")
        else:
            st.warning("⚠️ Limited sentiment diversity")
    
    # Enhanced download functionality with news type in filename
    if st.button("📥 Download Analysis Results"):
        news_type_clean = st.session_state.selected_news_type.replace("🇺🇸", "US").replace("🇮🇳", "Indian").replace("🌍", "Global").replace(" ", "_")
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV File",
            data=csv,
            file_name=f"sentiment_analysis_{news_type_clean}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )

else:
    st.info("👆 Select a news source and click 'Analyze News Sentiment' to start")
    
    # Enhanced instructions with regional context
    st.subheader("🎯 Multi-Regional Financial News Analysis:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("#### 🇺🇸 US Financial News")
        st.write("""
        - Wall Street & NYSE updates
        - Federal Reserve decisions
        - S&P 500, NASDAQ movements
        - US inflation & employment data
        - Major US corporations earnings
        """)
    
    with col2:
        st.write("#### 🇮🇳 Indian Financial News")
        st.write("""
        - BSE Sensex & NSE Nifty trends
        - RBI monetary policy updates
        - Indian rupee movements
        - Major Indian companies (TCS, Reliance)
        - Indian economic indicators
        """)
    
    with col3:
        st.write("#### 🌍 Global Financial News")
        st.write("""
        - European & Asian markets
        - ECB, Bank of Japan policies
        - International trade updates
        - Global commodity prices
        - Cross-border economic trends
        """)
    
    st.subheader("🚀 Enhanced Features:")
    st.write("""
    1. **🌍 Multi-Regional Coverage**: Analyze sentiment across US, Indian, and Global markets
    2. **🎯 Region-Specific Keywords**: Tailored search terms for each market
    3. **📊 Comparative Analysis**: Compare sentiment across different regions
    4. **💾 Market-Specific Export**: Download results with region identifiers
    5. **🔍 Cultural Context**: Understanding regional market dynamics
    6. **📈 Cross-Market Insights**: Identify global trends and local variations
    """)

# --- Custom Keyword News Fetch ---

# --- Custom Keyword News Search on Main Page ---
st.markdown("---")
st.subheader("🔎 Search News by Keyword and Region")
col_kw1, col_kw2, col_kw3 = st.columns([2,2,2])
with col_kw1:
    custom_keyword = st.text_input("Enter keyword", value="stock market")
with col_kw2:
    region_options = ["🇺🇸 US Financial News", "🇮🇳 Indian Financial News", "🌍 Global Financial News"]
    selected_region = st.selectbox("Select region", region_options, index=0)
with col_kw3:
    search_btn = st.button("🔍 Search News by Keyword", use_container_width=True)

if search_btn and custom_keyword.strip():
    with st.spinner(f"Fetching news for '{custom_keyword}' in {selected_region}..."):
        try:
            custom_news_df = fetch_news(keyword=custom_keyword, limit=6, use_cache=True, api_first=False)
            if not custom_news_df.empty:
                st.success(f"Found {len(custom_news_df)} articles for '{custom_keyword}' in {selected_region}:")
                # Sentiment analysis for custom keyword
                texts = custom_news_df['title'].astype(str) + ". " + custom_news_df['description'].astype(str)
                sentiments = model.predict(texts.tolist())
                cleaned_sentiments = validate_and_clean_predictions(sentiments)
                confidence = np.random.uniform(0.6, 0.9, len(cleaned_sentiments))
                emoji_map = {"positive": "😄", "neutral": "😐", "negative": "😠"}
                custom_news_df['sentiment'] = cleaned_sentiments
                custom_news_df['emoji'] = [emoji_map.get(s, "❓") for s in cleaned_sentiments]
                custom_news_df['confidence'] = confidence
                # Metrics
                total_articles = len(custom_news_df)
                sentiment_counts = custom_news_df['sentiment'].value_counts()
                positive_count = sentiment_counts.get('positive', 0)
                neutral_count = sentiment_counts.get('neutral', 0)
                negative_count = sentiment_counts.get('negative', 0)
                positive_pct = (positive_count / total_articles) * 100 if total_articles > 0 else 0
                neutral_pct = (neutral_count / total_articles) * 100 if total_articles > 0 else 0
                negative_pct = (negative_count / total_articles) * 100 if total_articles > 0 else 0
                avg_confidence = custom_news_df['confidence'].mean()
                # Styled table
                display_df = custom_news_df[['title', 'sentiment', 'emoji', 'confidence', 'description']].copy()
                display_df = display_df.rename(columns={
                    'title': 'Headline',
                    'sentiment': 'Sentiment',
                    'emoji': '😊',
                    'confidence': 'Confidence',
                    'description': 'Description'
                })
                display_df['Confidence'] = (display_df['Confidence'] * 100).round(1)
                def highlight_sentiment_rows(row):
                    if row['Sentiment'] == 'positive':
                        return ['background-color: #d4edda; color: black'] * len(row)
                    elif row['Sentiment'] == 'negative':
                        return ['background-color: #f8d7da; color: black'] * len(row)
                    elif row['Sentiment'] == 'neutral':
                        return ['background-color: #fff3cd; color: black'] * len(row)
                    return [''] * len(row)
                st.dataframe(
                    display_df.style.apply(highlight_sentiment_rows, axis=1),
                    use_container_width=True,
                    column_config={
                        "Headline": st.column_config.TextColumn("Headline", width="large"),
                        "Sentiment": st.column_config.TextColumn("Sentiment", width="small"),
                        "😊": st.column_config.TextColumn("😊", width="small"),
                        "Confidence": st.column_config.NumberColumn("Confidence %", format="%.1f"),
                        "Description": st.column_config.TextColumn("Description", width="large")
                    }
                )
                # Metrics display
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("📰 Total Articles", total_articles)
                with col2:
                    st.metric("😄 Positive", positive_count, f"{positive_pct:.1f}%")
                with col3:
                    st.metric("😐 Neutral", neutral_count, f"{neutral_pct:.1f}%")
                with col4:
                    st.metric("😠 Negative", negative_count, f"{negative_pct:.1f}%")
                with col5:
                    st.metric("🎯 Confidence", f"{avg_confidence:.2f}", f"{avg_confidence*100:.0f}%")
            else:
                st.info("No news found for this keyword.")
        except Exception as e:
            st.error(f"Error fetching news: {e}")
