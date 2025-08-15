import sys
import os
sys.path.append(os.path.abspath(".")) 

import streamlit as st
import pandas as pd
from datetime import datetime
from streamlit_autorefresh import st_autorefresh
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.fetch_twitter import fetch_tweets
from app.db.logger import log_predictions_batch
from app.model.sentiment_model import FinBERTSentimentAnalyzer

# Wide layout
st.set_page_config(page_title="Enhanced Twitter Sentiment", layout="wide")

# Auto refresh every 10 minutes
st_autorefresh(interval=600000, key="refresh")

# Model initialization
@st.cache_resource
def load_sentiment_model():
    return FinBERTSentimentAnalyzer()

model = load_sentiment_model()

# Helper functions
def color_sentiment(val):
    val = val.lower()
    return {
        "positive": "background-color: #d4edda; color: black",
        "negative": "background-color: #f8d7da; color: black", 
        "neutral": "background-color: #fff3cd; color: black"
    }.get(val, "")

def create_sentiment_gauge(sentiment_scores):
    """Create a gauge chart for sentiment scoring"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = sentiment_scores.get('net_sentiment', 0),
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Net Sentiment Score"},
        gauge = {
            'axis': {'range': [-100, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [-100, -50], 'color': "lightgray"},
                {'range': [-50, 50], 'color': "gray"},
                {'range': [50, 100], 'color': "lightgreen"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 0
            }
        }
    ))
    fig.update_layout(height=400)
    return fig

def create_confidence_chart(predictions):
    """Create confidence distribution chart"""
    if not predictions:
        return None
    
    confidence_data = [pred.get('confidence', 50) for pred in predictions if isinstance(pred, dict)]
    if not confidence_data:
        return None
    
    fig = px.histogram(
        x=confidence_data, 
        bins=20,
        title="Confidence Score Distribution",
        labels={'x': 'Confidence Score (%)', 'y': 'Count'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.update_layout(height=400)
    return fig

def create_sentiment_pie_chart(analysis):
    """Create pie chart for sentiment distribution"""
    if 'sentiment_distribution' not in analysis:
        return None
    
    labels = []
    values = []
    colors = []
    
    color_map = {'Positive': '#2E8B57', 'Negative': '#DC143C', 'Neutral': '#DAA520'}
    
    for sentiment, data in analysis['sentiment_distribution'].items():
        labels.append(f"{sentiment}<br>({data['count']} tweets)")
        values.append(data['percentage'])
        colors.append(color_map.get(sentiment, '#808080'))
    
    fig = go.Figure(data=[go.Pie(
        labels=labels, 
        values=values,
        marker_colors=colors,
        hole=0.3,
        textinfo='label+percent',
        textposition='auto'
    )])
    
    fig.update_layout(
        title="Sentiment Distribution",
        height=400,
        showlegend=True
    )
    return fig

st.title("🐤 Enhanced Twitter Sentiment Analysis")

# Add enhanced status indicator and info
col1, col2, col3 = st.columns([2, 1, 1])
with col1:
    st.markdown("**Advanced sentiment analysis with confidence scoring and market insights**")
with col2:
    # Cache status
    cache_files = [f for f in os.listdir("cache") if f.startswith("twitter_")] if os.path.exists("cache") else []
    if len(cache_files) > 0:
        st.success("✅ Cache Ready")
    else:
        st.warning("⚠️ No Cache")
with col3:
    # Model status
    try:
        test_result = model.predict("test")
        st.success("✅ Model Ready")
    except:
        st.error("❌ Model Error")

# Enhanced information section
with st.expander("📊 About Enhanced Sentiment Analysis", expanded=False):
    st.markdown("""
    **🎯 Features:**
    - **Confidence Scoring**: Each prediction includes confidence percentages
    - **Market Impact Analysis**: Price impact predictions for trading decisions
    - **Volatility Forecasting**: Expected market volatility based on sentiment
    - **Trading Signals**: Actionable buy/sell/hold recommendations
    - **Risk Assessment**: Risk level evaluation for investment decisions
    
    **📈 Market Metrics:**
    - **Net Sentiment Score**: Overall sentiment (-100 to +100)
    - **Price Impact Score**: Predicted price movement strength
    - **Trading Signal**: BUY/SELL/HOLD recommendations
    - **Volatility Score**: Expected market volatility
    
    **💡 Sample Keywords**: AAPL, TSLA, NVDA, GOOGL, MSFT, "stock market", "crypto"
    """)

# Main analysis form
with st.form("enhanced_twitter_form"):
    col1, col2 = st.columns([3, 1])
    with col1:
        keyword = st.text_input("🔍 Stock Symbol or Keyword", "AAPL", help="Enter stock symbol or financial keyword")
    with col2:
        tweet_limit = st.slider("📊 Number of Tweets", 10, 100, 30)
    
    col1, col2 = st.columns(2)
    with col1:
        basic_analysis = st.form_submit_button("📊 Basic Analysis", use_container_width=True)
    with col2:
        advanced_analysis = st.form_submit_button("🚀 Advanced Analysis", use_container_width=True)

# Handle form submissions
if basic_analysis or advanced_analysis:
    with st.spinner("🔄 Fetching and analyzing tweets..."):
        # Different fetching strategy for advanced vs basic analysis
        if advanced_analysis:
            # Advanced Analysis: Try API first, fallback to cache
            st.info("🌐 Advanced Analysis: Attempting to fetch fresh data from Twitter API...")
            # Use api_first=True to force API attempt first
            twitter_df = fetch_tweets(keyword=keyword, limit=tweet_limit, use_cache=True, api_first=True)
            
            # Display appropriate message based on data source
            if len(twitter_df) > 0:
                data_source = getattr(twitter_df, 'attrs', {}).get('data_source', 'unknown')
                if data_source == 'api':
                    st.success(f"✅ Retrieved {len(twitter_df)} fresh tweets from Twitter API")
                elif data_source == 'cache':
                    st.warning(f"⚠️ API rate limited. Using {len(twitter_df)} cached tweets")
                else:
                    st.info(f"📊 Retrieved {len(twitter_df)} tweets")
            else:
                st.error("❌ No data available from API or cache")
        else:
            # Basic Analysis: Use cache-first approach for faster response
            st.info("📊 Basic Analysis: Using cached data for faster response...")
            twitter_df = fetch_tweets(keyword=keyword, limit=tweet_limit, use_cache=True, api_first=False)
            
            if len(twitter_df) > 0:
                data_source = getattr(twitter_df, 'attrs', {}).get('data_source', 'unknown')
                if data_source == 'cache':
                    st.success(f"✅ Using {len(twitter_df)} cached tweets")
                elif data_source == 'api':
                    st.success(f"✅ Retrieved {len(twitter_df)} fresh tweets")
                else:
                    st.info(f"📊 Retrieved {len(twitter_df)} tweets")
    
    if len(twitter_df) == 0:
        st.warning("⚠️ No tweets found. This could be due to:")
        st.write("- Rate limit exceeded (try again in 15 minutes)")
        st.write("- Connection issues")
        st.write("- No recent tweets matching your keyword")
        st.write("- Try a different keyword or check back later")
    else:
        # Perform sentiment analysis
        with st.spinner("🧠 Analyzing sentiment..."):
            if advanced_analysis:
                # Advanced analysis with confidence scores
                detailed_predictions = model.predict_with_confidence(twitter_df["text"])
                
                if isinstance(detailed_predictions, list):
                    # Extract sentiments and add to dataframe
                    twitter_df["sentiment"] = [pred.get('sentiment', 'Neutral') for pred in detailed_predictions]
                    twitter_df["confidence"] = [pred.get('confidence_percentage', 50.0) for pred in detailed_predictions]
                    
                    # Perform market analysis
                    market_analysis = model.analyze_market_sentiment(twitter_df["text"], keyword)
                else:
                    # Fallback to basic
                    twitter_df["sentiment"] = model.predict(twitter_df["text"])
                    twitter_df["confidence"] = 75.0  # Default confidence
                    market_analysis = None
            else:
                # Basic analysis
                twitter_df["sentiment"] = model.predict(twitter_df["text"])
                twitter_df["confidence"] = 75.0  # Default confidence
                market_analysis = None
        
        # Add metadata
        twitter_df["source"] = "Twitter"
        twitter_df["timestamp"] = datetime.utcnow()
        twitter_df["symbol"] = keyword
        
        # Log predictions
        try:
            log_predictions_batch(twitter_df)
        except Exception as e:
            st.warning(f"Could not log to database: {e}")
        
        # Update session state
        if 'combined_sentiment' not in st.session_state:
            st.session_state.combined_sentiment = pd.DataFrame()
        st.session_state.combined_sentiment = pd.concat([st.session_state.combined_sentiment, twitter_df], ignore_index=True)
        
        # Display results
        st.success(f"✅ Analyzed {len(twitter_df)} tweets for '{keyword}'")
        
        # Main results display
        if advanced_analysis and market_analysis and 'error' not in market_analysis:
            # Advanced Analysis Display
            st.markdown("## 🚀 Advanced Market Analysis")
            
            # Key metrics row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                net_sentiment = market_analysis.get('market_scores', {}).get('net_sentiment', 0)
                st.metric(
                    "Net Sentiment", 
                    f"{net_sentiment:+.1f}",
                    help="Overall sentiment score (-100 to +100)"
                )
            
            with col2:
                price_impact = market_analysis.get('market_scores', {}).get('price_impact_score', 0)
                st.metric(
                    "Price Impact", 
                    f"{price_impact:+.1f}",
                    help="Predicted price movement strength"
                )
            
            with col3:
                volatility = market_analysis.get('market_scores', {}).get('volatility_score', 0)
                st.metric(
                    "Volatility Score", 
                    f"{volatility:.1f}",
                    help="Expected market volatility"
                )
            
            with col4:
                avg_confidence = twitter_df["confidence"].mean()
                st.metric(
                    "Avg Confidence", 
                    f"{avg_confidence:.1f}%",
                    help="Average prediction confidence"
                )
            
            # Charts row
            col1, col2 = st.columns(2)
            
            with col1:
                # Sentiment gauge
                gauge_fig = create_sentiment_gauge(market_analysis.get('market_scores', {}))
                st.plotly_chart(gauge_fig, use_container_width=True)
            
            with col2:
                # Sentiment distribution pie chart
                pie_fig = create_sentiment_pie_chart(market_analysis)
                if pie_fig:
                    st.plotly_chart(pie_fig, use_container_width=True)
            
            # Trading insights
            st.markdown("### 📈 Trading Insights")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**🎯 Predictions:**")
                predictions = market_analysis.get('predictions', {})
                st.write(f"**Price Direction:** {predictions.get('price_direction', 'Unknown')}")
                st.write(f"**Volatility:** {predictions.get('volatility_expectation', 'Unknown')}")
                st.write(f"**Trading Signal:** {predictions.get('trading_signal', 'Unknown')}")
            
            with col2:
                st.markdown("**💡 Key Insights:**")
                insights = market_analysis.get('insights', [])
                for insight in insights[:3]:  # Limit to top 3 insights
                    st.write(f"• {insight}")
            
            # Detailed report in expander
            with st.expander("📋 Detailed Analysis Report", expanded=False):
                try:
                    report = model.create_sentiment_report(twitter_df["text"], keyword)
                    st.text(report)
                except Exception as e:
                    st.error(f"Could not generate report: {e}")
        
        else:
            # Basic Analysis Display
            st.markdown("## 📊 Basic Sentiment Analysis")
            
            # Simple metrics
            sentiment_counts = twitter_df['sentiment'].value_counts()
            col1, col2, col3 = st.columns(3)
            
            with col1:
                positive_pct = (sentiment_counts.get('Positive', 0) / len(twitter_df)) * 100
                st.metric("Positive", f"{positive_pct:.1f}%")
            
            with col2:
                negative_pct = (sentiment_counts.get('Negative', 0) / len(twitter_df)) * 100
                st.metric("Negative", f"{negative_pct:.1f}%")
            
            with col3:
                neutral_pct = (sentiment_counts.get('Neutral', 0) / len(twitter_df)) * 100
                st.metric("Neutral", f"{neutral_pct:.1f}%")
        
        # Data table
        st.markdown("### 📝 Tweet Analysis Results")
        
        # Prepare display columns
        display_columns = ["timestamp", "text", "sentiment"]
        if "confidence" in twitter_df.columns:
            display_columns.append("confidence")
        
        # Style the dataframe
        styled_df = twitter_df[display_columns].style.applymap(
            color_sentiment, 
            subset=["sentiment"]
        )
        
        if "confidence" in twitter_df.columns:
            # Add confidence formatting
            styled_df = styled_df.format({"confidence": "{:.1f}%"})
        
        st.dataframe(styled_df, use_container_width=True, height=400)
        
        # Download data option
        csv = twitter_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Analysis Results",
            data=csv,
            file_name=f"sentiment_analysis_{keyword}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv"
        )

# Sidebar with additional tools
with st.sidebar:
    st.markdown("### 🛠️ Analysis Tools")
    
    if st.button("🧹 Clear Cache"):
        if os.path.exists("cache"):
            import shutil
            shutil.rmtree("cache")
            os.makedirs("cache")
            st.success("Cache cleared!")
        else:
            st.info("No cache to clear")
    
    st.markdown("### 📊 Model Info")
    st.info("""
    **Model**: Enhanced FinBERT
    **Features**: 
    - Confidence scoring
    - Market impact analysis
    - Trading signals
    - Risk assessment
    """)
    
    if 'combined_sentiment' in st.session_state and len(st.session_state.combined_sentiment) > 0:
        st.markdown("### 📈 Session Stats")
        session_df = st.session_state.combined_sentiment
        st.write(f"Total tweets analyzed: {len(session_df)}")
        if 'symbol' in session_df.columns:
            symbols = session_df['symbol'].value_counts()
            st.write("Top symbols:")
            for symbol, count in symbols.head(3).items():
                st.write(f"• {symbol}: {count}")
