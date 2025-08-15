import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from app.db.mongo_client import get_collection, get_database, list_collections
from app.db.logger import get_collection_stats

# Set page config
st.set_page_config(page_title="📊 MongoDB Dashboard", layout="wide")

st.title("📊 MongoDB Analytics Dashboard")
st.markdown("View and analyze data from all MongoDB collections")

# Check MongoDB connection
@st.cache_data(ttl=60)
def get_mongodb_status():
    """Check MongoDB connection and get basic stats"""
    try:
        db = get_database()
        if db is None:
            return {"connected": False, "error": "No database connection"}
        
        # Test connection
        db.command('ping')
        collections = list_collections()
        stats = get_collection_stats()
        
        return {
            "connected": True,
            "collections": collections,
            "stats": stats
        }
    except Exception as e:
        return {"connected": False, "error": str(e)}

# Get MongoDB status
mongo_status = get_mongodb_status()

if not mongo_status["connected"]:
    st.error(f"❌ MongoDB Connection Failed: {mongo_status.get('error', 'Unknown error')}")
    st.info("💡 Please check your MongoDB configuration in .env file")
    st.stop()

st.success("✅ Connected to MongoDB")

# Display collection statistics
st.subheader("📈 Collection Overview")

if mongo_status["stats"]:
    # Create metrics columns
    cols = st.columns(len(mongo_status["stats"]))
    
    for i, (collection_name, stats) in enumerate(mongo_status["stats"].items()):
        with cols[i]:
            count = stats.get("count", 0)
            latest = stats.get("latest")
            
            st.metric(
                label=f"📦 {collection_name.replace('_', ' ').title()}",
                value=f"{count:,} records",
                delta=f"Latest: {latest.strftime('%m/%d %H:%M') if latest else 'None'}"
            )

# Collection selector
st.subheader("🔍 Collection Analysis")
selected_collection = st.selectbox(
    "Select Collection to Analyze:",
    options=mongo_status["collections"],
    index=0 if mongo_status["collections"] else None
)

if selected_collection:
    
    @st.cache_data(ttl=300)  # Cache for 5 minutes
    def load_collection_data(collection_name, limit=1000):
        """Load data from a specific collection"""
        try:
            collection = get_collection(collection_name)
            if collection is None:
                return pd.DataFrame()
            
            # Get recent data
            cursor = collection.find().sort("timestamp", -1).limit(limit)
            data = list(cursor)
            
            if data:
                df = pd.DataFrame(data)
                # Convert ObjectId to string for display
                if '_id' in df.columns:
                    df['_id'] = df['_id'].astype(str)
                return df
            return pd.DataFrame()
            
        except Exception as e:
            st.error(f"Error loading {collection_name}: {e}")
            return pd.DataFrame()
    
    # Load and display data
    with st.spinner(f"Loading {selected_collection} data..."):
        df = load_collection_data(selected_collection)
    
    if not df.empty:
        st.write(f"**📊 {selected_collection} - Last {len(df)} records**")
        
        # Time range filter
        col1, col2 = st.columns(2)
        with col1:
            days_back = st.slider("📅 Days to show:", 1, 30, 7)
        with col2:
            limit = st.slider("📝 Record limit:", 100, 5000, 1000, step=100)
        
        # Filter by date
        if 'timestamp' in df.columns:
            cutoff_date = datetime.now() - timedelta(days=days_back)
            df_filtered = df[pd.to_datetime(df['timestamp']) >= cutoff_date].head(limit)
        else:
            df_filtered = df.head(limit)
        
        # Display basic stats
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Total Records", len(df_filtered))
        with col2:
            if 'sentiment' in df_filtered.columns:
                sentiment_counts = df_filtered['sentiment'].value_counts()
                most_common = sentiment_counts.index[0] if len(sentiment_counts) > 0 else "N/A"
                st.metric("😊 Most Common Sentiment", most_common)
        with col3:
            if 'timestamp' in df_filtered.columns:
                latest_time = pd.to_datetime(df_filtered['timestamp']).max()
                st.metric("🕐 Latest Record", latest_time.strftime("%m/%d %H:%M"))
        with col4:
            if 'confidence' in df_filtered.columns:
                avg_confidence = df_filtered['confidence'].mean()
                st.metric("🎯 Avg Confidence", f"{avg_confidence:.2f}")
        
        # Collection-specific visualizations
        if selected_collection in ["twitter_sentiment", "news_sentiment", "reddit_sentiment"]:
            st.subheader("📈 Sentiment Analysis")
            
            if 'sentiment' in df_filtered.columns:
                # Sentiment distribution
                col1, col2 = st.columns(2)
                
                with col1:
                    sentiment_counts = df_filtered['sentiment'].value_counts()
                    fig_pie = px.pie(
                        values=sentiment_counts.values,
                        names=sentiment_counts.index,
                        title="Sentiment Distribution",
                        color_discrete_map={
                            'positive': '#28a745',
                            'negative': '#dc3545', 
                            'neutral': '#ffc107'
                        }
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
                
                with col2:
                    if 'timestamp' in df_filtered.columns:
                        # Sentiment over time
                        df_time = df_filtered.copy()
                        df_time['timestamp'] = pd.to_datetime(df_time['timestamp'])
                        df_time = df_time.sort_values('timestamp')
                        
                        fig_line = px.scatter(
                            df_time.tail(100),  # Last 100 points
                            x='timestamp',
                            y='sentiment',
                            color='sentiment',
                            title="Sentiment Over Time",
                            color_discrete_map={
                                'positive': '#28a745',
                                'negative': '#dc3545', 
                                'neutral': '#ffc107'
                            }
                        )
                        st.plotly_chart(fig_line, use_container_width=True)
            
            # Top keywords or sources
            if selected_collection == "twitter_sentiment" and 'keyword' in df_filtered.columns:
                st.subheader("🔥 Top Keywords")
                keyword_counts = df_filtered['keyword'].value_counts().head(10)
                fig_bar = px.bar(
                    x=keyword_counts.values,
                    y=keyword_counts.index,
                    orientation='h',
                    title="Most Analyzed Keywords"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            elif selected_collection == "news_sentiment" and 'news_type' in df_filtered.columns:
                st.subheader("🌍 News Types")
                news_type_counts = df_filtered['news_type'].value_counts()
                fig_bar = px.bar(
                    x=news_type_counts.values,
                    y=news_type_counts.index,
                    orientation='h',
                    title="News Type Distribution"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            elif selected_collection == "reddit_sentiment" and 'subreddit' in df_filtered.columns:
                st.subheader("👽 Top Subreddits")
                subreddit_counts = df_filtered['subreddit'].value_counts().head(10)
                fig_bar = px.bar(
                    x=subreddit_counts.values,
                    y=subreddit_counts.index,
                    orientation='h',
                    title="Most Analyzed Subreddits"
                )
                st.plotly_chart(fig_bar, use_container_width=True)
        
        elif selected_collection == "lstm_predictions":
            st.subheader("🔮 LSTM Predictions Analysis")
            
            if 'symbol' in df_filtered.columns and 'predicted_price' in df_filtered.columns:
                col1, col2 = st.columns(2)
                
                with col1:
                    # Symbols analyzed
                    symbol_counts = df_filtered['symbol'].value_counts().head(10)
                    fig_symbols = px.bar(
                        x=symbol_counts.values,
                        y=symbol_counts.index,
                        orientation='h',
                        title="Most Predicted Symbols"
                    )
                    st.plotly_chart(fig_symbols, use_container_width=True)
                
                with col2:
                    # Prediction confidence distribution
                    if 'confidence' in df_filtered.columns:
                        fig_conf = px.histogram(
                            df_filtered,
                            x='confidence',
                            title="Prediction Confidence Distribution",
                            nbins=20
                        )
                        st.plotly_chart(fig_conf, use_container_width=True)
            
            # Prediction timeline
            if 'target_date' in df_filtered.columns and 'predicted_price' in df_filtered.columns:
                df_pred = df_filtered.copy()
                df_pred['target_date'] = pd.to_datetime(df_pred['target_date'])
                df_pred = df_pred.sort_values('target_date')
                
                fig_timeline = px.scatter(
                    df_pred.tail(50),
                    x='target_date',
                    y='predicted_price',
                    color='symbol',
                    size='confidence',
                    title="Prediction Timeline",
                    hover_data=['prediction_horizon']
                )
                st.plotly_chart(fig_timeline, use_container_width=True)
        
        # Raw data table
        st.subheader("📋 Raw Data")
        
        # Column selection for display
        if len(df_filtered.columns) > 10:
            display_columns = st.multiselect(
                "Select columns to display:",
                options=df_filtered.columns.tolist(),
                default=df_filtered.columns.tolist()[:8]
            )
        else:
            display_columns = df_filtered.columns.tolist()
        
        if display_columns:
            st.dataframe(
                df_filtered[display_columns].head(100),
                use_container_width=True
            )
        
        # Download option
        if st.button(f"📥 Download {selected_collection} Data"):
            csv = df_filtered.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f"{selected_collection}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
    
    else:
        st.info(f"📭 No data found in {selected_collection} collection")

else:
    st.info("📦 No collections found in database")

# Database maintenance section
st.subheader("🔧 Database Maintenance")

col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🔄 Refresh Stats"):
        st.cache_data.clear()
        st.rerun()

with col2:
    if st.button("📊 Create Indexes"):
        try:
            from app.db.mongo_client import create_indexes
            success = create_indexes()
            if success:
                st.success("✅ Indexes created successfully")
            else:
                st.warning("⚠️ Some indexes failed to create")
        except Exception as e:
            st.error(f"❌ Index creation failed: {e}")

with col3:
    st.info("💡 Regular maintenance helps with query performance")

# Footer
st.markdown("---")
st.markdown("*Dashboard auto-refreshes data every 5 minutes*")
