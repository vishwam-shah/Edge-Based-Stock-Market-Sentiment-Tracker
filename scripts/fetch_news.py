# scripts/fetch_news.py

import pandas as pd
import requests
import os
from datetime import datetime
import sys
sys.path.append(os.path.abspath(".."))
from app.utils.cache_manager import TwitterCacheManager

NEWS_API_KEY = "748c30483d9849d9bd30e14fb5bcfcdc"  # 🔁 Replace this with your NewsAPI key
BASE_NEWS_URL = "https://newsapi.org/v2/everything"

cache_manager = TwitterCacheManager()

def fetch_news(keyword: str, limit: int = 50, use_cache: bool = True, api_first: bool = False) -> pd.DataFrame:
    """
    Fetch news articles with flexible caching strategy
    
    Args:
        keyword: Search keyword (e.g., stock symbol)
        limit: Number of articles to fetch
        use_cache: Whether to check cache first
        api_first: If True, always try API first regardless of use_cache setting
    
    Returns:
        DataFrame with news articles and a 'data_source' attribute
    """
    
    # Check cache first only if use_cache is True and api_first is False
    if use_cache and not api_first:
        cached_data = cache_manager.get_cached_data(f"news_{keyword}", limit, max_age_minutes=60)
        if cached_data is not None:
            print(f"✅ Using cached news for '{keyword}' ({len(cached_data)} articles)")
            cached_data.attrs['data_source'] = 'cache'
            return cached_data
    
    # Fallback data
    fallback_data = pd.DataFrame(columns=["timestamp", "title", "description", "url"])
    
    try:
        print(f"🔄 Fetching news for '{keyword}' from NewsAPI...")
        
        params = {
            'q': keyword,
            'sortBy': 'publishedAt',
            'pageSize': min(limit, 100),
            'language': 'en',
            'apiKey': NEWS_API_KEY
        }
        
        response = requests.get(BASE_NEWS_URL, params=params)
        
        if response.status_code == 200:
            data = response.json()
            articles = data.get('articles', [])
            
            if not articles:
                print(f"⚠️ No news articles found for keyword '{keyword}'")
                return fallback_data
            
            # Convert to DataFrame
            news_data = []
            for article in articles:
                news_data.append({
                    'timestamp': datetime.now(),
                    'title': article.get('title', ''),
                    'description': article.get('description', ''),
                    'url': article.get('url', '')
                })
            
            df = pd.DataFrame(news_data)
            
            # Cache the results
            if use_cache:
                cache_manager.cache_data(f"news_{keyword}", limit, df)
            
            print(f"✅ Successfully fetched {len(df)} news articles for '{keyword}'")
            df.attrs['data_source'] = 'api'
            return df
            
        else:
            print(f"⚠️ NewsAPI error: {response.status_code}")
            # Try cache as fallback
            cached_data = cache_manager.get_cached_data(f"news_{keyword}", limit, max_age_minutes=1440)
            if cached_data is not None:
                print(f"✅ Using cached news data ({len(cached_data)} articles)")
                cached_data.attrs['data_source'] = 'cache'
                return cached_data
            
    except Exception as e:
        print(f"❌ Error fetching news: {e}")
        # Try cache as fallback
        cached_data = cache_manager.get_cached_data(f"news_{keyword}", limit, max_age_minutes=1440)
        if cached_data is not None:
            print(f"✅ Using cached news data ({len(cached_data)} articles)")
            cached_data.attrs['data_source'] = 'cache'
            return cached_data
    
    print(f"❌ No news data available for '{keyword}'")
    fallback_data.attrs['data_source'] = 'fallback'
    return fallback_data

# Example of correct usage:

# 1. Basic call with just keyword
# df = fetch_news("AAPL")

# 2. Call with keyword and limit
# df = fetch_news("AAPL", limit=20)

# 3. Call with all parameters
# df = fetch_news(
#     keyword="AAPL", 
#     limit=50, 
#     use_cache=True, 
#     api_first=False
# )

# 4. Multiple stock symbols
# stocks = ["AAPL", "GOOGL", "MSFT", "TSLA"]
# for stock in stocks:
#     news_df = fetch_news(stock, limit=30)
#     print(f"Fetched {len(news_df)} articles for {stock}")
