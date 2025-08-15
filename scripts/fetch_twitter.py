import tweepy
import pandas as pd
from dotenv import load_dotenv
import os
import time
from datetime import datetime
import sys
import requests
from requests.exceptions import ConnectionError, Timeout
sys.path.append(os.path.abspath(".."))
from app.utils.cache_manager import TwitterCacheManager

load_dotenv()

# Changed wait_on_rate_limit to False to handle it ourselves
client = tweepy.Client(bearer_token=os.getenv("TWITTER_BEARER"), wait_on_rate_limit=False)
cache_manager = TwitterCacheManager()

def fetch_tweets(keyword: str, limit: int = 30, use_cache: bool = True, api_first: bool = False) -> pd.DataFrame:
    """
    Fetch tweets with flexible caching strategy
    
    Args:
        keyword: Search keyword
        limit: Number of tweets to fetch
        use_cache: Whether to check cache first (True) or skip initial cache check (False)
        api_first: If True, always try API first regardless of use_cache setting
    
    Returns:
        DataFrame with tweets and a 'data_source' attribute indicating 'api' or 'cache'
    """
    
    # Check cache first only if use_cache is True and api_first is False
    if use_cache and not api_first:
        cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=5)
        if cached_data is not None:
            print(f"✅ Using cached data for keyword '{keyword}' ({len(cached_data)} tweets)")
            cached_data.attrs['data_source'] = 'cache'
            return cached_data
        
        # If no recent cache and not api_first, try older cache
        cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=1440)
        if cached_data is not None:
            print(f"✅ Using older cached data for keyword '{keyword}' ({len(cached_data)} tweets)")
            cached_data.attrs['data_source'] = 'cache'
            return cached_data
    
    # Fallback data in case all else fails
    fallback_data = pd.DataFrame(columns=["timestamp", "text"])
    
    query = f"{keyword} -is:retweet lang:en"
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            print(f"🔄 Fetching tweets for '{keyword}' (attempt {attempt + 1}/{max_retries})")
            
            response = client.search_recent_tweets(
                query=query,
                max_results=min(limit, 100),
                tweet_fields=["created_at", "lang"]
            )

            if not response.data:
                print(f"⚠️ No tweets found for keyword '{keyword}'")
                return fallback_data

            tweets = [{
                "timestamp": tweet.created_at,
                "text": tweet.text.strip().replace("\n", " ")
            } for tweet in response.data]

            df = pd.DataFrame(tweets)
            
            # Cache the results
            if use_cache:
                cache_manager.cache_data(keyword, limit, df)
            
            print(f"✅ Successfully fetched {len(df)} tweets for '{keyword}' from Twitter API")
            df.attrs['data_source'] = 'api'
            return df
            
        except tweepy.TooManyRequests as e:
            print(f"⚠️ Rate limit exceeded for Twitter API")
            # Return cached data if available, even if much older (up to 24 hours)
            cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=1440)
            if cached_data is not None:
                print(f"✅ Returning older cached data ({len(cached_data)} tweets)")
                cached_data.attrs['data_source'] = 'cache'
                return cached_data
            else:
                print("❌ No cached data available")
                fallback_data.attrs['data_source'] = 'fallback'
                return fallback_data
        
        except (ConnectionError, Timeout, requests.exceptions.ConnectionError) as e:
            print(f"🔄 Connection error (attempt {attempt + 1}/{max_retries}): {str(e)[:100]}...")
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Progressive backoff: 2, 4, 6 seconds
                print(f"⏳ Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)
            else:
                print("❌ All connection attempts failed, using cached data if available")
                cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=1440)
                if cached_data is not None:
                    print(f"✅ Returning cached data ({len(cached_data)} tweets)")
                    cached_data.attrs['data_source'] = 'cache'
                    return cached_data
        
        except tweepy.Unauthorized as e:
            print(f"❌ Twitter API authentication error: {e}")
            cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=60)
            if cached_data is not None:
                print(f"✅ Returning cached data ({len(cached_data)} tweets)")
                cached_data.attrs['data_source'] = 'cache'
                return cached_data
            fallback_data.attrs['data_source'] = 'fallback'
            return fallback_data
        
        except Exception as e:
            print(f"❌ Unexpected error (attempt {attempt + 1}/{max_retries}): {str(e)[:100]}...")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=1440)
                if cached_data is not None:
                    print(f"✅ Returning cached data ({len(cached_data)} tweets)")
                    cached_data.attrs['data_source'] = 'cache'
                    return cached_data
    
    print(f"❌ Failed to fetch tweets for '{keyword}', returning empty dataset")
    
    # Final attempt: try to get any cached data, regardless of age
    print("🔄 Making final attempt to find any cached data...")
    cached_data = cache_manager.get_cached_data(keyword, limit, max_age_minutes=10080)  # 1 week
    if cached_data is not None:
        print(f"✅ Found older cached data ({len(cached_data)} tweets)")
        cached_data.attrs['data_source'] = 'cache'
        return cached_data
    
    fallback_data.attrs['data_source'] = 'fallback'
    return fallback_data

