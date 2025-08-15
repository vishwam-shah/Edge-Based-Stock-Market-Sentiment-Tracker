import pandas as pd
import pickle
import os
from datetime import datetime, timedelta
from typing import Optional

class TwitterCacheManager:
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
    
    def _get_cache_path(self, keyword: str, limit: int) -> str:
        return os.path.join(self.cache_dir, f"twitter_{keyword}_{limit}.pkl")
    
    def get_cached_data(self, keyword: str, limit: int, max_age_minutes: int = 5) -> Optional[pd.DataFrame]:
        """Get cached data if it exists and is recent enough"""
        cache_path = self._get_cache_path(keyword, limit)
        
        if not os.path.exists(cache_path):
            return None
        
        try:
            with open(cache_path, 'rb') as f:
                cached_data = pickle.load(f)
            
            cache_time = cached_data['timestamp']
            if datetime.now() - cache_time > timedelta(minutes=max_age_minutes):
                return None
            
            return cached_data['data']
        except Exception:
            return None
    
    def cache_data(self, keyword: str, limit: int, data: pd.DataFrame):
        """Cache the fetched data"""
        cache_path = self._get_cache_path(keyword, limit)
        
        cache_entry = {
            'timestamp': datetime.now(),
            'data': data
        }
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_entry, f)
        except Exception as e:
            print(f"Failed to cache data: {e}")
    
    def clear_cache(self):
        """Clear all cached data"""
        for filename in os.listdir(self.cache_dir):
            if filename.startswith('twitter_'):
                os.remove(os.path.join(self.cache_dir, filename))
