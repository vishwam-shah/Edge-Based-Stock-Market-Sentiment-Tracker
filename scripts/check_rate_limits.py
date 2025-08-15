import tweepy
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

def check_twitter_rate_limits():
    """Check current Twitter API rate limit status"""
    client = tweepy.Client(bearer_token=os.getenv("TWITTER_BEARER"))
    
    try:
        # Get rate limit status
        rate_limit_status = client.get_rate_limit_status()
        
        # Focus on search endpoints
        search_limit = rate_limit_status.data.get('search', {}).get('/search/tweets', {})
        
        if search_limit:
            remaining = search_limit.get('remaining', 0)
            reset_time = search_limit.get('reset', 0)
            reset_datetime = datetime.fromtimestamp(reset_time)
            
            print(f"Twitter API Rate Limit Status:")
            print(f"Remaining requests: {remaining}")
            print(f"Reset time: {reset_datetime}")
            
            return {
                'remaining': remaining,
                'reset_time': reset_datetime,
                'status': 'ok' if remaining > 0 else 'limited'
            }
    except Exception as e:
        print(f"Error checking rate limits: {e}")
        return None

if __name__ == "__main__":
    check_twitter_rate_limits()
