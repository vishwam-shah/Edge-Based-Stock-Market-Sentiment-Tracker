import praw
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()

reddit = praw.Reddit(
    client_id=os.getenv("REDDIT_CLIENT_ID"),
    client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
    user_agent=os.getenv("REDDIT_USER_AGENT")
)

def fetch_reddit_posts(subreddit="stocks", query="market", limit=20):
    posts = []
    for submission in reddit.subreddit(subreddit).search(query, sort="new", limit=limit):
        posts.append({
            "title": submission.title,
            "text": submission.selftext,
            "url": submission.url,
            "score": submission.score,
            "created_utc": submission.created_utc
        })
    return pd.DataFrame(posts)
