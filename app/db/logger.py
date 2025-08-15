from datetime import datetime
from pymongo.errors import ServerSelectionTimeoutError, AutoReconnect
from app.db.mongo_client import get_collection, get_database
from app.db.schemas import (
    TwitterSentimentLog, NewsSentimentLog, RedditSentimentLog, 
    LSTMPredictionLog, TechnicalAnalysisLog, validate_log_entry
)
import pandas as pd
from typing import Dict, List, Optional

def log_prediction(text: str, sentiment: str, source: str = "manual"):
    """
    Logs a single sentiment prediction to MongoDB (legacy function).
    """
    collection = get_collection()
    if collection is not None:
        doc = {
            "text": text,
            "sentiment": sentiment,
            "source": source,
            "timestamp": datetime.utcnow()
        }
        try:
            collection.insert_one(doc)
            print(f"✅ Logged prediction to MongoDB")
        except Exception as e:
            print(f"❌ Failed to insert log: {e}")
    else:
        print("⚠️ Skipping log insert: No active MongoDB connection.")

def log_predictions_batch(df: pd.DataFrame, collection_name: str = "predictions"):
    """
    Logs a batch of predictions to a specific MongoDB collection.
    """
    collection = get_collection(collection_name)
    if collection is not None:
        now = datetime.utcnow()
        batch = []
        
        for _, row in df.iterrows():
            doc = {
                "text": row.get("text", ""),
                "sentiment": row.get("sentiment", "unknown"),
                "source": row.get("source", "unknown"),
                "timestamp": now
            }
            # Add any additional fields from the dataframe
            for col in df.columns:
                if col not in ["text", "sentiment", "source"]:
                    doc[col] = row.get(col)
            
            batch.append(doc)

        try:
            if batch:
                collection.insert_many(batch, ordered=False)
                print(f"✅ Batch insert of {len(batch)} logs to {collection_name} successful.")
        except Exception as e:
            print(f"❌ Batch insert failed for {len(batch)} logs to {collection_name}: {e}")
    else:
        print(f"⚠️ Skipping batch insert: No active MongoDB connection for {collection_name}.")

def log_twitter_sentiment(data: Dict) -> bool:
    """Log Twitter sentiment analysis data"""
    try:
        collection = get_collection("twitter_sentiment")
        if not collection:
            print("⚠️ MongoDB connection not available for Twitter sentiment")
            return False
        
        # Validate against schema
        validated_data = validate_log_entry("twitter_sentiment", data)
        if validated_data:
            doc = validated_data.dict()
        else:
            # Fallback to basic structure
            doc = {
                "tweet_id": data.get("id", str(data.get("tweet_id", "unknown"))),
                "text": data.get("text", ""),
                "sentiment": data.get("sentiment", "neutral"),
                "emoji": data.get("emoji", "😐"),
                "confidence": data.get("confidence", 0.0),
                "keyword": data.get("keyword", ""),
                "api_version": data.get("api_version", "unknown"),
                "retweet_count": data.get("retweet_count", 0),
                "like_count": data.get("like_count", 0),
                "reply_count": data.get("reply_count", 0),
                "quote_count": data.get("quote_count", 0),
                "engagement_score": data.get("engagement_score", 0.0),
                "username": data.get("username"),
                "verified": data.get("verified", False),
                "created_at": data.get("created_at", datetime.utcnow()),
                "analysis_timestamp": datetime.utcnow(),
                "timestamp": datetime.utcnow(),
                "source": "twitter"
            }
        
        collection.insert_one(doc)
        return True
        
    except Exception as e:
        print(f"❌ Failed to log Twitter sentiment: {e}")
        return False

def log_twitter_sentiment_batch(df: pd.DataFrame) -> bool:
    """Log batch of Twitter sentiment data"""
    try:
        collection = get_collection("twitter_sentiment")
        if not collection:
            print("⚠️ MongoDB connection not available for Twitter sentiment batch")
            return False
        
        batch = []
        now = datetime.utcnow()
        
        for _, row in df.iterrows():
            doc = {
                "tweet_id": str(row.get("id", row.get("tweet_id", "unknown"))),
                "text": row.get("text", ""),
                "sentiment": row.get("sentiment", "neutral"),
                "emoji": row.get("emoji", "😐"),
                "confidence": float(row.get("confidence", 0.0)),
                "keyword": row.get("keyword", ""),
                "api_version": row.get("api_version", "unknown"),
                "retweet_count": int(row.get("retweet_count", 0)),
                "like_count": int(row.get("like_count", 0)),
                "reply_count": int(row.get("reply_count", 0)),
                "quote_count": int(row.get("quote_count", 0)),
                "engagement_score": float(row.get("engagement_score", 0.0)),
                "username": row.get("username"),
                "verified": bool(row.get("verified", False)),
                "created_at": row.get("created_at", now),
                "analysis_timestamp": row.get("analysis_timestamp", now),
                "timestamp": now,
                "source": "twitter"
            }
            batch.append(doc)
        
        if batch:
            collection.insert_many(batch, ordered=False)
            print(f"✅ Logged {len(batch)} Twitter sentiment records")
            return True
        return False
        
    except Exception as e:
        print(f"❌ Failed to log Twitter sentiment batch: {e}")
        return False

def log_news_sentiment(data: Dict) -> bool:
    """Log News sentiment analysis data"""
    try:
        collection = get_collection("news_sentiment")
        if not collection:
            print("⚠️ MongoDB connection not available for News sentiment")
            return False
        
        doc = {
            "headline": data.get("title", data.get("headline", "")),
            "description": data.get("description"),
            "url": data.get("url", "#"),
            "sentiment": data.get("sentiment", "neutral"),
            "emoji": data.get("emoji", "😐"),
            "confidence": float(data.get("confidence", 0.0)),
            "search_keyword": data.get("search_keyword", ""),
            "news_type": data.get("news_type", "unknown"),
            "combined_text": data.get("combined_text", data.get("text", "")),
            "analysis_timestamp": data.get("analysis_timestamp", datetime.utcnow()),
            "timestamp": datetime.utcnow(),
            "source": "news"
        }
        
        collection.insert_one(doc)
        return True
        
    except Exception as e:
        print(f"❌ Failed to log News sentiment: {e}")
        return False

def log_news_sentiment_batch(df: pd.DataFrame) -> bool:
    """Log batch of News sentiment data"""
    try:
        collection = get_collection("news_sentiment")
        if collection is None:
            print("⚠️ MongoDB connection not available for News sentiment batch")
            return False
        batch = []
        now = datetime.utcnow()
        for _, row in df.iterrows():
            doc = {
                "headline": row.get("headline", row.get("title", "")),
                "description": row.get("description"),
                "url": row.get("url", "#"),
                "sentiment": row.get("sentiment", "neutral"),
                "emoji": row.get("emoji", "😐"),
                "confidence": float(row.get("confidence", 0.0)),
                "search_keyword": row.get("search_keyword", ""),
                "news_type": row.get("news_type", "unknown"),
                "combined_text": row.get("combined_text", row.get("text", "")),
                "analysis_timestamp": row.get("analysis_timestamp", now),
                "timestamp": now,
                "source": "news"
            }
            batch.append(doc)
        if batch:
            try:
                collection.insert_many(batch, ordered=False)
                print(f"✅ Logged {len(batch)} News sentiment records")
                return True
            except Exception as e:
                print(f"❌ Failed to log News sentiment batch: {e}")
                import traceback
                print(traceback.format_exc())
                return False
        return False
    except Exception as e:
        print(f"❌ Outer exception in log_news_sentiment_batch: {e}")
        import traceback
        print(traceback.format_exc())
        return False

def log_reddit_sentiment_batch(df: pd.DataFrame) -> bool:
    """Log batch of Reddit sentiment data"""
    try:
        collection = get_collection("reddit_sentiment")
        if not collection:
            print("⚠️ MongoDB connection not available for Reddit sentiment batch")
            return False
        
        batch = []
        now = datetime.utcnow()
        
        for _, row in df.iterrows():
            doc = {
                "post_id": str(row.get("id", row.get("post_id", "unknown"))),
                "subreddit": row.get("subreddit", "unknown"),
                "title": row.get("title", ""),
                "text": row.get("text", ""),
                "sentiment": row.get("sentiment", "neutral"),
                "emoji": row.get("emoji", "😐"),
                "confidence": float(row.get("confidence", 0.0)),
                "upvotes": int(row.get("upvotes", 0)),
                "downvotes": int(row.get("downvotes", 0)),
                "comment_count": int(row.get("comment_count", 0)),
                "created_at": row.get("created_at", now),
                "analysis_timestamp": now,
                "timestamp": now,
                "source": "reddit"
            }
            batch.append(doc)
        
        if batch:
            collection.insert_many(batch, ordered=False)
            print(f"✅ Logged {len(batch)} Reddit sentiment records")
            return True
        return False
        
    except Exception as e:
        print(f"❌ Failed to log Reddit sentiment batch: {e}")
        return False

def log_lstm_prediction(data: Dict) -> bool:
    """Log LSTM prediction data"""
    try:
        collection = get_collection("lstm_predictions")
        if not collection:
            print("⚠️ MongoDB connection not available for LSTM predictions")
            return False
        
        doc = {
            "symbol": data.get("symbol", ""),
            "prediction_type": data.get("prediction_type", "price"),
            "predicted_price": float(data.get("predicted_price", 0.0)),
            "actual_price": data.get("actual_price"),
            "predicted_direction": data.get("predicted_direction", "stable"),
            "confidence": float(data.get("confidence", 0.0)),
            "prediction_horizon": int(data.get("prediction_horizon", 1)),
            "model_version": data.get("model_version", "unknown"),
            "features_used": data.get("features_used", []),
            "market_data": data.get("market_data", {}),
            "accuracy_metrics": data.get("accuracy_metrics"),
            "prediction_date": data.get("prediction_date", datetime.utcnow()),
            "target_date": data.get("target_date", datetime.utcnow()),
            "timestamp": datetime.utcnow(),
            "source": "lstm"
        }
        
        collection.insert_one(doc)
        return True
        
    except Exception as e:
        print(f"❌ Failed to log LSTM prediction: {e}")
        return False

def get_collection_stats() -> Dict:
    """Get statistics for all collections"""
    try:
        db = get_database()
        if not db:
            return {}
        
        stats = {}
        collections = ["twitter_sentiment", "news_sentiment", "reddit_sentiment", "lstm_predictions", "predictions"]
        
        for collection_name in collections:
            try:
                collection = db[collection_name]
                count = collection.count_documents({})
                latest = collection.find_one(sort=[("timestamp", -1)])
                stats[collection_name] = {
                    "count": count,
                    "latest": latest.get("timestamp") if latest else None
                }
            except Exception as e:
                stats[collection_name] = {"count": 0, "latest": None, "error": str(e)}
        
        return stats
    except Exception as e:
        print(f"❌ Failed to get collection stats: {e}")
        return {}
