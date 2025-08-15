from pymongo import MongoClient
from dotenv import load_dotenv
import os

load_dotenv()

# Fetch from .env
MONGO_URI = os.getenv("MONGO_URI")
DB_NAME = os.getenv("DB_NAME", "sentiment_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "predictions")

_client = None

def get_mongo_client():
    global _client
    if _client is None and MONGO_URI:
        try:
            _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
            # Test connection
            _client.admin.command('ping')
            print(f"✅ Connected to MongoDB: {DB_NAME}")
        except Exception as e:
            print(f"❌ MongoDB connection failed: {e}")
            _client = None
    return _client

def get_collection(collection_name: str = None):
    """Get a specific collection or default collection"""
    try:
        client = get_mongo_client()
        if client is None:
            return None
        
        db = client[DB_NAME]
        collection = collection_name or COLLECTION_NAME
        return db[collection]
    except Exception as e:
        print(f"❌ Failed to get collection {collection_name}: {e}")
        return None

def get_database():
    """Get the database instance"""
    try:
        client = get_mongo_client()
        if client:
            return client[DB_NAME]
        return None
    except Exception as e:
        print(f"❌ Failed to get database: {e}")
        return None

def list_collections():
    """List all collections in the database"""
    try:
        db = get_database()
        if db:
            return db.list_collection_names()
        return []
    except Exception as e:
        print(f"❌ Failed to list collections: {e}")
        return []

def create_indexes():
    """Create indexes for better performance"""
    try:
        db = get_database()
        if not db:
            return False
        
        # Create indexes for different collections
        collections_indexes = {
            "twitter_sentiment": [
                ("timestamp", -1),
                ("keyword", 1),
                ("sentiment", 1),
                ("tweet_id", 1)
            ],
            "news_sentiment": [
                ("timestamp", -1),
                ("news_type", 1),
                ("sentiment", 1),
                ("search_keyword", 1)
            ],
            "reddit_sentiment": [
                ("timestamp", -1),
                ("subreddit", 1),
                ("sentiment", 1),
                ("post_id", 1)
            ],
            "lstm_predictions": [
                ("timestamp", -1),
                ("symbol", 1),
                ("prediction_date", -1),
                ("target_date", 1)
            ],
            "technical_analysis": [
                ("timestamp", -1),
                ("symbol", 1),
                ("indicator_name", 1),
                ("analysis_timestamp", -1)
            ]
        }
        
        for collection_name, indexes in collections_indexes.items():
            collection = db[collection_name]
            for index in indexes:
                try:
                    collection.create_index([index])
                    print(f"✅ Created index {index} for {collection_name}")
                except Exception as e:
                    print(f"⚠️ Index creation failed for {collection_name}.{index}: {e}")
        
        return True
    except Exception as e:
        print(f"❌ Failed to create indexes: {e}")
        return False
