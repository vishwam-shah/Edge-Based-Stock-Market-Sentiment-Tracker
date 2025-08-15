import pandas as pd
from datetime import datetime, timedelta
from app.db.mongo_client import get_collection

def load_combined_sentiment(sources=["News", "Reddit"], days=7):
    col = get_collection()

    cutoff = datetime.utcnow() - timedelta(days=days)
    query = {"timestamp": {"$gte": cutoff}}

    if sources:
        query["source"] = {"$in": sources}

    cursor = col.find(query)
    df = pd.DataFrame(list(cursor))

    if not df.empty and "_id" in df.columns:
        df.drop(columns=["_id"], inplace=True)

    return df
