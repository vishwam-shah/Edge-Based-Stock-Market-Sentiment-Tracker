"""
MongoDB Schema Definitions for Different Components
"""

from datetime import datetime
from typing import Dict, List, Optional, Union
from pydantic import BaseModel, Field
import pandas as pd

class BaseLogEntry(BaseModel):
    """Base schema for all log entries"""
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    source: str = Field(default="unknown")

class TwitterSentimentLog(BaseLogEntry):
    """Schema for Twitter sentiment analysis logs"""
    tweet_id: str
    text: str
    sentiment: str
    emoji: str
    confidence: float
    keyword: str
    api_version: str
    retweet_count: int = 0
    like_count: int = 0
    reply_count: int = 0
    quote_count: int = 0
    engagement_score: float = 0.0
    username: Optional[str] = None
    verified: bool = False
    created_at: datetime
    analysis_timestamp: datetime
    
    class Config:
        collection_name = "twitter_sentiment"

class NewsSentimentLog(BaseLogEntry):
    """Schema for News sentiment analysis logs"""
    headline: str
    description: Optional[str] = None
    url: str
    sentiment: str
    emoji: str
    confidence: float
    search_keyword: str
    news_type: str  # US, Indian, Global
    combined_text: str
    analysis_timestamp: datetime
    
    class Config:
        collection_name = "news_sentiment"

class RedditSentimentLog(BaseLogEntry):
    """Schema for Reddit sentiment analysis logs"""
    post_id: str
    subreddit: str
    title: str
    text: str
    sentiment: str
    emoji: str
    confidence: float
    upvotes: int = 0
    downvotes: int = 0
    comment_count: int = 0
    created_at: datetime
    analysis_timestamp: datetime
    
    class Config:
        collection_name = "reddit_sentiment"

class LSTMPredictionLog(BaseLogEntry):
    """Schema for LSTM price prediction logs"""
    symbol: str
    prediction_type: str  # "price", "direction", "volatility"
    predicted_price: float
    actual_price: Optional[float] = None
    predicted_direction: str  # "up", "down", "stable"
    confidence: float
    prediction_horizon: int  # days ahead
    model_version: str
    features_used: List[str]
    market_data: Dict
    accuracy_metrics: Optional[Dict] = None
    prediction_date: datetime
    target_date: datetime
    
    class Config:
        collection_name = "lstm_predictions"

class TechnicalAnalysisLog(BaseLogEntry):
    """Schema for technical analysis logs"""
    symbol: str
    indicator_name: str
    indicator_value: float
    signal: str  # "buy", "sell", "hold"
    timeframe: str  # "1d", "1h", "5m", etc.
    confidence: float
    market_data: Dict
    analysis_timestamp: datetime
    
    class Config:
        collection_name = "technical_analysis"

class PortfolioPerformanceLog(BaseLogEntry):
    """Schema for portfolio performance tracking"""
    portfolio_id: str
    total_value: float
    daily_return: float
    total_return: float
    volatility: float
    sharpe_ratio: float
    max_drawdown: float
    holdings: List[Dict]
    performance_metrics: Dict
    benchmark_comparison: Dict
    analysis_date: datetime
    
    class Config:
        collection_name = "portfolio_performance"

class MarketDataLog(BaseLogEntry):
    """Schema for market data logs"""
    symbol: str
    exchange: str
    price: float
    volume: int
    high: float
    low: float
    open: float
    close: float
    change: float
    change_percent: float
    market_cap: Optional[float] = None
    data_timestamp: datetime
    
    class Config:
        collection_name = "market_data"

# Schema registry for easy access
SCHEMA_REGISTRY = {
    "twitter_sentiment": TwitterSentimentLog,
    "news_sentiment": NewsSentimentLog,
    "reddit_sentiment": RedditSentimentLog,
    "lstm_predictions": LSTMPredictionLog,
    "technical_analysis": TechnicalAnalysisLog,
    "portfolio_performance": PortfolioPerformanceLog,
    "market_data": MarketDataLog
}

def get_schema(schema_name: str) -> BaseModel:
    """Get schema class by name"""
    return SCHEMA_REGISTRY.get(schema_name)

def validate_log_entry(schema_name: str, data: Dict) -> Union[BaseModel, None]:
    """Validate data against schema"""
    schema_class = get_schema(schema_name)
    if schema_class:
        try:
            return schema_class(**data)
        except Exception as e:
            print(f"Schema validation failed for {schema_name}: {e}")
            return None
    return None
