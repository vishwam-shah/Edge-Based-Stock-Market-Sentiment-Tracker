# app/model/sentiment_model.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.model.enhanced_sentiment_analyzer import EnhancedFinBERTSentimentAnalyzer
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

class FinBERTSentimentAnalyzer:
    """Enhanced FinBERT sentiment analyzer with confidence scoring and market insights"""
    
    def __init__(self, model_path="finbert-finetuned"):
        print(f"[Model] Initializing Enhanced FinBERT Sentiment Analyzer...")
        try:
            self.analyzer = EnhancedFinBERTSentimentAnalyzer()
            self.analyzer.load_model()
            print("[Model] ✅ Enhanced analyzer ready!")
        except Exception as e:
            print(f"[Model] ⚠️ Error loading enhanced analyzer: {e}")
            print("[Model] Using fallback simple sentiment analysis")
            self.analyzer = None
    
    def predict(self, texts):
        """
        Predict sentiment for texts with confidence scores
        
        Args:
            texts: Single text string or list of texts or pandas Series
            
        Returns:
            List of sentiment labels or single sentiment label
        """
        if self.analyzer is None:
            return self._simple_sentiment_fallback(texts)
        
        try:
            # Handle different input types
            if isinstance(texts, str):
                result = self.analyzer.predict_single(texts)
                return result['sentiment']
            
            elif isinstance(texts, (list, pd.Series)):
                text_list = list(texts) if isinstance(texts, pd.Series) else texts
                results = self.analyzer.predict_batch(text_list)
                return [r['sentiment'] for r in results]
            
            else:
                # Fallback for unexpected types
                return "Neutral"
        except Exception as e:
            print(f"[Model] ❌ Prediction error: {e}")
            return self._simple_sentiment_fallback(texts)
    
    def predict_with_confidence(self, texts):
        """
        Predict sentiment with detailed confidence metrics
        
        Args:
            texts: Single text string or list of texts
            
        Returns:
            Dictionary with sentiment, confidence, and probabilities
        """
        if self.analyzer is None:
            return {'sentiment': 'Neutral', 'confidence': 50.0, 'probabilities': {}}
        
        try:
            if isinstance(texts, str):
                return self.analyzer.predict_single(texts)
            elif isinstance(texts, (list, pd.Series)):
                text_list = list(texts) if isinstance(texts, pd.Series) else texts
                return self.analyzer.predict_batch(text_list)
            else:
                return {'sentiment': 'Neutral', 'confidence': 50.0, 'probabilities': {}}
        except Exception as e:
            print(f"[Model] ❌ Confidence prediction error: {e}")
            return {'sentiment': 'Neutral', 'confidence': 50.0, 'probabilities': {}}
    
    def analyze_market_sentiment(self, texts, symbol="STOCK"):
        """
        Comprehensive market sentiment analysis with trading insights
        
        Args:
            texts: List of financial texts to analyze
            symbol: Stock symbol for context
            
        Returns:
            Comprehensive market analysis dictionary
        """
        if self.analyzer is None:
            return {'error': 'Advanced analyzer not available'}
        
        try:
            if isinstance(texts, (pd.Series, pd.DataFrame)):
                if isinstance(texts, pd.DataFrame) and 'text' in texts.columns:
                    text_list = texts['text'].tolist()
                else:
                    text_list = texts.tolist()
            elif isinstance(texts, list):
                text_list = texts
            else:
                text_list = [str(texts)]
            
            return self.analyzer.analyze_market_sentiment(text_list, symbol)
        except Exception as e:
            print(f"[Model] ❌ Market analysis error: {e}")
            return {'error': str(e)}
    
    def create_sentiment_report(self, texts, symbol="STOCK"):
        """Generate a comprehensive sentiment analysis report"""
        if self.analyzer is None:
            return "Advanced sentiment analysis not available"
        
        try:
            return self.analyzer.create_trading_report(texts, symbol)
        except Exception as e:
            print(f"[Model] ❌ Report generation error: {e}")
            return f"Error generating report: {e}"
    
    def get_price_impact_score(self, texts):
        """Get price impact score for trading decisions"""
        if self.analyzer is None:
            return 0.0
        
        try:
            analysis = self.analyze_market_sentiment(texts)
            if 'market_scores' in analysis:
                return analysis['market_scores']['price_impact_score']
            return 0.0
        except:
            return 0.0
    
    def get_trading_signal(self, texts):
        """Get actionable trading signal"""
        if self.analyzer is None:
            return "⚖️ NEUTRAL - Advanced analysis unavailable"
        
        try:
            analysis = self.analyze_market_sentiment(texts)
            if 'predictions' in analysis:
                return analysis['predictions']['trading_signal']
            return "⚖️ NEUTRAL - Analysis unavailable"
        except:
            return "⚖️ NEUTRAL - Error in analysis"
    
    def _simple_sentiment_fallback(self, texts):
        """Simple fallback sentiment analysis using keywords"""
        positive_words = ['surge', 'gain', 'profit', 'growth', 'bullish', 'buy', 'strong', 'record', 'beat', 'exceed', 'rise']
        negative_words = ['crash', 'fall', 'loss', 'bearish', 'sell', 'weak', 'miss', 'decline', 'drop', 'concern', 'down']
        
        if isinstance(texts, str):
            texts = [texts]
        elif hasattr(texts, 'tolist'):  # pandas Series
            texts = texts.tolist()
        
        results = []
        for text in texts:
            text_lower = text.lower()
            pos_count = sum(1 for word in positive_words if word in text_lower)
            neg_count = sum(1 for word in negative_words if word in text_lower)
            
            if pos_count > neg_count:
                results.append('Positive')
            elif neg_count > pos_count:
                results.append('Negative')
            else:
                results.append('Neutral')
        
        return results if len(results) > 1 else results[0]
