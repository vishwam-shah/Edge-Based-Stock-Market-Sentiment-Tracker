import torch
import pandas as pd
import numpy as np
import pickle
import os
from transformers import BertTokenizer, BertForSequenceClassification
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

class EnhancedFinBERTSentimentAnalyzer:
    """Enhanced FinBERT Sentiment Analyzer with confidence scores and detailed analytics"""
    
    def __init__(self, model_path="finbert-finetuned"):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.label_encoder = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_loaded = False
        
        # Add fallback for missing model
        if not os.path.exists(model_path):
            print(f"⚠️ Model path {model_path} not found. Will use fallback mode.")
            self.fallback_mode = True
        else:
            self.fallback_mode = False
            
    def load_model(self):
        """Load the trained model and associated components"""
        if self.is_loaded:
            return
            
        if self.fallback_mode:
            print("🔄 Using fallback mode with pre-trained FinBERT...")
            try:
                # Use pre-trained FinBERT from HuggingFace
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                
                self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
                self.model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
                self.model.to(self.device)
                self.model.eval()
                
                # Create a mock label encoder for FinBERT
                class MockLabelEncoder:
                    def __init__(self):
                        self.classes_ = np.array(['negative', 'neutral', 'positive'])
                    
                    def inverse_transform(self, labels):
                        if isinstance(labels, (int, np.integer)):
                            return [self.classes_[labels]]
                        return [self.classes_[label] for label in labels]
                
                self.label_encoder = MockLabelEncoder()
                
                print(f"✅ Fallback model loaded successfully on {self.device}")
                print(f"📊 Available labels: {list(self.label_encoder.classes_)}")
                self.is_loaded = True
                return
                
            except Exception as e:
                print(f"❌ Error loading fallback model: {e}")
                self._create_dummy_model()
                return
        
        try:
            print(f"🔄 Loading custom model from: {self.model_path}")
            
            # Check if all required files exist
            required_files = [
                os.path.join(self.model_path, "config.json"),
                os.path.join(self.model_path, "model.safetensors"),  # Updated file name
                os.path.join(self.model_path, "tokenizer.json"),
            ]
            
            # Check for label encoder in data folder
            label_encoder_paths = [
                os.path.join(self.model_path, "label_encoder.pkl"),
                os.path.join("data", "label_encoder.pkl"),
                "label_encoder.pkl"
            ]
            
            # Find existing label encoder
            label_encoder_path = None
            for path in label_encoder_paths:
                if os.path.exists(path):
                    label_encoder_path = path
                    break
            
            missing_files = [f for f in required_files if not os.path.exists(f)]
            if missing_files or not label_encoder_path:
                print(f"⚠️ Missing files: {missing_files}")
                if not label_encoder_path:
                    print("⚠️ Label encoder not found in any expected location")
                print("🔄 Falling back to pre-trained FinBERT...")
                self.fallback_mode = True
                return self.load_model()
            
            # Load tokenizer and model
            self.tokenizer = BertTokenizer.from_pretrained(self.model_path)
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            self.model.to(self.device)
            self.model.eval()
            
            # Load label encoder
            with open(label_encoder_path, "rb") as f:
                self.label_encoder = pickle.load(f)
            
            print(f"✅ Custom model loaded successfully on {self.device}")
            print(f"📊 Available labels: {list(self.label_encoder.classes_)}")
            self.is_loaded = True
            
        except Exception as e:
            print(f"❌ Error loading custom model: {e}")
            print("🔄 Falling back to pre-trained FinBERT...")
            self.fallback_mode = True
            return self.load_model()
    
    def _create_dummy_model(self):
        """Create a dummy model for testing when no real model is available"""
        print("🔄 Creating dummy model for testing...")
        
        class DummyModel:
            def __init__(self):
                self.config = type('Config', (), {'num_labels': 3})()
            
            def __call__(self, **kwargs):
                # Return dummy outputs
                batch_size = kwargs['input_ids'].shape[0]
                logits = torch.randn(batch_size, 3)  # 3 classes
                return type('Output', (), {'logits': logits})()
        
        class DummyTokenizer:
            def __call__(self, text, **kwargs):
                if isinstance(text, str):
                    text = [text]
                batch_size = len(text)
                return {
                    'input_ids': torch.randint(0, 1000, (batch_size, 128)),
                    'attention_mask': torch.ones(batch_size, 128)
                }
        
        class DummyLabelEncoder:
            def __init__(self):
                self.classes_ = np.array(['negative', 'neutral', 'positive'])
            
            def inverse_transform(self, labels):
                if isinstance(labels, (int, np.integer)):
                    return [self.classes_[labels]]
                return [self.classes_[label] for label in labels]
        
        self.model = DummyModel()
        self.tokenizer = DummyTokenizer()
        self.label_encoder = DummyLabelEncoder()
        self.is_loaded = True
        
        print("✅ Dummy model created for testing")
    
    def predict_single(self, text, return_probabilities=True):
        """
        Predict sentiment for a single text with confidence scores
        
        Args:
            text (str): Input text to analyze
            return_probabilities (bool): Whether to return probability breakdown
            
        Returns:
            dict: Prediction results with confidence scores
        """
        if not self.is_loaded:
            self.load_model()
        
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            )
            
            # Move to device if inputs are tensors
            if hasattr(inputs, 'items'):
                inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                all_probs = probabilities.cpu().numpy()[0]
                
                predicted_class = np.argmax(all_probs)
                confidence = all_probs[predicted_class]
                predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
            
            result = {
                'text': text,
                'sentiment': predicted_label,
                'confidence': float(confidence),
                'confidence_percentage': float(confidence * 100)
            }
            
            if return_probabilities:
                # Add probability breakdown for all classes
                result['probabilities'] = {}
                for i, class_name in enumerate(self.label_encoder.classes_):
                    result['probabilities'][class_name] = float(all_probs[i] * 100)
            
            return result
            
        except Exception as e:
            print(f"❌ Error in predict_single: {e}")
            # Return fallback result
            return {
                'text': text,
                'sentiment': 'neutral',
                'confidence': 0.5,
                'confidence_percentage': 50.0,
                'probabilities': {'negative': 33.3, 'neutral': 33.3, 'positive': 33.3} if return_probabilities else None
            }
    
    def predict_batch(self, texts, batch_size=32):
        """
        Predict sentiment for multiple texts efficiently
        
        Args:
            texts (list): List of texts to analyze
            batch_size (int): Batch size for processing
            
        Returns:
            list: List of prediction results
        """
        if not self.is_loaded:
            self.load_model()
        
        if not texts:
            return []
        
        results = []
        
        try:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize batch
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                )
                
                # Move to device if inputs are tensors
                if hasattr(inputs, 'items'):
                    inputs = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                
                # Get predictions
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                    all_probs = probabilities.cpu().numpy()
                    
                    for j, text in enumerate(batch_texts):
                        probs = all_probs[j]
                        predicted_class = np.argmax(probs)
                        confidence = probs[predicted_class]
                        predicted_label = self.label_encoder.inverse_transform([predicted_class])[0]
                        
                        result = {
                            'text': text,
                            'sentiment': predicted_label,
                            'confidence': float(confidence),
                            'confidence_percentage': float(confidence * 100),
                            'probabilities': {
                                class_name: float(probs[k] * 100)
                                for k, class_name in enumerate(self.label_encoder.classes_)
                            }
                        }
                        results.append(result)
            
            return results
            
        except Exception as e:
            print(f"❌ Error in predict_batch: {e}")
            # Return fallback results
            return [
                {
                    'text': text,
                    'sentiment': 'neutral',
                    'confidence': 0.5,
                    'confidence_percentage': 50.0,
                    'probabilities': {'negative': 33.3, 'neutral': 33.3, 'positive': 33.3}
                }
                for text in texts
            ]
    
    def analyze_sentiment_distribution(self, texts):
        """
        Analyze sentiment distribution across multiple texts
        
        Args:
            texts (list): List of texts to analyze
            
        Returns:
            dict: Comprehensive sentiment analysis
        """
        if not texts:
            return {
                'total_texts': 0,
                'distribution': {},
                'overall_sentiment': {
                    'net_sentiment_score': 0,
                    'sentiment_strength': 0,
                    'market_impact_score': 0,
                    'dominant_sentiment': 'neutral'
                },
                'recommendations': ['❓ No data to analyze']
            }
        
        try:
            predictions = self.predict_batch(texts)
            
            # Calculate distribution
            sentiment_counts = {}
            total_confidence = {}
            
            for pred in predictions:
                sentiment = pred['sentiment']
                confidence = pred['confidence']
                
                if sentiment not in sentiment_counts:
                    sentiment_counts[sentiment] = 0
                    total_confidence[sentiment] = 0
                
                sentiment_counts[sentiment] += 1
                total_confidence[sentiment] += confidence
            
            # Calculate statistics
            total_texts = len(texts)
            distribution = {}
            
            for sentiment in sentiment_counts:
                count = sentiment_counts[sentiment]
                avg_confidence = total_confidence[sentiment] / count if count > 0 else 0
                
                distribution[sentiment] = {
                    'count': count,
                    'percentage': (count / total_texts) * 100,
                    'average_confidence': avg_confidence,
                    'confidence_percentage': avg_confidence * 100
                }
            
            # Overall sentiment score
            positive_score = distribution.get('positive', {}).get('percentage', 0)
            negative_score = distribution.get('negative', {}).get('percentage', 0)
            neutral_score = distribution.get('neutral', {}).get('percentage', 0)
            
            # Net sentiment (positive - negative)
            net_sentiment = positive_score - negative_score
            
            # Sentiment strength (how far from neutral)
            sentiment_strength = abs(net_sentiment)
            
            # Market impact score (weighted by confidence)
            market_impact = 0
            for sentiment, data in distribution.items():
                weight = data['confidence_percentage'] / 100
                if sentiment == 'positive':
                    market_impact += data['percentage'] * weight
                elif sentiment == 'negative':
                    market_impact -= data['percentage'] * weight
            
            # Find dominant sentiment
            dominant_sentiment = 'neutral'
            if distribution:
                dominant_sentiment = max(distribution.keys(), key=lambda x: distribution[x]['percentage'])
            
            analysis = {
                'total_texts': total_texts,
                'distribution': distribution,
                'overall_sentiment': {
                    'net_sentiment_score': net_sentiment,
                    'sentiment_strength': sentiment_strength,
                    'market_impact_score': market_impact,
                    'dominant_sentiment': dominant_sentiment
                },
                'recommendations': self._generate_recommendations(net_sentiment, sentiment_strength, market_impact)
            }
            
            return analysis
            
        except Exception as e:
            print(f"❌ Error in analyze_sentiment_distribution: {e}")
            return {
                'total_texts': len(texts),
                'distribution': {'neutral': {'count': len(texts), 'percentage': 100, 'average_confidence': 0.5, 'confidence_percentage': 50}},
                'overall_sentiment': {
                    'net_sentiment_score': 0,
                    'sentiment_strength': 0,
                    'market_impact_score': 0,
                    'dominant_sentiment': 'neutral'
                },
                'recommendations': ['❓ Analysis failed, showing neutral results']
            }
    
    def _generate_recommendations(self, net_sentiment, sentiment_strength, market_impact):
        """Generate trading recommendations based on sentiment analysis"""
        recommendations = []
        
        try:
            if sentiment_strength < 10:
                recommendations.append("⚖️ Mixed sentiment - Consider holding position")
            elif net_sentiment > 20:
                if market_impact > 15:
                    recommendations.append("🚀 Strong bullish sentiment - Consider buying")
                else:
                    recommendations.append("📈 Positive sentiment - Cautious optimism")
            elif net_sentiment < -20:
                if market_impact < -15:
                    recommendations.append("📉 Strong bearish sentiment - Consider selling")
                else:
                    recommendations.append("⚠️ Negative sentiment - Exercise caution")
            else:
                recommendations.append("🔄 Neutral sentiment - Monitor for changes")
            
            # Add confidence-based recommendations
            if abs(market_impact) > 25:
                recommendations.append("🎯 High confidence signals - Strong market indication")
            elif abs(market_impact) < 5:
                recommendations.append("❓ Low confidence signals - Wait for clearer trends")
            
            return recommendations if recommendations else ["📊 Standard market conditions"]
            
        except Exception as e:
            print(f"❌ Error generating recommendations: {e}")
            return ["❓ Unable to generate recommendations"]
    
    def create_sentiment_report(self, texts, title="Sentiment Analysis Report"):
        """
        Create a comprehensive sentiment analysis report
        
        Args:
            texts (list): List of texts to analyze
            title (str): Report title
            
        Returns:
            str: Formatted report
        """
        try:
            analysis = self.analyze_sentiment_distribution(texts)
            
            report = f"""
{'=' * 60}
{title.upper()}
{'=' * 60}
📅 Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
📊 Total Texts Analyzed: {analysis['total_texts']}

SENTIMENT DISTRIBUTION:
{'-' * 30}
"""
            
            for sentiment, data in analysis['distribution'].items():
                emoji = "📈" if sentiment == "positive" else "📉" if sentiment == "negative" else "⚖️"
                report += f"{emoji} {sentiment.title()}:\n"
                report += f"   Count: {data['count']} ({data['percentage']:.1f}%)\n"
                report += f"   Avg Confidence: {data['confidence_percentage']:.1f}%\n\n"
            
            overall = analysis['overall_sentiment']
            report += f"""OVERALL ANALYSIS:
{'-' * 30}
🎯 Dominant Sentiment: {overall['dominant_sentiment'].title()}
📊 Net Sentiment Score: {overall['net_sentiment_score']:.1f}%
💪 Sentiment Strength: {overall['sentiment_strength']:.1f}%
🏪 Market Impact Score: {overall['market_impact_score']:.1f}

RECOMMENDATIONS:
{'-' * 30}
"""
            
            for rec in analysis['recommendations']:
                report += f"• {rec}\n"
            
            report += f"\n{'=' * 60}"
            
            return report
            
        except Exception as e:
            print(f"❌ Error creating report: {e}")
            return f"""
{'=' * 60}
ERROR REPORT
{'=' * 60}
❌ Failed to generate sentiment report: {e}
📊 Total Texts: {len(texts) if texts else 0}
{'=' * 60}
"""

class FinBERTSentimentAnalyzer:
    """Backward compatibility wrapper for the enhanced analyzer"""
    
    def __init__(self, model_path=None):
        # Initialize the enhanced analyzer
        if model_path is None:
            # Try common model paths
            possible_paths = [
                "finbert-finetuned",
                "finbert-finetuned-best", 
                "finerbert-finetuned",
                "./finbert-finetuned",
                "./data"
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                model_path = "finbert-finetuned"  # Will trigger fallback mode
        
        self.enhanced_analyzer = EnhancedFinBERTSentimentAnalyzer(model_path)
    
    def predict(self, texts):
        """Simple predict method for backward compatibility"""
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            results = self.enhanced_analyzer.predict_batch(texts)
            return [result['sentiment'] for result in results]
        except Exception as e:
            print(f"⚠️ Prediction error: {e}, returning neutral sentiment")
            return ['neutral'] * len(texts)
    
    def predict_proba(self, texts):
        """Predict with probabilities for backward compatibility"""
        if isinstance(texts, str):
            texts = [texts]
        
        try:
            results = self.enhanced_analyzer.predict_batch(texts)
            probabilities = []
            for result in results:
                probs = result.get('probabilities', {})
                # Return in standard order: [negative, neutral, positive]
                prob_array = [
                    probs.get('negative', 33.3) / 100,
                    probs.get('neutral', 33.3) / 100, 
                    probs.get('positive', 33.3) / 100
                ]
                probabilities.append(prob_array)
            return np.array(probabilities)
        except Exception as e:
            print(f"⚠️ Probability prediction error: {e}")
            # Return uniform distribution
            return np.array([[0.33, 0.33, 0.33]] * len(texts))

# def test_enhanced_analyzer():
#     """Test the enhanced analyzer with sample data"""
#     print("🧪 TESTING ENHANCED SENTIMENT ANALYZER")
#     print("=" * 50)
    
#     try:
#         # Initialize analyzer with error handling
#         print("🔄 Initializing analyzer...")
#         analyzer = EnhancedFinBERTSentimentAnalyzer()
        
#         # Test single prediction
#         print("\n🔍 Single Prediction Test:")
#         test_text = "Apple stock surges 15% on record quarterly earnings beating all expectations"
#         result = analyzer.predict_single(test_text)
        
#         print(f"Text: {test_text}")
#         print(f"Sentiment: {result.get('sentiment', 'unknown')}")
#         print(f"Confidence: {result.get('confidence_percentage', 0):.1f}%")
        
#         if result.get('probabilities'):
#             print("Probability Breakdown:")
#             for sentiment, prob in result['probabilities'].items():
#                 print(f"  {sentiment}: {prob:.1f}%")
        
#         # Test batch analysis
#         print(f"\n📊 Batch Analysis Test:")
#         sample_texts = [
#             "Stock price crashed after terrible earnings report",
#             "Company shows steady growth with positive outlook", 
#             "Market remains uncertain with mixed signals",
#             "Record profits drive massive investor confidence",
#             "Bankruptcy rumors cause panic selling"
#         ]
        
#         print("🔄 Running batch analysis...")
#         analysis = analyzer.analyze_sentiment_distribution(sample_texts)
        
#         if 'overall_sentiment' in analysis:
#             print(f"Net Sentiment: {analysis['overall_sentiment'].get('net_sentiment_score', 0):.1f}%")
#             print(f"Market Impact: {analysis['overall_sentiment'].get('market_impact_score', 0):.1f}")
        
#         # Generate full report
#         print(f"\n📋 Comprehensive Report:")
#         report = analyzer.create_sentiment_report(sample_texts, "Sample Stock Analysis")
#         print(report)
        
#         # Test backward compatibility
#         print(f"\n🔄 Testing Backward Compatibility:")
#         compat_analyzer = FinBERTSentimentAnalyzer()
#         simple_predictions = compat_analyzer.predict(sample_texts[:2])
#         print(f"Simple predictions: {simple_predictions}")
        
#         print("\n✅ All tests completed successfully!")
        
#     except Exception as e:
#         print(f"❌ Test failed: {e}")
#         import traceback
#         print("Full error traceback:")
#         traceback.print_exc()
        
#         # Try basic fallback test
#         print(f"\n🔄 Attempting fallback test...")
#         try:
#             analyzer = FinBERTSentimentAnalyzer()
#             result = analyzer.predict(["Test sentiment"])
#             print(f"Fallback test result: {result}")
#         except Exception as fallback_error:
#             print(f"❌ Fallback also failed: {fallback_error}")

# if __name__ == "__main__":
#     test_enhanced_analyzer()