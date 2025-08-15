# enhanced_lstm_stock_forecast_fixed.py

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification, pipeline
import datetime
import streamlit as st
import requests
import os
import time
import warnings
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ta
from scipy import stats
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)

# Constants for News API
NEWS_URL = "https://newsapi.org/v2/everything"
NEWS_API_KEY = "748c30483d9849d9bd30e14fb5bcfcdc"

# Enhanced data cleaning function
def clean_data(df):
    """Clean data by handling infinities, NaNs, and extreme values"""
    st.info("🧹 Cleaning data...")
    
    # Replace infinities with NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # Handle NaN values by forward filling, then backward filling
    df = df.ffill().bfill()
    
    # Remove rows that still have NaN values
    initial_rows = len(df)
    df = df.dropna()
    rows_after_drop = len(df)
    if rows_after_drop < initial_rows:
        st.warning(f"⚠️ Removed {initial_rows - rows_after_drop} rows with NaN values")
    
    # Cap extreme values using IQR method for numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if col != 'Date':  # Skip date column
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            # Count outliers before capping
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col].count()
            if outliers > 0:
                st.info(f"📊 Capping {outliers} outliers in {col}")
                df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    # Final check for any remaining problematic values
    for col in numerical_cols:
        if col != 'Date':
            if df[col].isin([np.inf, -np.inf]).any():
                st.warning(f"⚠️ Still found infinities in {col}, replacing with column median")
                df[col] = df[col].replace([np.inf, -np.inf], df[col].median())
            
            if df[col].isna().any():
                st.warning(f"⚠️ Still found NaNs in {col}, replacing with column median")
                df[col] = df[col].fillna(df[col].median())
    
    st.success("✅ Data cleaning completed")
    return df

# Enhanced sentiment analysis with multiple models
@st.cache_resource
def load_sentiment_models():
    """Load multiple sentiment analysis models for better accuracy"""
    try:
        # FinBERT for financial sentiment
        finbert_model = BertForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
        finbert_tokenizer = BertTokenizer.from_pretrained("yiyanghkust/finbert-tone")
        finbert_model.eval()
        
        # Alternative: Use transformers pipeline for backup
        sentiment_pipeline = pipeline("sentiment-analysis", 
                                    model="nlptown/bert-base-multilingual-uncased-sentiment")
        
        return {
            'finbert_model': finbert_model,
            'finbert_tokenizer': finbert_tokenizer,
            'sentiment_pipeline': sentiment_pipeline
        }
    except Exception as e:
        st.error(f"Error loading sentiment models: {e}")
        return None

# Enhanced stock data fetching with technical indicators
def get_enhanced_stock_data(ticker, start="2021-01-01", end=None):  # FIXED: Use more recent start date
    """Fetch stock data with technical indicators and robust error handling"""
    try:
        if end is None:
            end = datetime.datetime.now().strftime('%Y-%m-%d')
        
        # For NSE/Indian stocks, use shorter period to avoid old price ranges
        if '.NS' in ticker or ticker in ['^NSEI', '^NSEBANK']:
            start = "2022-01-01"  # Use more recent data for Indian stocks
            st.info(f"🇮🇳 Using recent data from {start} for Indian stock/index")
        
        # Download data with error handling
        df = yf.download(ticker, start=start, end=end, progress=False)
        
        if df.empty:
            raise ValueError(f"No data found for ticker {ticker}")
        
        # Handle MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(1)
        
        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if len(missing_cols) > 0:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Remove any NaN values initially
        df = df.dropna()
        
        if len(df) < 50:  # Need minimum data for technical indicators
            raise ValueError(f"Insufficient data: only {len(df)} rows available")
        
        # Show data range for debugging
        st.info(f"📊 Data range: {df.index[0].date()} to {df.index[-1].date()}")
        st.info(f"💰 Price range: {df['Close'].min():.2f} to {df['Close'].max():.2f} (Current: {df['Close'].iloc[-1]:.2f})")
        
        # Add technical indicators with robust error handling
        try:
            # Basic price change and volatility (safe operations)
            df['Price_Change'] = df['Close'].pct_change()
            df['Price_Change_5d'] = df['Close'].pct_change(periods=5)
            df['Volatility'] = df['Price_Change'].rolling(window=10).std()
            
            # Volume indicators (with zero-division protection)
            df['Volume_Change'] = df['Volume'].pct_change()
            volume_sma = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / volume_sma.replace(0, 1)  # Avoid division by zero
            df['Volume_SMA'] = volume_sma
            
            # Safe ratio calculations
            df['High_Low_Ratio'] = df['High'] / df['Low'].replace(0, df['Low'].median())
            high_low_diff = df['High'] - df['Low']
            df['Price_Position'] = (df['Close'] - df['Low']) / high_low_diff.replace(0, 1)
            
            # RSI with error handling
            try:
                df['RSI'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()
            except:
                st.warning("RSI calculation failed, using default values")
                df['RSI'] = 50.0  # Neutral RSI
            
            # MACD with error handling
            try:
                df['MACD'] = ta.trend.MACD(close=df['Close']).macd()
            except:
                st.warning("MACD calculation failed, using default values")
                df['MACD'] = 0.0
            
            # Bollinger Bands with error handling
            try:
                bb = ta.volatility.BollingerBands(close=df['Close'], window=20)
                df['BB_upper'] = bb.bollinger_hband()
                df['BB_lower'] = bb.bollinger_lband()
                df['BB_middle'] = bb.bollinger_mavg()
            except:
                st.warning("Bollinger Bands calculation failed, using default values")
                df['BB_upper'] = df['Close'] * 1.02
                df['BB_lower'] = df['Close'] * 0.98
                df['BB_middle'] = df['Close']
            
            # Moving averages with error handling
            try:
                df['SMA_20'] = ta.trend.SMAIndicator(close=df['Close'], window=20).sma_indicator()
                df['EMA_12'] = ta.trend.EMAIndicator(close=df['Close'], window=12).ema_indicator()
            except:
                st.warning("Moving averages calculation failed, using rolling means")
                df['SMA_20'] = df['Close'].rolling(20).mean()
                df['EMA_12'] = df['Close'].ewm(span=12).mean()
            
            # ATR with error handling
            try:
                df['ATR'] = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close']).average_true_range()
            except:
                st.warning("ATR calculation failed, using High-Low difference")
                df['ATR'] = df['High'] - df['Low']
            
        except Exception as e:
            st.warning(f"Error calculating some technical indicators: {e}")
            # Add basic fallback indicators
            df['RSI'] = 50.0
            df['MACD'] = 0.0
            df['BB_upper'] = df['Close'] * 1.02
            df['BB_lower'] = df['Close'] * 0.98
            df['BB_middle'] = df['Close']
            df['SMA_20'] = df['Close'].rolling(20).mean()
            df['EMA_12'] = df['Close'].ewm(span=12).mean()
            df['Volume_SMA'] = df['Volume'].rolling(20).mean()
            df['ATR'] = df['High'] - df['Low']
            df['Price_Change'] = df['Close'].pct_change()
            df['Price_Change_5d'] = df['Close'].pct_change(periods=5)
            df['Volatility'] = df['Price_Change'].rolling(window=10).std()
            df['Volume_Change'] = df['Volume'].pct_change()
            df['Volume_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
            df['High_Low_Ratio'] = df['High'] / df['Low']
            df['Price_Position'] = (df['Close'] - df['Low']) / (df['High'] - df['Low'])
        
        # Reset index to make Date a column
        df.reset_index(inplace=True)
        
        # Clean the data before returning
        df = clean_data(df)
        
        if len(df) < 30:
            raise ValueError(f"After processing, insufficient data remains: {len(df)} rows")
        
        return df
        
    except Exception as e:
        error_msg = f"Error fetching stock data: {str(e)}"
        st.error(error_msg)
        logging.error(error_msg)
        return pd.DataFrame()

# Enhanced news fetching with better error handling
def get_enhanced_news(ticker, days_back=7):
    """Fetch news with better filtering and error handling"""
    company_keywords = {
        'RELIANCE.NS': 'Reliance Industries',
        'TCS.NS': 'Tata Consultancy Services',
        'INFY.NS': 'Infosys',
        '^NSEI': 'Nifty India stock market',
        'TSLA': 'Tesla',
        'AAPL': 'Apple',
        'GOOGL': 'Google Alphabet'
    }
    
    query = company_keywords.get(ticker, ticker.replace('.NS', ''))
    from_date = (datetime.datetime.now() - datetime.timedelta(days=days_back)).strftime('%Y-%m-%d')
    
    try:
        params = {
            'q': query,
            'from': from_date,
            'sortBy': 'relevancy',
            'pageSize': 20,
            'language': 'en',
            'apiKey': NEWS_API_KEY
        }
        
        response = requests.get(NEWS_URL, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            articles = data.get('articles', [])
            headlines = [article['title'] for article in articles if article.get('title')]
            descriptions = [article['description'] for article in articles if article.get('description')]
            
            # Combine headlines and descriptions for better sentiment analysis
            news_texts = headlines + descriptions
            return [text for text in news_texts if text and len(text) > 10]
        else:
            st.warning(f"News API returned status code: {response.status_code}")
            return []
            
    except Exception as e:
        st.warning(f"Error fetching news: {e}")
        return []

# Enhanced sentiment scoring with multiple models
def enhanced_sentiment_analysis(texts, models):
    """Analyze sentiment using multiple models for better accuracy"""
    if not texts or not models:
        return 0.0, 0.0, []
    
    finbert_scores = []
    confidence_scores = []
    
    try:
        # FinBERT analysis
        finbert_model = models['finbert_model']
        finbert_tokenizer = models['finbert_tokenizer']
        
        for text in texts[:10]:  # Limit to avoid API limits
            try:
                inputs = finbert_tokenizer(text, return_tensors="pt", truncation=True, 
                                         max_length=512, padding=True)
                
                with torch.no_grad():
                    outputs = finbert_model(**inputs)
                    probabilities = F.softmax(outputs.logits, dim=-1)
                    predicted_class = torch.argmax(probabilities, dim=-1).item()
                    confidence = torch.max(probabilities).item()
                
                # Map: 0=neutral, 1=positive, 2=negative
                score = 0 if predicted_class == 0 else (1 if predicted_class == 1 else -1)
                finbert_scores.append(score)
                confidence_scores.append(confidence)
                
            except Exception as e:
                logging.warning(f"Error processing text with FinBERT: {e}")
                continue
        
        if finbert_scores:
            weighted_sentiment = float(np.average(finbert_scores, weights=confidence_scores))
            avg_confidence = float(np.mean(confidence_scores))
            return weighted_sentiment, avg_confidence, finbert_scores
        else:
            return 0.0, 0.0, []
            
    except Exception as e:
        st.error(f"Error in sentiment analysis: {e}")
        return 0.0, 0.0, []

# Advanced LSTM Model with attention mechanism
class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2, output_size=1):
        super(AttentionLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # Attention mechanism
        self.attention = nn.Linear(hidden_size, 1)
        
        # Output layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Attention mechanism
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        attended_output = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Final prediction
        out = self.dropout(attended_output)
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

# Enhanced dataset creation with robust scaling
def create_enhanced_dataset(df, seq_len=20, target_col='Close'):
    """Create dataset with multiple features for training with robust data handling - FIXED DATA LEAKAGE"""
    try:
        # CRITICAL FIX: DO NOT include the target column as a feature to prevent data leakage
        feature_cols = ['Volume', 'RSI', 'MACD', 'Price_Change', 'Price_Change_5d',
                       'Volatility', 'Volume_Change', 'sentiment_score', 'sentiment_confidence',
                       'BB_lower', 'BB_upper', 'EMA_12', 'Volume_SMA', 'ATR', 'Volume_Ratio',
                       'High_Low_Ratio', 'Price_Position']
        
        st.info(f"🔍 Using {len(feature_cols)} features (excluding target '{target_col}' to prevent data leakage)")
        
        # Ensure all required columns exist
        missing_cols = [col for col in feature_cols if col not in df.columns]
        if len(missing_cols) > 0:
            st.warning(f"⚠️ Missing feature columns (will be skipped): {missing_cols}")
            # Remove missing columns from feature list
            feature_cols = [col for col in feature_cols if col in df.columns]
        
        if target_col not in df.columns:
            st.error(f"Target column '{target_col}' not found in dataframe")
            return None, None, None
        
        # Clean the data one more time - ensure we only select the columns we need
        available_cols = [col for col in feature_cols if col in df.columns]
        
        st.info(f"🔍 Final feature set: {available_cols}")
        
        # Create clean dataframe with only required columns (features + target, separate)
        all_cols = available_cols + [target_col]
        df_clean = df[all_cols].copy()
        
        # Ensure we have enough features
        if len(available_cols) < 3:
            st.error(f"❌ Insufficient features available: {len(available_cols)}. Need at least 3 features.")
            return None, None, None
        
        st.info(f"✅ Using {len(available_cols)} features for training")
        
        # Ensure no duplicate columns
        df_clean = df_clean.loc[:, ~df_clean.columns.duplicated()]
        
        # Replace any remaining infinities or extreme values
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.ffill().bfill()
        
        # Additional check for problematic values
        for col in available_cols:
            # Check for infinite values using pandas method with explicit conversion
            try:
                inf_count = df_clean[col].isin([np.inf, -np.inf]).sum()
                if inf_count > 0:
                    df_clean[col] = df_clean[col].replace([np.inf, -np.inf], df_clean[col].median())
            except Exception as e:
                # Fallback: replace any infinite values
                df_clean[col] = df_clean[col].replace([np.inf, -np.inf], df_clean[col].median())
            
            # Check for extremely large values (> 1e6 or < -1e6)
            try:
                extreme_count = (np.abs(df_clean[col]) > 1e6).sum()
                if extreme_count > 0:
                    median_val = df_clean[col].median()
                    std_val = df_clean[col].std()
                    upper_bound = median_val + 5 * std_val
                    lower_bound = median_val - 5 * std_val
                    df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            except Exception as e:
                # Fallback: clip values to reasonable bounds
                df_clean[col] = df_clean[col].clip(lower=-1e6, upper=1e6)
        
        # Final NaN check
        has_nan = df_clean.isna().any().any()
        if has_nan:
            for col in df_clean.columns:
                col_has_nan = df_clean[col].isna().any()
                if col_has_nan:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # Prepare features and target with explicit column selection
        features = df_clean[available_cols].values
        target = df_clean[target_col].values
        
        # Update feature_cols to only include available columns
        feature_cols = available_cols
        
        # Ensure target is 1D
        if len(target.shape) > 1:
            if target.shape[1] == 1:
                target = target.flatten()
            else:
                st.error(f"Target has unexpected shape: {target.shape}. Expected 1D array.")
                return None, None, None
        
        # Debug shapes with more details
        st.info(f"🔍 Data shapes - features: {features.shape}, target: {target.shape}")
        st.info(f"🔍 Feature columns used: {feature_cols}")
        
        # Additional validation
        if features.size == 0:
            st.error("Features array is empty")
            return None, None, None
        
        if target.size == 0:
            st.error("Target array is empty")
            return None, None, None
        
        # Validate data shapes and values
        if features.shape[0] != target.shape[0]:
            st.error(f"Feature and target shape mismatch: {features.shape[0]} vs {target.shape[0]}")
            return None, None, None
        
        if features.shape[0] < seq_len + 1:
            st.error(f"Insufficient data for sequence length {seq_len}. Need at least {seq_len + 1} rows, got {features.shape[0]}")
            return None, None, None
        
        # Check for any remaining problematic values in the arrays
        if not np.isfinite(features).all():
            st.error("Features contain non-finite values")
            return None, None, None
        
        if not np.isfinite(target).all():
            st.error("Target contains non-finite values")
            return None, None, None
        
        # Create sequences
        X, y = [], []
        for i in range(seq_len, len(features)):
            X.append(features[i-seq_len:i])
            y.append(target[i])
        
        X = np.array(X)
        y = np.array(y)
        
        # Debug sequence shapes
        st.info(f"🔍 Sequence shapes - X: {X.shape}, y: {y.shape}")
        
        # Additional validation to ensure X and y are properly aligned
        if len(X) != len(y):
            st.error(f"Sequence creation error: X has {len(X)} samples, y has {len(y)} samples")
            return None, None, None
        
        # Validate final shapes
        x_empty = (X.size == 0)
        y_empty = (y.size == 0) 
        if x_empty or y_empty:
            st.error("Generated dataset is empty")
            return None, None, None
        
        # Final check for finite values
        if not np.isfinite(X).all():
            st.error("Final X array contains non-finite values")
            return None, None, None
        
        if not np.isfinite(y).all():
            st.error("Final y array contains non-finite values")
            return None, None, None
        
        st.success(f"✅ Dataset created successfully: X shape {X.shape}, y shape {y.shape}")
        
        return X, y, feature_cols
        
    except Exception as e:
        st.error(f"Error in create_enhanced_dataset: {e}")
        import traceback
        st.code(traceback.format_exc())
        return None, None, None

# Enhanced prediction function - MAJOR FIX
def predict_future_prices(model, recent_data, scaler_X, scaler_y, seq_len=20, days=7):
    """Predict future prices with proper scaling and validation - FIXED VERSION"""
    model.eval()
    predictions = []
    prediction_data = recent_data.copy()  # This should be already scaled data
    
    # Get the original data range for validation
    original_min = scaler_y.data_min_[0] if hasattr(scaler_y, 'data_min_') else None
    original_max = scaler_y.data_max_[0] if hasattr(scaler_y, 'data_max_') else None
    
    for day in range(days):
        # Prepare input sequence (already scaled)
        input_seq = prediction_data[-seq_len:]
        input_tensor = torch.tensor(input_seq[np.newaxis, :, :], dtype=torch.float32)
        
        # Predict next value (output will be in scaled space)
        with torch.no_grad():
            pred_scaled = model(input_tensor).item()
        
        # Validate scaled prediction is within reasonable bounds
        if isinstance(scaler_y, MinMaxScaler):
            # For MinMaxScaler, predictions should be roughly in [0, 1] range
            # Allow some tolerance for extrapolation
            pred_scaled = np.clip(pred_scaled, -0.2, 1.2)
        elif isinstance(scaler_y, StandardScaler):
            # For StandardScaler, clip extreme values (beyond 3 std devs)
            pred_scaled = np.clip(pred_scaled, -3.0, 3.0)
        elif isinstance(scaler_y, RobustScaler):
            # For RobustScaler, clip extreme values
            pred_scaled = np.clip(pred_scaled, -3.0, 3.0)
        
        predictions.append(pred_scaled)
        
        # Update prediction data for next iteration
        # Since Close price is no longer in features, we just duplicate the last row
        # The technical indicators will naturally lag behind, which is realistic
        new_row = prediction_data[-1].copy()
        # No need to update any specific feature since Close is not in the feature set
        prediction_data = np.vstack([prediction_data, new_row])
    
    return np.array(predictions)  # Return scaled predictions

# Model evaluation metrics
def evaluate_model(y_true, y_pred):
    """Calculate comprehensive evaluation metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Protect against division by zero in MAPE calculation
    mask = y_true != 0
    if np.any(mask):
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = 0.0
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R²': r2,
        'MAPE': mape
    }

# Streamlit UI
st.set_page_config(page_title="📈 Advanced Stock Price Forecasting", layout="wide")
st.title("📈 Advanced LSTM Stock Price Forecasting with Sentiment Analysis")

# Hyperparameter optimization guide
with st.expander("🎯 Optimal Hyperparameter Guide", expanded=False):
    st.markdown("""
    ### 🏆 Recommended Settings for Best Performance:
    
    **For High Accuracy (Longer Training Time):**
    - **Sequence Length**: 30-40 days (captures monthly patterns)
    - **Hidden Size**: 128-256 (complex pattern recognition)
    - **Layers**: 3-4 (depth for learning complex relationships)
    - **Epochs**: 200-300 with early stopping
    - **Learning Rate**: 0.0003 (stable convergence)
    - **Dropout**: 0.2-0.3 (prevents overfitting)
    - **Batch Size**: 32 (balance between stability and speed)
    
    **For Quick Testing (Faster Training):**
    - **Sequence Length**: 20-25 days
    - **Hidden Size**: 64-128
    - **Layers**: 2-3
    - **Epochs**: 100-150
    - **Learning Rate**: 0.001
    - **Dropout**: 0.2
    - **Batch Size**: 64
    
    **📊 Key Insights:**
    - Higher sequence length = better long-term pattern recognition
    - Larger hidden size = more complex patterns but slower training
    - More layers = better feature extraction but risk of overfitting
    - Lower learning rate = more stable but slower convergence
    - RobustScaler is best for financial data with outliers
    """)

# Major fixes applied section
with st.expander("🔧 Recent Major Fixes Applied", expanded=False):
    st.markdown("""
    ### 🎯 Critical Issues Fixed:
    
    **1. Data Leakage Eliminated** ✅
    - Previously: Close price was used as both feature AND target
    - Now: Close price is ONLY the target, preventing data leakage
    - Impact: More realistic and accurate predictions
    
    **2. Consistent Scaling** ✅
    - Previously: Mixed scaler types (RobustScaler for X, MinMaxScaler for y)
    - Now: Same scaler type for both features and target
    - Impact: Proper inverse transformation and accurate price predictions
    
    **3. Enhanced Feature Set** ✅
    - Using technical indicators without including future price information
    - Features: Volume, RSI, MACD, Price Changes, Volatility, Sentiment
    - Target: Next day's Close price (properly isolated)
    
    **4. Improved Prediction Function** ✅
    - Fixed scaling issues in future price predictions
    - Proper inverse transformation of scaled predictions
    - Enhanced debugging and error handling
    
    **🎯 Expected Improvements:**
    - Predictions closer to actual stock prices
    - Lower validation loss (should be < 1000 for good performance)
    - Better R² scores (> 0.3 is fair, > 0.6 is good, > 0.8 is excellent)
    - More stable training convergence
    """)

st.markdown("""
This advanced tool uses:
- **Multi-feature LSTM** with attention mechanism
- **Technical indicators** (RSI, MACD, Bollinger Bands, etc.)
- **Enhanced sentiment analysis** using FinBERT
- **Real-time news** integration
- **Robust data cleaning** and outlier handling
- **Early stopping** to prevent overfitting
- **Fixed data leakage** for accurate predictions
""")

# Sidebar controls
st.sidebar.header("🎛️ Model Configuration")
ticker = st.sidebar.text_input("Stock Ticker", value="^NSEI", help="e.g., RELIANCE.NS, TCS.NS, TSLA, AAPL")

# Optimized hyperparameters with recommendations
st.sidebar.subheader("🎯 Optimal Settings (Recommended)")
seq_len = st.sidebar.slider("Sequence Length", 10, 60, 30, help="⭐ Recommended: 30-40 days for better pattern recognition")
hidden_size = st.sidebar.slider("LSTM Hidden Size", 32, 256, 128, step=16, help="⭐ Recommended: 128-256 for complex patterns")
num_layers = st.sidebar.slider("LSTM Layers", 1, 5, 3, help="⭐ Recommended: 3 layers for depth without overfitting")
epochs = st.sidebar.slider("Training Epochs", 50, 500, 200, step=25, help="⭐ Recommended: 200-300 epochs with early stopping")
learning_rate = st.sidebar.select_slider("Learning Rate", [0.0001, 0.0003, 0.0005, 0.001, 0.003, 0.005], value=0.0003, help="⭐ Recommended: 0.0003 for stable convergence")

# Advanced training options
st.sidebar.subheader("🔧 Advanced Options")
dropout_rate = st.sidebar.slider("Dropout Rate", 0.0, 0.5, 0.2, step=0.05, help="Prevents overfitting")
batch_size = st.sidebar.selectbox("Batch Size", [16, 32, 64, 128], index=1, help="⭐ Recommended: 32 for balance")
early_stopping = st.sidebar.checkbox("Early Stopping", value=True, help="Stop training when validation loss stops improving")
patience = st.sidebar.number_input("Early Stopping Patience", 10, 50, 20, help="Epochs to wait before stopping")

# Data source selection
data_source = st.radio("Data Source", ["Live News + Technical Analysis", "Technical Analysis Only"])

# Scaling method selection
scaling_method = st.sidebar.selectbox("Scaling Method", 
                                     ["RobustScaler (Recommended)", "StandardScaler", "MinMaxScaler"],
                                     help="⭐ RobustScaler handles outliers better for financial data")

# Main execution
if st.button("🚀 Run Advanced Forecast"):
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Step 1: Load sentiment models
        status_text.text("Loading sentiment analysis models...")
        progress_bar.progress(10)
        
        sentiment_models = load_sentiment_models()
        if not sentiment_models:
            st.error("Failed to load sentiment models")
            st.stop()
        
        # Step 2: Fetch stock data
        status_text.text("Fetching stock data and calculating technical indicators...")
        progress_bar.progress(20)
        
        df = get_enhanced_stock_data(ticker)
        if df.empty:
            st.error("❌ No stock data found. Please check the ticker symbol.")
            st.stop()
        
        st.info(f"✅ Loaded {len(df)} days of stock data")
        
        # Step 3: Sentiment analysis
        if data_source == "Live News + Technical Analysis":
            status_text.text("Fetching news and analyzing sentiment...")
            progress_bar.progress(30)
            
            news_texts = get_enhanced_news(ticker)
            if news_texts:
                sentiment_score, confidence, individual_scores = enhanced_sentiment_analysis(news_texts, sentiment_models)
                st.info(f"✅ Analyzed {len(news_texts)} news articles")
                st.info(f"📊 Overall Sentiment: {sentiment_score:.3f} (Confidence: {confidence:.3f})")
            else:
                sentiment_score, confidence = 0.0, 0.0
                st.warning("⚠️ No recent news found, using neutral sentiment")
        else:
            sentiment_score, confidence = 0.0, 1.0
        
        # Add sentiment to dataframe
        df['sentiment_score'] = float(sentiment_score)
        df['sentiment_confidence'] = float(confidence)
        
        # Step 4: Prepare data for training
        status_text.text("Preparing training data with robust cleaning...")
        progress_bar.progress(40)
        
        # Check if we have enough data
        if len(df) < seq_len + 50:
            st.error(f"❌ Need at least {seq_len + 50} days of data. Current: {len(df)} days")
            st.stop()
        
        try:
            st.info("Creating enhanced dataset...")
            X, y, feature_names = create_enhanced_dataset(df, seq_len)
            if X is None:
                st.error("Failed to create dataset")
                st.stop()
        except Exception as dataset_error:
            import traceback
            st.error(f"Error creating dataset: {dataset_error}")
            st.error("Full traceback:")
            st.code(traceback.format_exc())
            st.stop()
        
        # Scale the data with enhanced error handling and method selection
        try:
            # Choose scaler based on user selection - FIXED: Use same scaler type for consistency
            if scaling_method == "RobustScaler (Recommended)":
                scaler_X = RobustScaler()
                scaler_y = RobustScaler()
            elif scaling_method == "StandardScaler":
                scaler_X = StandardScaler()
                scaler_y = StandardScaler()  # FIXED: Use same scaler type
            else:  # MinMaxScaler
                scaler_X = MinMaxScaler()
                scaler_y = MinMaxScaler()
            
            # Reshape X for scaling: (samples * timesteps, features) -> scale -> reshape back
            n_samples, n_timesteps, n_features = X.shape
            X_reshaped = X.reshape(-1, n_features)
            
            # Additional check before scaling
            if not np.isfinite(X_reshaped).all():
                st.error("Data contains non-finite values before scaling")
                st.stop()
            
            X_scaled_reshaped = scaler_X.fit_transform(X_reshaped)
            X_scaled = X_scaled_reshaped.reshape(n_samples, n_timesteps, n_features)
            
            # Scale y (target values) - CRITICAL FIX: Ensure proper scaling
            if not np.isfinite(y).all():
                st.error("Target values contain non-finite values before scaling")
                st.stop()
            
            # Show original target stats for debugging
            st.info(f"🔍 Original target stats - Min: {y.min():.2f}, Max: {y.max():.2f}, Mean: {y.mean():.2f}")
            
            y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()
            
            # Show scaled target stats for debugging
            st.info(f"🔍 Scaled target stats - Min: {y_scaled.min():.4f}, Max: {y_scaled.max():.4f}, Mean: {y_scaled.mean():.4f}")
            
            # Final check after scaling
            if not np.isfinite(X_scaled).all():
                st.error("Scaled features contain non-finite values")
                st.stop()
            
            if not np.isfinite(y_scaled).all():
                st.error("Scaled target contains non-finite values")
                st.stop()
            
            st.info(f"✅ Data scaled successfully using {scaling_method}: X_scaled shape {X_scaled.shape}, y_scaled shape {y_scaled.shape}")
            
        except Exception as e:
            st.error(f"Error during data scaling: {e}")
            st.error("Try using RobustScaler which is more resilient to outliers")
            st.stop()
        
        # Train-test split with validation
        split_idx = int(len(X_scaled) * 0.8)
        if split_idx < 10:  # Ensure minimum training data
            st.error("Insufficient data for train-test split")
            st.stop()
            
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y_scaled[:split_idx], y_scaled[split_idx:]
        
        # Validate split
        if len(X_train) == 0 or len(X_test) == 0:
            st.error("Train-test split resulted in empty datasets")
            st.stop()
        
        # Ensure X and y have matching first dimensions after split
        if len(X_train) != len(y_train):
            min_train_len = min(len(X_train), len(y_train))
            X_train = X_train[:min_train_len]
            y_train = y_train[:min_train_len]
            st.warning(f"⚠️ Adjusted training data to match dimensions: {min_train_len} samples")
        
        if len(X_test) != len(y_test):
            min_test_len = min(len(X_test), len(y_test))
            X_test = X_test[:min_test_len]
            y_test = y_test[:min_test_len]
            st.warning(f"⚠️ Adjusted test data to match dimensions: {min_test_len} samples")
        
        st.info(f"✅ Data split: Training samples {len(X_train)}, Test samples {len(X_test)}")
        
        # Convert to tensors with error handling
        try:
            X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
            X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
            y_test_tensor = torch.tensor(y_test, dtype=torch.float32)
            
            # Check for NaN in tensors
            if torch.isnan(X_train_tensor).any() or torch.isnan(y_train_tensor).any():
                st.error("Training tensors contain NaN values")
                st.stop()
            
            if torch.isnan(X_test_tensor).any() or torch.isnan(y_test_tensor).any():
                st.error("Test tensors contain NaN values")
                st.stop()
                
        except Exception as e:
            st.error(f"Error converting to tensors: {e}")
            st.stop()
        
        # Step 5: Train the model with enhanced training loop
        status_text.text("Training LSTM model with optimized settings...")
        progress_bar.progress(50)
        
        # Model initialization with validation
        input_size = X.shape[2]  # Number of features
        st.info(f"🏗️ Initializing LSTM model with {input_size} input features")
        
        model = AttentionLSTM(input_size=input_size, hidden_size=hidden_size, 
                             num_layers=num_layers, dropout=dropout_rate)
        
        # FIXED: Better model initialization
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        torch.nn.init.xavier_uniform_(param.data)
                    elif 'weight_hh' in name:
                        torch.nn.init.orthogonal_(param.data)
                    elif 'bias' in name:
                        param.data.fill_(0)
        
        model.apply(init_weights)
        st.info("🔧 Applied Xavier/Orthogonal weight initialization")
        
        # Display model architecture
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        st.info(f"🔧 Model architecture: {total_params:,} total parameters ({trainable_params:,} trainable)")
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.7, min_lr=1e-6)
        
        # Early stopping setup
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        # Training loop with early stopping
        train_losses = []
        val_losses = []
        
        st.info(f"🎯 Training with: {hidden_size} hidden units, {num_layers} layers, {dropout_rate:.2f} dropout, LR: {learning_rate}")
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_output = model(X_train_tensor)
            
            # Debug shapes on first epoch
            if epoch == 0:
                st.info(f"🔍 Model output shape: {train_output.shape}")
                st.info(f"🔍 Target tensor shape: {y_train_tensor.shape}")
                st.info(f"🔍 Model output squeezed shape: {train_output.squeeze().shape}")
            
            # Ensure shapes match for loss calculation
            train_output_squeezed = train_output.squeeze()
            if train_output_squeezed.shape != y_train_tensor.shape:
                if len(train_output_squeezed.shape) == 1 and len(y_train_tensor.shape) == 1:
                    # If both are 1D but different lengths, this is the main issue
                    min_len = min(len(train_output_squeezed), len(y_train_tensor))
                    train_output_squeezed = train_output_squeezed[:min_len]
                    y_train_adjusted = y_train_tensor[:min_len]
                    if epoch == 0:
                        st.warning(f"⚠️ Adjusted tensor shapes to match: {train_output_squeezed.shape} and {y_train_adjusted.shape}")
                else:
                    st.error(f"❌ Cannot resolve shape mismatch: {train_output_squeezed.shape} vs {y_train_tensor.shape}")
                    st.stop()
            else:
                y_train_adjusted = y_train_tensor
            
            train_loss = criterion(train_output_squeezed, y_train_adjusted)
            
            optimizer.zero_grad()
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_output = model(X_test_tensor)
                val_output_squeezed = val_output.squeeze()
                
                # Apply same adjustment to validation if needed
                if val_output_squeezed.shape != y_test_tensor.shape:
                    if len(val_output_squeezed.shape) == 1 and len(y_test_tensor.shape) == 1:
                        min_len = min(len(val_output_squeezed), len(y_test_tensor))
                        val_output_squeezed = val_output_squeezed[:min_len]
                        y_test_adjusted = y_test_tensor[:min_len]
                    else:
                        y_test_adjusted = y_test_tensor
                else:
                    y_test_adjusted = y_test_tensor
                
                val_loss = criterion(val_output_squeezed, y_test_adjusted)
            
            scheduler.step(val_loss)
            
            train_losses.append(train_loss.item())
            val_losses.append(val_loss.item())
            
            # Early stopping logic
            if early_stopping:
                if val_loss.item() < best_val_loss:
                    best_val_loss = val_loss.item()
                    patience_counter = 0
                    best_model_state = model.state_dict().copy()
                else:
                    patience_counter += 1
                    
                if patience_counter >= patience:
                    st.info(f"🛑 Early stopping at epoch {epoch+1}. Best validation loss: {best_val_loss:.6f}")
                    model.load_state_dict(best_model_state)
                    break
            
            if epoch % 20 == 0 or epoch == epochs - 1:
                progress_bar.progress(50 + int(40 * epoch / epochs))
                st.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss.item():.6f}, Val Loss: {val_loss.item():.6f}")
                
                # VALIDATION: Check if training is progressing properly
                if epoch > 50:  # After some training
                    if val_loss.item() > 10.0:  # Very high loss
                        st.warning(f"⚠️ High validation loss ({val_loss.item():.4f}) detected at epoch {epoch+1}")
                        if epoch > 100:
                            st.warning("Consider stopping and trying different hyperparameters")
                    
                    # Check for NaN losses
                    if np.isnan(train_loss.item()) or np.isnan(val_loss.item()):
                        st.error("❌ NaN loss detected - stopping training")
                        break
                
                # Show learning rate
                current_lr = optimizer.param_groups[0]['lr']
                if current_lr != learning_rate:
                    st.info(f"📉 Learning rate reduced to: {current_lr:.6f}")
                status_text.text(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss.item():.6f}, Val Loss: {val_loss.item():.6f}")
        
        # Step 6: Evaluate model
        status_text.text("Evaluating model performance...")
        progress_bar.progress(90)
        
        model.eval()
        with torch.no_grad():
            train_pred = model(X_train_tensor).squeeze().numpy()
            test_pred = model(X_test_tensor).squeeze().numpy()
        
        # Inverse transform predictions - ENHANCED WITH DEBUGGING
        train_pred_rescaled = scaler_y.inverse_transform(train_pred.reshape(-1, 1)).flatten()
        test_pred_rescaled = scaler_y.inverse_transform(test_pred.reshape(-1, 1)).flatten()
        train_actual_rescaled = scaler_y.inverse_transform(y_train.reshape(-1, 1)).flatten()
        test_actual_rescaled = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()
        
        # Debug inverse transformation
        st.info(f"🔍 Inverse transform check:")
        st.info(f"   • Test predictions (scaled): {test_pred[:5]} -> (rescaled): {test_pred_rescaled[:5]}")
        st.info(f"   • Test actual (original): {test_actual_rescaled[:5]}")
        st.info(f"   • Prediction range: {test_pred_rescaled.min():.2f} to {test_pred_rescaled.max():.2f}")
        st.info(f"   • Actual range: {test_actual_rescaled.min():.2f} to {test_actual_rescaled.max():.2f}")
        
        # Calculate metrics
        train_metrics = evaluate_model(train_actual_rescaled, train_pred_rescaled)
        test_metrics = evaluate_model(test_actual_rescaled, test_pred_rescaled)
        
        # Step 7: Future predictions
        status_text.text("Generating future predictions...")
        progress_bar.progress(95)
        
        try:
            # Use the most recent scaled data for predictions
            # X_scaled has shape (n_samples, seq_len, n_features)
            # We need the most recent sequence, which is the last sample
            recent_data = X_scaled[-1]  # Shape: (seq_len, n_features)
            
            # FIXED: Pass both scalers and get scaled predictions
            future_predictions_scaled = predict_future_prices(model, recent_data, scaler_X, scaler_y, seq_len, 7)
            
            # FIXED: Properly inverse transform the scaled predictions
            future_predictions = scaler_y.inverse_transform(future_predictions_scaled.reshape(-1, 1)).flatten()
            
            # VALIDATION: Check if predictions are reasonable
            current_price = df['Close'].iloc[-1]
            pred_min, pred_max = future_predictions.min(), future_predictions.max()
            
            # Check for unrealistic predictions
            if pred_max < current_price * 0.5 or pred_min > current_price * 2.0:
                st.warning("⚠️ PREDICTION WARNING: Future predictions seem unrealistic!")
                st.warning(f"Current price: {current_price:.2f}, Predicted range: {pred_min:.2f} - {pred_max:.2f}")
                st.warning("This may indicate:")
                st.warning("- Model didn't train properly (check loss values)")
                st.warning("- Insufficient training data")
                st.warning("- Try different hyperparameters")
                
                # Show scaled prediction values for debugging
                st.info(f"🔍 Scaled predictions: {future_predictions_scaled.min():.4f} to {future_predictions_scaled.max():.4f}")
                
                # If predictions are extremely off, use a simple fallback
                if pred_max < current_price * 0.3:
                    st.error("🚨 Predictions are extremely low - using fallback method")
                    # Simple trend-based fallback
                    recent_trend = df['Close'].tail(7).pct_change().mean()
                    future_predictions = [current_price * (1 + recent_trend * i) for i in range(1, 8)]
                    future_predictions = np.array(future_predictions)
                    st.info(f"📈 Using trend-based fallback: {recent_trend:.4f} daily change")
            
            # Create future dates (business days only)
            last_date = pd.to_datetime(df['Date'].iloc[-1])
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7, freq='B')
            
            st.info(f"✅ Generated {len(future_predictions)} future predictions")
            st.info(f"🔍 Future prediction range: {future_predictions.min():.2f} to {future_predictions.max():.2f}")
            st.info(f"📊 Current price: {current_price:.2f} | Prediction vs Current: {((future_predictions.mean()/current_price - 1) * 100):+.2f}%")
            
        except Exception as e:
            st.error(f"Error generating future predictions: {e}")
            import traceback
            st.error("Full traceback:")
            st.code(traceback.format_exc())
            # Create dummy predictions as fallback
            future_predictions = np.full(7, df['Close'].iloc[-1])
            last_date = pd.to_datetime(df['Date'].iloc[-1])
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7, freq='B')
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        # Display results with error handling
        try:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Model Performance")
                metrics_df = pd.DataFrame({
                    'Metric': ['MAE', 'RMSE', 'R²', 'MAPE (%)'],
                    'Training': [f"{train_metrics['MAE']:.2f}", f"{train_metrics['RMSE']:.2f}", 
                               f"{train_metrics['R²']:.4f}", f"{train_metrics['MAPE']:.2f}"],
                    'Testing': [f"{test_metrics['MAE']:.2f}", f"{test_metrics['RMSE']:.2f}", 
                              f"{test_metrics['R²']:.4f}", f"{test_metrics['MAPE']:.2f}"]
                })
                st.dataframe(metrics_df)
                
                # Performance interpretation
                st.subheader("🎯 Performance Analysis")
                
                # Analyze R² score
                test_r2 = test_metrics['R²']
                if test_r2 > 0.8:
                    r2_status = "🎉 Excellent"
                    r2_color = "green"
                elif test_r2 > 0.6:
                    r2_status = "✅ Good"  
                    r2_color = "blue"
                elif test_r2 > 0.3:
                    r2_status = "⚠️ Fair"
                    r2_color = "orange"
                else:
                    r2_status = "❌ Poor"
                    r2_color = "red"
                
                st.markdown(f"**R² Score**: :{r2_color}[{r2_status} ({test_r2:.4f})]")
                
                # Analyze MAPE
                test_mape = test_metrics['MAPE']
                if test_mape < 5:
                    mape_status = "🎉 Excellent"
                    mape_color = "green"
                elif test_mape < 10:
                    mape_status = "✅ Good"
                    mape_color = "blue"
                elif test_mape < 20:
                    mape_status = "⚠️ Fair"
                    mape_color = "orange"
                else:
                    mape_status = "❌ Poor"
                    mape_color = "red"
                
                st.markdown(f"**MAPE**: :{mape_color}[{mape_status} ({test_mape:.2f}%)]")
                
                # Loss analysis
                final_train_loss = train_losses[-1]
                final_val_loss = val_losses[-1]
                
                if final_val_loss > final_train_loss * 2:
                    st.warning("⚠️ High validation loss suggests overfitting. Try:")
                    st.markdown("- Increase dropout rate (0.3-0.5)")
                    st.markdown("- Reduce model complexity (fewer layers/units)")
                    st.markdown("- Use more training data")
                elif final_val_loss > 1000:
                    st.warning("⚠️ Very high loss values suggest:")
                    st.markdown("- Lower learning rate (try 0.0001)")
                    st.markdown("- Longer sequence length (30-40)")
                    st.markdown("- Different scaling method")
                elif abs(final_val_loss - final_train_loss) < final_train_loss * 0.1:
                    st.success("✅ Good training convergence!")
            
            with col2:
                st.subheader("📈 Future Predictions")
                future_df = pd.DataFrame({
                    'Date': future_dates,
                    'Predicted Price': future_predictions
                })
                st.dataframe(future_df)
                
                # Add prediction confidence analysis
                st.subheader("🔮 Prediction Confidence")
                price_volatility = df['Close'].pct_change().std() * 100
                
                if price_volatility < 2:
                    conf_level = "🎯 High Confidence"
                    conf_color = "green"
                elif price_volatility < 5:
                    conf_level = "⚖️ Medium Confidence"
                    conf_color = "blue"  
                else:
                    conf_level = "⚠️ Low Confidence"
                    conf_color = "orange"
                
                st.markdown(f"**Market Volatility**: :{conf_color}[{conf_level} ({price_volatility:.2f}%)]")
                st.markdown(f"**Model R²**: {test_r2:.4f}")
                
                if test_r2 > 0.6 and price_volatility < 5:
                    st.success("✅ Reliable predictions expected")
                elif test_r2 > 0.3:
                    st.info("ℹ️ Moderate prediction reliability")
                else:
                    st.warning("⚠️ Predictions may be unreliable")
            
            # Plotting with error handling
            st.subheader("📈 Price Prediction Visualization")
            
            try:
                fig = make_subplots(rows=2, cols=1, 
                                   subplot_titles=('Historical Prices vs Predictions', 'Future Predictions'),
                                   vertical_spacing=0.1)
                
                # Historical data
                historical_dates = pd.to_datetime(df['Date'].iloc[seq_len:])
                test_start_idx = len(historical_dates) - len(test_actual_rescaled)
                
                if test_start_idx >= 0:
                    test_dates = historical_dates[test_start_idx:]
                    
                    fig.add_trace(go.Scatter(x=test_dates, y=test_actual_rescaled,
                                            mode='lines', name='Actual (Test)', line=dict(color='blue')), row=1, col=1)
                    fig.add_trace(go.Scatter(x=test_dates, y=test_pred_rescaled,
                                            mode='lines', name='Predicted (Test)', line=dict(color='red')), row=1, col=1)
                
                # Future predictions
                fig.add_trace(go.Scatter(x=future_dates, y=future_predictions,
                                        mode='lines+markers', name='Future Predictions', 
                                        line=dict(color='green', width=3)), row=2, col=1)
                
                fig.update_layout(height=800, showlegend=True)
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as plot_error:
                st.warning(f"Error creating plots: {plot_error}")
                # Fallback to simple line chart
                st.line_chart(pd.DataFrame({
                    'Actual': test_actual_rescaled,
                    'Predicted': test_pred_rescaled
                }))
            
            # Training loss plot
            st.subheader("📉 Training Progress")
            try:
                loss_fig = go.Figure()
                loss_fig.add_trace(go.Scatter(y=train_losses, name='Training Loss', line=dict(color='blue')))
                loss_fig.add_trace(go.Scatter(y=val_losses, name='Validation Loss', line=dict(color='red')))
                loss_fig.update_layout(title='Training and Validation Loss', xaxis_title='Epoch', yaxis_title='Loss')
                st.plotly_chart(loss_fig, use_container_width=True)
            except Exception as loss_plot_error:
                st.warning(f"Error creating loss plot: {loss_plot_error}")
                st.line_chart(pd.DataFrame({
                    'Training Loss': train_losses,
                    'Validation Loss': val_losses
                }))
            
            # Download results
            try:
                historical_dates_test = pd.to_datetime(df['Date'].iloc[seq_len + split_idx:])
                
                results_df = pd.concat([
                    pd.DataFrame({'Date': historical_dates_test, 'Type': 'Actual', 'Price': test_actual_rescaled}),
                    pd.DataFrame({'Date': historical_dates_test, 'Type': 'Predicted', 'Price': test_pred_rescaled}),
                    pd.DataFrame({'Date': future_dates, 'Type': 'Future', 'Price': future_predictions})
                ], ignore_index=True)
                
                st.download_button(
                    "⬇️ Download Results",
                    results_df.to_csv(index=False),
                    file_name=f"{ticker}_forecast_results.csv",
                    mime="text/csv"
                )
            except Exception as download_error:
                st.warning(f"Error preparing download: {download_error}")
                
        except Exception as display_error:
            st.error(f"Error displaying results: {display_error}")
            st.write("Model training completed, but there was an issue displaying results.")
        
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.error("Please check your inputs and try again.")

else:
    st.info("👆 Configure your parameters and click 'Run Advanced Forecast' to start the analysis.")
    
    # Show sample data info
    st.subheader("📋 Sample Usage")
    st.markdown("""
    **Popular Indian Stock Tickers:**
    - `^NSEI` - Nifty 50 Index
    - `RELIANCE.NS` - Reliance Industries
    - `TCS.NS` - Tata Consultancy Services
    - `INFY.NS` - Infosys
    - `HDFC.NS` - HDFC Bank
    
    **International Stocks:**
    - `TSLA` - Tesla
    - `AAPL` - Apple
    - `GOOGL` - Alphabet (Google)
    - `MSFT` - Microsoft
    """)