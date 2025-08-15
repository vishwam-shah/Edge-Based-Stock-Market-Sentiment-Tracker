import sys
import os
sys.path.append(os.path.abspath("."))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from app.model.sentiment_model import FinBERTSentimentAnalyzer
from app.db.logger import log_lstm_prediction
import matplotlib.pyplot as plt

st.set_page_config(page_title="📈 LSTM Forecast", layout="wide")
st.title("📈 LSTM Price Forecast with Sentiment")
st.markdown("Upload financial time series data and forecast future prices using LSTM with sentiment analysis enrichment.")

# Load FinBERT
try:
    model = FinBERTSentimentAnalyzer()
except Exception as e:
    st.error(f"❌ Could not load FinBERT: {e}")
    st.stop()

# Upload CSV
uploaded_file = st.file_uploader("📄 Upload CSV with 'date', 'price', 'headline'", type=["csv"])

# Parameters
look_back = st.slider("🔢 Lookback Window (days)", 5, 60, 30)
epochs = st.slider("🧠 Training Epochs", 5, 50, 20)
future_days = st.slider("🔮 Predict Future Days", 1, 30, 7)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        if not {'date', 'price', 'headline'}.issubset(df.columns):
            st.error("CSV must contain 'date', 'price', and 'headline' columns.")
            st.stop()

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")
        df["sentiment"] = model.predict(df["headline"].astype(str).tolist())
        sentiment_map = {"negative": -1, "neutral": 0, "positive": 1}
        df["sentiment_score"] = df["sentiment"].map(sentiment_map)

        st.success(f"✅ Data loaded with {len(df)} records.")

        # Normalize price
        scaler = MinMaxScaler()
        df["scaled_price"] = scaler.fit_transform(df["price"].values.reshape(-1, 1))

        # Create sequence data
        def create_dataset(data, sentiments, look_back):
            X, y = [], []
            for i in range(look_back, len(data)):
                sequence = np.hstack([
                    data[i-look_back:i],
                    sentiments[i-look_back:i]
                ])
                X.append(sequence)
                y.append(data[i])
            return np.array(X), np.array(y)

        X, y = create_dataset(
            df["scaled_price"].values.reshape(-1, 1),
            df["sentiment_score"].values.reshape(-1, 1),
            look_back
        )

        X = X.reshape(X.shape[0], look_back, 2)

        # Train-test split
        split = int(0.8 * len(X))
        X_train, y_train = X[:split], y[:split]
        X_test, y_test = X[split:], y[split:]

        # Build LSTM
        model_lstm = Sequential()
        model_lstm.add(LSTM(50, return_sequences=False, input_shape=(look_back, 2)))
        model_lstm.add(Dense(1))
        model_lstm.compile(optimizer="adam", loss="mse")

        st.info("📊 Training model...")
        with st.spinner("Training LSTM model..."):
            model_lstm.fit(X_train, y_train, epochs=epochs, batch_size=8, verbose=0)

        # Predictions
        preds_scaled = model_lstm.predict(X_test)
        preds = scaler.inverse_transform(preds_scaled)
        actual = scaler.inverse_transform(y_test.reshape(-1, 1))

        # Plot results
        st.subheader("📉 Price Forecast vs Actual")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(actual, label="Actual")
        ax.plot(preds, label="Predicted")
        ax.set_title("LSTM Forecast vs Actual")
        ax.legend()
        st.pyplot(fig)

        # Future prediction
        st.subheader(f"🔮 Predicting next {future_days} days")
        last_seq = X[-1]

        future_preds = []
        for _ in range(future_days):
            next_pred = model_lstm.predict(last_seq.reshape(1, look_back, 2))[0][0]
            future_preds.append(next_pred)
            next_sentiment = 0  # Neutral for future
            next_seq = np.vstack([last_seq[1:], [next_pred, next_sentiment]])
            last_seq = next_seq

        future_prices = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1)).flatten()
        future_dates = pd.date_range(start=df["date"].iloc[-1] + pd.Timedelta(days=1), periods=future_days)

        future_df = pd.DataFrame({
            "Date": future_dates,
            "Predicted Price": future_prices
        })

        st.dataframe(future_df)
        st.line_chart(future_df.set_index("Date"))

        # Log predictions to MongoDB
        st.subheader("📊 Logging Predictions")
        symbol = st.text_input("💰 Enter Stock Symbol (e.g., AAPL, MSFT)", value="UNKNOWN")
        
        if st.button("💾 Save Predictions to Database"):
            try:
                # Calculate metrics
                mse = np.mean((actual.flatten() - preds.flatten()) ** 2)
                mae = np.mean(np.abs(actual.flatten() - preds.flatten()))
                rmse = np.sqrt(mse)
                
                # Log each future prediction
                logged_count = 0
                for i, (date, price) in enumerate(zip(future_dates, future_prices)):
                    prediction_data = {
                        "symbol": symbol.upper(),
                        "prediction_type": "price",
                        "predicted_price": float(price),
                        "predicted_direction": "up" if price > df["price"].iloc[-1] else "down" if price < df["price"].iloc[-1] else "stable",
                        "confidence": max(0.6, 1.0 - (rmse / df["price"].mean())),  # Confidence based on RMSE
                        "prediction_horizon": i + 1,
                        "model_version": f"LSTM_lookback_{look_back}_epochs_{epochs}",
                        "features_used": ["price_history", "sentiment_score"],
                        "market_data": {
                            "last_price": float(df["price"].iloc[-1]),
                            "price_range": [float(df["price"].min()), float(df["price"].max())],
                            "data_points": len(df),
                            "sentiment_distribution": df["sentiment"].value_counts().to_dict()
                        },
                        "accuracy_metrics": {
                            "mse": float(mse),
                            "mae": float(mae),
                            "rmse": float(rmse),
                            "test_samples": len(actual)
                        },
                        "prediction_date": datetime.utcnow(),
                        "target_date": date
                    }
                    
                    success = log_lstm_prediction(prediction_data)
                    if success:
                        logged_count += 1
                
                if logged_count > 0:
                    st.success(f"✅ Successfully logged {logged_count} LSTM predictions to MongoDB")
                else:
                    st.warning("⚠️ Failed to log predictions to MongoDB")
                    
            except Exception as e:
                st.error(f"❌ Error logging predictions: {e}")

    except Exception as e:
        st.error(f"❌ Error during forecasting: {e}")
else:
    st.info("📥 Upload CSV to begin.")
