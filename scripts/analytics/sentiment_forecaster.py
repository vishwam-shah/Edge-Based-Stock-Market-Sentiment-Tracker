# scripts/analytics/sentiment_forecaster.py

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def forecast_sentiment_trend(series: pd.Series, steps:int=7, order=(2,1,2)):
    if len(series) < (order[0]+order[2]+1):
        raise ValueError("Not enough data for ARIMA fitting")

    model = ARIMA(series, order=order)
    fitted = model.fit()
    return fitted.forecast(steps=steps)
