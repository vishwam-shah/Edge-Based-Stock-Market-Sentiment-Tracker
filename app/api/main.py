from fastapi import FastAPI
from app.model.sentiment_model import FinBERTSentimentAnalyzer
from app.schemas.request_schema import TextInput
from app.db.logger import log_prediction, get_logs

app = FastAPI(title="Sentiment API", version="1.0.0")
model = FinBERTSentimentAnalyzer()

@app.get("/")
def root():
    return {"status": "OK", "message": "Welcome to the Sentiment Tracker API"}

@app.post("/analyze")
def analyze(input_data: TextInput):
    predictions = model.predict(input_data.texts)
    
    for text, sentiment in zip(input_data.texts, predictions):
        log_prediction(text, sentiment, source="api")

    return {"results": list(zip(input_data.texts, predictions))}

@app.get("/logs")
def get_recent_logs():
    logs = get_logs()
    for l in logs:
        l["_id"] = str(l["_id"])  # Make ObjectId JSON serializable
    return {"logs": logs}
