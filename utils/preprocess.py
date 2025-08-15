from transformers import BertTokenizer

# Move tokenizer loading outside the function so it's not reloaded every time
tokenizer = BertTokenizer.from_pretrained("yiyanghkust/finbert-tone")

def preprocess_headlines(headlines):
    if isinstance(headlines, str):
        headlines = [headlines]  # ensure input is list[str]
    return tokenizer(headlines, padding=True, truncation=True, max_length=128, return_tensors="pt")
