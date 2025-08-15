import pandas as pd
import torch
import warnings
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset, ClassLabel
import os

# Check library versions for compatibility
import transformers
try:
    import accelerate
    print(f"Transformers version: {transformers.__version__}")
    print(f"Accelerate version: {accelerate.__version__}")
except ImportError:
    print("Accelerate not installed, installing...")
    os.system("pip install accelerate")

# Set environment variables to avoid accelerate issues
os.environ["ACCELERATE_USE_FSDP"] = "0"
os.environ["ACCELERATE_USE_DEEPSPEED"] = "0"

# Patch for accelerate compatibility issue
try:
    from accelerate import Accelerator
    original_init = Accelerator.__init__
    
    def patched_init(self, *args, **kwargs):
        # Remove the problematic dispatch_batches argument if it exists
        kwargs.pop('dispatch_batches', None)
        return original_init(self, *args, **kwargs)
    
    Accelerator.__init__ = patched_init
    print("Applied compatibility patch for Accelerator")
except Exception as e:
    print(f"Could not apply Accelerator patch: {e}")
    print("Continuing without patch...")

# Suppress warnings
warnings.filterwarnings("ignore", message=".*pin_memory.*")
warnings.filterwarnings("ignore", message=".*resume_download.*")

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Step 1: Load and validate data
try:
    df = pd.read_csv("enhanced_financial_sentiment_dataset.csv")
    print(f"Dataset loaded successfully. Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Check for required columns
    if 'text' not in df.columns or 'label' not in df.columns:
        print("Warning: Expected columns 'text' and 'label' not found!")
        print("Available columns:", df.columns.tolist())
    
    # Display label distribution
    print("Original label distribution:")
    print(df['label'].value_counts())
    
    # Remove any null values
    df = df.dropna(subset=['text', 'label'])
    print(f"After removing nulls: {df.shape}")
    
except FileNotFoundError:
    print("Error: enhanced_financial_sentiment_dataset.csv not found in current directory")
    exit(1)

# Step 2: Encode labels
label_encoder = LabelEncoder()
df["encoded_label"] = label_encoder.fit_transform(df["label"])
print(f"Label mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

# Ensure we have the right number of labels
num_labels = len(label_encoder.classes_)
print(f"Number of unique labels: {num_labels}")

# Step 3: Stratified split using sklearn BEFORE creating HuggingFace dataset
print("Performing stratified train-test split...")
train_df, eval_df = train_test_split(
    df[['text', 'encoded_label']], 
    test_size=0.2, 
    stratify=df['encoded_label'], 
    random_state=42
)

print(f"Train size: {len(train_df)}, Eval size: {len(eval_df)}")

# Step 4: Load tokenizer and model
model_name = "yiyanghkust/finbert-tone"
print(f"Loading model: {model_name}")

try:
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=num_labels,
        ignore_mismatched_sizes=True  # In case of label mismatch
    )
    model.to(device)
    print("Model and tokenizer loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Step 5: Enhanced tokenization function
def tokenize(batch):
    return tokenizer(
        batch["text"], 
        padding="max_length", 
        truncation=True, 
        max_length=128,
        return_tensors="pt" if len(batch["text"]) == 1 else None
    )

# Step 6: Prepare HuggingFace Datasets from the split DataFrames
print("Preparing datasets...")
train_dataset = Dataset.from_pandas(train_df.rename(columns={'encoded_label': 'label'}))
eval_dataset = Dataset.from_pandas(eval_df.rename(columns={'encoded_label': 'label'}))

# Tokenize datasets
train_dataset = train_dataset.map(tokenize, batched=True)
eval_dataset = eval_dataset.map(tokenize, batched=True)

# Set format
train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
eval_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

print(f"Final train size: {len(train_dataset)}, eval size: {len(eval_dataset)}")

# Step 7: Define metrics computation
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='weighted')
    accuracy = accuracy_score(labels, predictions)
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

# Step 8: Enhanced training arguments (FIXED for compatibility)
training_args = TrainingArguments(
    output_dir="./finbert-finetuned",
    evaluation_strategy="steps",  # CHANGED: eval_strategy -> evaluation_strategy
    eval_steps=100,  # Evaluate every 100 steps
    save_strategy="steps",
    save_steps=100,
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    warmup_steps=100,  # Increased warmup
    weight_decay=0.01,
    learning_rate=2e-5,  # Explicitly set learning rate
    logging_dir="./logs",
    logging_steps=50,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1",  # Use F1 instead of loss
    greater_is_better=True,  # Higher F1 is better
    dataloader_pin_memory=False,
    report_to="none",  # Disable wandb/tensorboard if not needed
    seed=42,  # For reproducibility
    # Remove accelerate-specific parameters that might cause issues
    dataloader_num_workers=0,  # Disable multiprocessing to avoid accelerate issues
)

# Step 9: Create trainer with simplified configuration to avoid accelerate issues
try:
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,  # Add tokenizer to trainer
    )
    print("Trainer created successfully")
except Exception as e:
    print(f"Error creating trainer with accelerate: {e}")
    print("Trying alternative approach with no_cuda=True...")
    
    # Try with simplified training arguments
    simple_training_args = TrainingArguments(
        output_dir="./finbert-finetuned",
        evaluation_strategy="epoch",  # Simplify to epoch-based evaluation
        num_train_epochs=3,
        per_device_train_batch_size=4,  # Reduce batch size
        per_device_eval_batch_size=4,
        learning_rate=2e-5,
        save_total_limit=2,
        logging_steps=50,
        seed=42,
        no_cuda=device.type == "cpu",  # Explicitly set based on device
        report_to="none",
    )
    
    trainer = Trainer(
        model=model,
        args=simple_training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer,
    )

# Step 10: Train with error handling
print("Starting training...")
try:
    trainer.train()
    print("Training completed successfully!")
except Exception as e:
    print(f"Training failed: {e}")
    exit(1)

# Step 11: Evaluate the model
print("Evaluating model...")
eval_results = trainer.evaluate()
print("Evaluation Results:")
for key, value in eval_results.items():
    print(f"{key}: {value:.4f}")

# Step 12: Save model and tokenizer
print("Saving model...")
trainer.save_model("./finbert-finetuned")
tokenizer.save_pretrained("./finbert-finetuned")

# Save label encoder for later use
import pickle
with open("./finbert-finetuned/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)

print("Model saved successfully!")

# Step 13: Test predictions on sample data
print("\nTesting model on sample predictions...")
sample_texts = [
    "The stock crashed dramatically after earnings",
    "Strong quarterly results exceeded expectations",
    "The market remains stable with mixed signals",
    "Massive selloff in tech stocks today",
    "Record-breaking profits announced by the company"
]

# Load the saved model for testing
model_path = "./finbert-finetuned"
test_tokenizer = BertTokenizer.from_pretrained(model_path)
test_model = BertForSequenceClassification.from_pretrained(model_path)
test_model.to(device)
test_model.eval()

print("\nSample Predictions:")
with torch.no_grad():
    for text in sample_texts:
        inputs = test_tokenizer(
            text, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=128
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = test_model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(predictions, dim=-1).cpu().numpy()[0]
        confidence = predictions.max().cpu().numpy()
        
        predicted_label = label_encoder.inverse_transform([predicted_class])[0]
        print(f"Text: '{text}'")
        print(f"Predicted: {predicted_label} (Confidence: {confidence:.4f})")
        print("-" * 50)

print("\nTraining completed! Model saved to 'finerbert-finetuned'")