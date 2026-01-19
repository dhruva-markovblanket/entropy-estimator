import sys
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils import confidence_score

# Load pretrained sentiment model
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

def load_model():
    """Load the pretrained model and tokenizer."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model: {e}", file=sys.stderr)
        sys.exit(1)

def run(text: str, tokenizer, model) -> None:
    """
    Run sentiment classification with uncertainty estimation.
    
    Args:
        text: Input text to classify
        tokenizer: Tokenizer instance
        model: Model instance
    """
    if not text.strip():
        print("Error: Input text cannot be empty", file=sys.stderr)
        return
    
    try:
        # Tokenize input
        inputs = tokenizer(text, return_tensors="pt")
        
        # Forward pass
        with torch.no_grad():
            logits = model(**inputs).logits
        
        # Convert logits to probabilities
        probs = F.softmax(logits, dim=-1).squeeze()
        
        # Compute confidence
        conf = confidence_score(probs)
        pred = torch.argmax(probs).item()
        
        # Display results
        print(f"Text: {text}")
        print(f"Prediction: {model.config.id2label[pred]}")
        print(f"Confidence Score: {conf:.3f}")
        
    except Exception as e:
        print(f"Error during inference: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Hello world"
    tokenizer, model = load_model()
    run(text, tokenizer, model)