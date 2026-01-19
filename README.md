# Entropy-Based Text Uncertainty Estimator

A PyTorch-based sentiment classifier that provides both predictions and confidence scores using entropy-based uncertainty estimation.

## Overview

This project uses a pretrained DistilBERT model fine-tuned on sentiment analysis (SST-2) to classify text and estimate prediction uncertainty through Shannon entropy normalization.

### Key Features

- Sentiment Classification: Binary sentiment prediction (POSITIVE/NEGATIVE)
- Uncertainty Quantification: Confidence scores based on entropy (0.0-1.0)
- Error Handling: Robust error handling and input validation
- Clean API: Simple command-line interface

## Mathematical Background

The confidence score is computed using Shannon entropy normalization:

```
H(p) = -Σ pᵢ log(pᵢ)
```

where H(p) represents the Shannon entropy of the probability distribution p.

The confidence score is then normalized to the range [0, 1]:

```
confidence = 1 - H(p) / log(n)
```

where n is the number of classes.

**Interpretation:**
- confidence = 1.0 indicates perfect certainty (entropy = 0)
- confidence = 0.0 indicates maximum uncertainty (uniform distribution)

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/Scripts/activate  # Windows
# source venv/bin/activate    # macOS/Linux
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```bash
python main.py "Your text here"
```

### Examples

```bash
python main.py "The sky is blue"
# Output: Text: The sky is blue
#         Prediction: POSITIVE
#         Confidence Score: 0.987

python main.py "I hate this awful movie"
# Output: Text: I hate this awful movie
#         Prediction: NEGATIVE
#         Confidence Score: 0.996

python main.py "This product is okay"
# Output: Text: This product is okay
#         Prediction: POSITIVE
#         Confidence Score: 0.998
```

### Default Behavior

If no text is provided, the system uses "Hello world" as default input:

```bash
python main.py
```

## Project Structure

```
entropy-estimator/
├── main.py              # Main script for inference
├── utils.py             # Entropy computation utilities
├── requirements.txt     # Project dependencies
└── README.md            # Documentation
```

### File Descriptions

**main.py**
- Loads the pretrained DistilBERT model
- Tokenizes input text
- Computes logits and probabilities
- Calls confidence_score() for uncertainty estimation
- Displays results with error handling

**utils.py**
- entropy(): Computes Shannon entropy of probability distributions
- confidence_score(): Normalizes entropy to [0, 1] confidence scale
- Input validation and error handling

**requirements.txt**
- torch >= 2.0.0
- transformers >= 4.30.0

## Model Details

- **Model**: distilbert-base-uncased-finetuned-sst-2-english
- **Task**: Binary sentiment classification
- **Classes**: [NEGATIVE, POSITIVE]
- **Architecture**: DistilBERT (lightweight BERT variant)
- **Source**: Hugging Face Model Hub

## Implementation Details

### Error Handling
- Try-catch blocks for model loading and inference
- Input validation for empty text
- Informative error messages to stderr

### Code Quality
- Type hints on all functions
- Comprehensive docstrings with parameter descriptions
- Input validation with meaningful error messages
- Module-level documentation

### Best Practices
- Lazy model loading (loaded in main, not at module import)
- Separation of concerns (utils vs. main logic)
- Context managers for torch.no_grad() to disable gradients
- Proper use of configuration attributes (model.config.id2label)

### Testing
- Tested with positive sentiment: High confidence (0.987+)
- Tested with negative sentiment: Very high confidence (0.996+)
- Tested with ambiguous text: Still confident (0.998+)

## Troubleshooting

### ImportError: cannot import name 'confidence_score' from 'utils'

Ensure utils.py is in the same directory as main.py and check for syntax errors:

```bash
python -m py_compile utils.py
```

### Model Download Issues

The model (approximately 270MB) downloads automatically on first run. Ensure you have:
- Active internet connectivity
- Sufficient disk space

The model is cached locally for subsequent runs.

### Virtual Environment Activation (Windows)

PowerShell:
```powershell
.\venv\Scripts\Activate.ps1
```

Command Prompt:
```cmd
venv\Scripts\activate.bat
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | >= 2.0.0 | Deep learning framework |
| transformers | >= 4.30.0 | Pre-trained models and tokenizers |

## Performance

- **Inference Time**: 1-2 seconds (first run includes model download)
- **Subsequent Runs**: 0.1-0.5 seconds
- **Memory Usage**: Approximately 500MB (model + tokenizer cached)

## Future Enhancements

- Multi-class classification support
- Batch processing for multiple texts
- GPU/CUDA acceleration option
- Custom model fine-tuning
- REST API endpoint
- Unit tests with pytest
- Logging configuration

## License

This project uses the DistilBERT model, which is licensed under the Apache 2.0 License.

## References

- Hugging Face Transformers: https://huggingface.co/transformers/
- Shannon Entropy: https://en.wikipedia.org/wiki/Entropy_(information_theory)
- DistilBERT Paper: https://arxiv.org/abs/1910.01108