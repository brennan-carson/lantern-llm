"""
Phase 2 Development Guide

This guide explains how to work on Phase 2 implementation tasks.
"""

# Quick Reference

## Model Sizes (cached locally)

- **DistilBERT** (distilbert-base-uncased): ~100MB
  - Fast iteration cycle (seconds)
  - Use for rapid prototyping and testing
  
- **BERT-base** (bert-base-uncased): ~340MB
  - Medium size, good for validation
  - Use after DistilBERT validation passes
  
- **Mistral-7B** (mistralai/Mistral-7B): ~28GB
  - Final validation on full model
  - Requires >40GB RAM, takes hours
  - Only after small model logic is proven

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_quantizer.py -v

# Run with coverage
pytest tests/ --cov=lantern --cov-report=html
```

## Development Workflow

1. **Implement a feature** in `lantern/` module
2. **Write tests** in `tests/test_*.py`
3. **Test locally** with DistilBERT (fastest)
4. **Graduate to BERT-base** when confident
5. **Final validation** on Mistral-7B (after small model testing)

## Loading Models in Code

```python
from transformers import AutoModel, AutoTokenizer

# Load model (cached locally after setup_phase2.py)
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
```

## Implementation Patterns

### Quantization (torch.quantization)

```python
import torch
import torch.quantization as tq

# Static quantization (requires calibration data)
quantized_model = tq.quantize_dynamic(
    model,
    qconfig_spec=tq.QConfig(...),
    dtype=torch.qint8
)

# Dynamic quantization (no calibration needed)
quantized_model = tq.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)
```

### Benchmarking

```python
import time
import torch

# Measure speed
start = time.time()
with torch.no_grad():
    output = model(inputs)
elapsed = (time.time() - start) * 1000  # milliseconds
```

### Accuracy Validation

```python
from sklearn.metrics import accuracy_score

# Compare predictions
original_preds = model(inputs).logits.argmax(dim=1)
quantized_preds = quantized_model(inputs).logits.argmax(dim=1)
accuracy = accuracy_score(original_preds, quantized_preds)
```

## Common Issues

**Issue:** Model loading slow on first run  
**Solution:** Models are cached after first download. Second runs are instant.

**Issue:** "CUDA out of memory" or "RAM exceeded"  
**Solution:** Already avoided—using CPU + small models. Only happens on Mistral-7B with <40GB RAM.

**Issue:** Quantization reduces accuracy too much  
**Solution:** Use better calibration data, increase calibration set size, or use less aggressive quantization (INT8 vs INT4).

## Code Quality

Before committing:

```bash
# Format code
black lantern/ tests/

# Check style
flake8 lantern/ tests/

# Run all tests
pytest tests/ -v
```

## Phase 2 Checklist

- [ ] phase2-setup (CURRENT)
- [ ] phase2-distilbert-int8
- [ ] phase2-distilbert-int4
- [ ] phase2-benchmark
- [ ] phase2-accuracy-validation
- [ ] phase2-bert-base-validation
- [ ] phase2-mistral-integration
- [ ] phase2-unit-tests
- [ ] phase2-integration-tests
- [ ] phase2-documentation

See `.PROJECT_TRACKER.md` for detailed descriptions.
