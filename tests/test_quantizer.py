"""
Test suite for Lantern quantization
"""

import pytest
import torch
from lantern.quantizer import Quantizer, Optimizer


def test_quantizer_initialization():
    """Test that quantizer initializes correctly"""
    quantizer = Quantizer("mistralai/Mistral-7B")
    assert quantizer.model_name == "mistralai/Mistral-7B"


def test_optimizer_initialization():
    """Test that optimizer initializes correctly"""
    optimizer = Optimizer("mistralai/Mistral-7B")
    assert optimizer.model == "mistralai/Mistral-7B"


def test_load_distilbert_model():
    """Test loading DistilBERT model and tokenizer"""
    quantizer = Quantizer("distilbert-base-uncased")
    model, tokenizer = quantizer.load_model()
    
    assert model is not None
    assert tokenizer is not None
    assert quantizer.model is not None
    assert quantizer.tokenizer is not None


def test_quantize_int8_requires_loaded_model():
    """Test that quantize_int8 fails without loading model first"""
    quantizer = Quantizer("distilbert-base-uncased")
    
    with pytest.raises(ValueError, match="Model not loaded"):
        quantizer.quantize_int8()


def test_quantize_int8_success():
    """Test INT8 quantization on DistilBERT"""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    
    quantized_model = quantizer.quantize_int8()
    
    # Verify quantization was applied
    assert quantized_model is not None
    assert quantizer.quantized_model is not None


def test_get_model_size():
    """Test model size calculation"""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    
    size_mb = quantizer.get_model_size()
    
    # DistilBERT should be ~100-150MB
    assert 50 < size_mb < 300
    assert isinstance(size_mb, float)


def test_benchmark_requires_quantized_model():
    """Test that benchmark fails without quantization first"""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    
    with pytest.raises(ValueError, match="Model not quantized"):
        quantizer.benchmark()


def test_benchmark_int8_distilbert():
    """Test benchmarking INT8 quantized DistilBERT"""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    quantizer.quantize_int8()
    
    results = quantizer.benchmark()
    
    # Verify benchmark results structure
    assert "original_size_mb" in results
    assert "quantized_size_mb" in results
    assert "compression_ratio" in results
    assert "size_reduction_percent" in results
    assert "quantized_bits" in results
    
    # Verify values make sense
    assert results["compression_ratio"] >= 1.0  # Quantized should be smaller
    assert 0 <= results["size_reduction_percent"] <= 100
    
    # Compression should be meaningful in our estimator.
    assert results["compression_ratio"] > 1.5
    assert results["quantized_bits"] == 8


def test_quantization_inference():
    """Test that quantized model can still run inference"""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    
    # Create a sample input
    inputs = quantizer.tokenizer(
        "This is a test sentence.",
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    
    # Test original model inference
    with torch.no_grad():
        original_output = quantizer.model(**inputs)
    assert original_output.last_hidden_state.shape[0] > 0
    
    # Quantize and test
    quantizer.quantize_int8()
    with torch.no_grad():
        quantized_output = quantizer.quantized_model(**inputs)
    assert quantized_output.last_hidden_state.shape[0] > 0


def test_quantize_int4_requires_loaded_model():
    """Test that quantize_int4 fails without loading model first."""
    quantizer = Quantizer("distilbert-base-uncased")

    with pytest.raises(ValueError, match="Model not loaded"):
        quantizer.quantize_int4()


def test_quantize_int4_success():
    """Test INT4 quantization path returns a quantized model."""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()

    quantized_model = quantizer.quantize_int4()

    assert quantized_model is not None
    assert quantizer.quantized_model is not None
    assert quantizer.quantized_bits == 4


def test_benchmark_int4_distilbert():
    """Test benchmarking INT4 quantized DistilBERT."""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()
    quantizer.quantize_int4()

    results = quantizer.benchmark()
    assert results["compression_ratio"] > 1.0
    assert 0 < results["size_reduction_percent"] < 100
    assert results["quantized_bits"] == 4


def test_int4_estimated_compression_is_significant():
    """INT4 estimator should show significant compression."""
    int4_quantizer = Quantizer("distilbert-base-uncased")
    int4_quantizer.load_model()
    int4_quantizer.quantize_int4()
    int4_results = int4_quantizer.benchmark()

    assert int4_results["compression_ratio"] >= 4.0


def test_quantization_inference_int4():
    """Test that INT4-quantized model can still run inference."""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()

    inputs = quantizer.tokenizer(
        "Another test sentence for INT4.",
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    quantizer.quantize_int4()
    with torch.no_grad():
        quantized_output = quantizer.quantized_model(**inputs)

    assert quantized_output.last_hidden_state.shape[0] > 0


def test_int4_output_delta_is_bounded():
    """INT4 output should stay reasonably close to original output."""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()

    inputs = quantizer.tokenizer(
        "Check output drift after INT4 quantization.",
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        original_output = quantizer.model(**inputs).last_hidden_state

    quantizer.quantize_int4()
    with torch.no_grad():
        int4_output = quantizer.quantized_model(**inputs).last_hidden_state

    assert original_output.shape == int4_output.shape
    mean_abs_delta = (original_output - int4_output).abs().mean().item()
    assert mean_abs_delta < 1.0


def test_int4_benchmark_consistency_across_runs():
    """INT4 benchmark metadata should be stable across repeated runs."""
    quantizer = Quantizer("distilbert-base-uncased")
    quantizer.load_model()

    quantizer.quantize_int4()
    run1 = quantizer.benchmark()
    run2 = quantizer.benchmark()

    assert run1["quantized_bits"] == 4
    assert run2["quantized_bits"] == 4
    assert run1["size_reduction_percent"] > 0
    assert run2["size_reduction_percent"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

