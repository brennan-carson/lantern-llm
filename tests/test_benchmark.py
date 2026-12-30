"""
Tests for benchmarking utilities.
"""

import pytest
import torch
from lantern.benchmark import BenchmarkResult, measure_model_size, measure_inference_time


def test_benchmark_result_to_dict():
    """Test BenchmarkResult.to_dict() conversion."""
    result = BenchmarkResult(
        model_name="distilbert-base-uncased",
        original_size_mb=268.0,
        quantized_size_mb=67.0,
        compression_ratio=4.0,
        inference_time_ms=45.2,
        accuracy=0.9212
    )
    
    result_dict = result.to_dict()
    assert result_dict["model_name"] == "distilbert-base-uncased"
    assert result_dict["compression_ratio"] == 4.0
    assert result_dict["accuracy"] == 0.9212


def test_benchmark_result_repr():
    """Test BenchmarkResult string representation."""
    result = BenchmarkResult(
        model_name="distilbert-base-uncased",
        original_size_mb=268.0,
        quantized_size_mb=67.0,
        compression_ratio=4.0,
        inference_time_ms=45.2,
        accuracy=0.9212
    )
    
    repr_str = repr(result)
    assert "distilbert" in repr_str
    assert "4.00x" in repr_str
    assert "92.12%" in repr_str


def test_measure_model_size():
    """Test measuring model size."""
    model = torch.nn.Linear(8, 4, bias=True)
    size_mb = measure_model_size(model)

    # 8*4 weights + 4 bias = 36 float32 params -> 144 bytes
    expected_mb = 144 / (1024 * 1024)
    assert size_mb > 0
    assert abs(size_mb - expected_mb) < 1e-6


def test_measure_inference_time():
    """Test measuring inference time."""
    model = torch.nn.Linear(8, 4, bias=True)
    sample_input = torch.randn(2, 8)

    avg_ms = measure_inference_time(model, sample_input, num_runs=3)
    assert isinstance(avg_ms, float)
    assert avg_ms >= 0.0


def test_measure_inference_time_invalid_runs():
    """Test inference timing input validation."""
    model = torch.nn.Linear(8, 4, bias=True)
    sample_input = torch.randn(2, 8)

    with pytest.raises(ValueError, match="num_runs must be greater than 0"):
        measure_inference_time(model, sample_input, num_runs=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
