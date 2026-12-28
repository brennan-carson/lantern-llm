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
    # TODO: Implement in Phase 2 when measure_model_size is implemented
    pass


def test_measure_inference_time():
    """Test measuring inference time."""
    # TODO: Implement in Phase 2 when measure_inference_time is implemented
    pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
