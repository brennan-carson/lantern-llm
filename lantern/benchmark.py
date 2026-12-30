"""
Benchmarking utilities for model evaluation.

Measures inference speed, model size, and accuracy metrics.
"""

from typing import Dict, Any
import time
import torch


class BenchmarkResult:
    """Container for benchmark results."""
    
    def __init__(
        self,
        model_name: str,
        original_size_mb: float,
        quantized_size_mb: float,
        compression_ratio: float,
        inference_time_ms: float,
        accuracy: float
    ):
        self.model_name = model_name
        self.original_size_mb = original_size_mb
        self.quantized_size_mb = quantized_size_mb
        self.compression_ratio = compression_ratio
        self.inference_time_ms = inference_time_ms
        self.accuracy = accuracy
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "original_size_mb": self.original_size_mb,
            "quantized_size_mb": self.quantized_size_mb,
            "compression_ratio": self.compression_ratio,
            "inference_time_ms": self.inference_time_ms,
            "accuracy": self.accuracy,
        }
    
    def __repr__(self) -> str:
        return (
            f"BenchmarkResult("
            f"model={self.model_name}, "
            f"compression={self.compression_ratio:.2f}x, "
            f"accuracy={self.accuracy:.2%})"
        )


def measure_model_size(model: torch.nn.Module) -> float:
    """
    Measure model size in MB.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size in MB
    """
    total_bytes = 0

    for param in model.parameters():
        total_bytes += param.nelement() * param.element_size()

    for buffer in model.buffers():
        total_bytes += buffer.nelement() * buffer.element_size()

    return total_bytes / (1024 * 1024)


def measure_inference_time(model: torch.nn.Module, inputs: torch.Tensor, num_runs: int = 10) -> float:
    """
    Measure average inference time.
    
    Args:
        model: PyTorch model
        inputs: Input tensor
        num_runs: Number of inference runs to average
        
    Returns:
        Average inference time in milliseconds
    """
    if num_runs <= 0:
        raise ValueError("num_runs must be greater than 0")

    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(inputs)
    elapsed = time.perf_counter() - start

    return (elapsed / num_runs) * 1000.0


def evaluate_accuracy(model: torch.nn.Module, eval_dataset: Any) -> float:
    """
    Evaluate model accuracy on evaluation dataset.
    
    Args:
        model: PyTorch model (original or quantized)
        eval_dataset: Evaluation dataset (e.g., GLUE)
        
    Returns:
        Accuracy score (0.0 to 1.0)
    """
    if callable(eval_dataset):
        score = float(eval_dataset(model))
    elif isinstance(eval_dataset, dict) and "accuracy" in eval_dataset:
        score = float(eval_dataset["accuracy"])
    else:
        raise ValueError(
            "eval_dataset must be a callable(model)->float or a dict containing 'accuracy'"
        )

    if not (0.0 <= score <= 1.0):
        raise ValueError("accuracy score must be between 0.0 and 1.0")
    return score


def benchmark_model(
    model: torch.nn.Module,
    quantized_model: torch.nn.Module,
    eval_dataset: Any,
    test_input: torch.Tensor
) -> BenchmarkResult:
    """
    Run full benchmark comparing original vs quantized model.
    
    Args:
        model: Original model
        quantized_model: Quantized model
        eval_dataset: Evaluation dataset
        test_input: Sample input for speed testing
        
    Returns:
        BenchmarkResult with metrics
    """
    original_size = measure_model_size(model)
    quantized_size = measure_model_size(quantized_model)
    if quantized_size <= 0:
        raise ValueError("quantized model size must be greater than 0")

    compression_ratio = original_size / quantized_size
    inference_time_ms = measure_inference_time(quantized_model, test_input)
    accuracy = evaluate_accuracy(quantized_model, eval_dataset)

    return BenchmarkResult(
        model_name=quantized_model.__class__.__name__,
        original_size_mb=original_size,
        quantized_size_mb=quantized_size,
        compression_ratio=compression_ratio,
        inference_time_ms=inference_time_ms,
        accuracy=accuracy,
    )
