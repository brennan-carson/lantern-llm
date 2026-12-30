"""
Quality validation utilities.

Validates that quantization maintains acceptable accuracy.
"""

from typing import Tuple
import torch


class ValidationResult:
    """Container for validation results."""
    
    def __init__(
        self,
        passed: bool,
        original_accuracy: float,
        quantized_accuracy: float,
        accuracy_loss: float,
        threshold: float
    ):
        self.passed = passed
        self.original_accuracy = original_accuracy
        self.quantized_accuracy = quantized_accuracy
        self.accuracy_loss = accuracy_loss
        self.threshold = threshold
    
    def __repr__(self) -> str:
        status = "✓ PASS" if self.passed else "✗ FAIL"
        return (
            f"{status} | "
            f"Original: {self.original_accuracy:.2%} | "
            f"Quantized: {self.quantized_accuracy:.2%} | "
            f"Loss: {self.accuracy_loss:.2%} (threshold: {self.threshold:.2%})"
        )


def validate_quality(
    original_accuracy: float,
    quantized_accuracy: float,
    quality_threshold: float = 0.95
) -> ValidationResult:
    """
    Validate that quantization maintains quality.
    
    Args:
        original_accuracy: Accuracy of original model (0.0-1.0)
        quantized_accuracy: Accuracy of quantized model (0.0-1.0)
        quality_threshold: Minimum acceptable accuracy ratio (default 0.95 = maintain 95%)
        
    Returns:
        ValidationResult with pass/fail status
    """
    if not (0.0 <= original_accuracy <= 1.0):
        raise ValueError("original_accuracy must be between 0.0 and 1.0")
    if not (0.0 <= quantized_accuracy <= 1.0):
        raise ValueError("quantized_accuracy must be between 0.0 and 1.0")
    if not (0.0 <= quality_threshold <= 1.0):
        raise ValueError("quality_threshold must be between 0.0 and 1.0")

    required_accuracy = original_accuracy * quality_threshold
    passed = quantized_accuracy >= required_accuracy
    accuracy_loss = max(0.0, original_accuracy - quantized_accuracy)

    return ValidationResult(
        passed=passed,
        original_accuracy=original_accuracy,
        quantized_accuracy=quantized_accuracy,
        accuracy_loss=accuracy_loss,
        threshold=quality_threshold,
    )


def compare_model_outputs(
    model: torch.nn.Module,
    quantized_model: torch.nn.Module,
    test_inputs: torch.Tensor,
    tolerance: float = 0.1
) -> Tuple[float, bool]:
    """
    Compare outputs of original vs quantized model.
    
    Args:
        model: Original model
        quantized_model: Quantized model
        test_inputs: Test inputs
        tolerance: Maximum allowed difference in outputs
        
    Returns:
        Tuple of (mean_diff, all_within_tolerance)
    """
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")

    model.eval()
    quantized_model.eval()

    with torch.no_grad():
        original_output = model(test_inputs)
        quantized_output = quantized_model(test_inputs)

    mean_diff = torch.mean(torch.abs(original_output - quantized_output)).item()
    all_within_tolerance = mean_diff <= tolerance
    return mean_diff, all_within_tolerance
