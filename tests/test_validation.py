"""
Tests for quality validation utilities.
"""

import pytest
import torch
from lantern.validation import ValidationResult, validate_quality, compare_model_outputs


def test_validation_result_pass():
    """Test ValidationResult when quality check passes."""
    result = ValidationResult(
        passed=True,
        original_accuracy=0.9500,
        quantized_accuracy=0.9212,
        accuracy_loss=0.0288,
        threshold=0.95
    )
    
    assert result.passed is True
    assert result.quantized_accuracy >= (result.original_accuracy * result.threshold)


def test_validation_result_fail():
    """Test ValidationResult when quality check fails."""
    result = ValidationResult(
        passed=False,
        original_accuracy=0.9500,
        quantized_accuracy=0.8900,
        accuracy_loss=0.0600,
        threshold=0.95
    )
    
    assert result.passed is False


def test_validation_result_repr():
    """Test ValidationResult string representation."""
    result = ValidationResult(
        passed=True,
        original_accuracy=0.9500,
        quantized_accuracy=0.9212,
        accuracy_loss=0.0288,
        threshold=0.95
    )
    
    repr_str = repr(result)
    assert "PASS" in repr_str
    assert "95.00%" in repr_str
    assert "92.12%" in repr_str


def test_validate_quality():
    """Test validate_quality function."""
    result = validate_quality(0.95, 0.92, 0.95)
    assert result.passed is True
    assert result.accuracy_loss == pytest.approx(0.03)


def test_validate_quality_fail():
    """Test validate_quality failure path."""
    result = validate_quality(0.95, 0.85, 0.95)
    assert result.passed is False


def test_validate_quality_input_validation():
    """Test validate_quality input validation."""
    with pytest.raises(ValueError, match="original_accuracy"):
        validate_quality(1.1, 0.9, 0.95)


def test_compare_model_outputs():
    """Test comparing simple model outputs."""
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    quantized_like_model = torch.nn.Linear(4, 2)
    quantized_like_model.load_state_dict(model.state_dict())

    sample = torch.randn(3, 4)
    mean_diff, within_tol = compare_model_outputs(
        model, quantized_like_model, sample, tolerance=0.01
    )
    assert mean_diff >= 0.0
    assert within_tol is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
