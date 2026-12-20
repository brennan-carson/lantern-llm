"""
Test suite for Lantern
"""

import pytest
from lantern.quantizer import Quantizer, Optimizer


def test_quantizer_initialization():
    """Test that quantizer initializes correctly"""
    quantizer = Quantizer("mistralai/Mistral-7B")
    assert quantizer.model_name == "mistralai/Mistral-7B"


def test_optimizer_initialization():
    """Test that optimizer initializes correctly"""
    optimizer = Optimizer("mistralai/Mistral-7B")
    assert optimizer.model == "mistralai/Mistral-7B"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
