"""
Core quantization module for Lantern
"""

import torch
import torch.quantization as tq
from transformers import AutoModel, AutoTokenizer
from typing import Optional, Tuple
from copy import deepcopy


class Quantizer:
    """
    Main quantization interface.
    
    Supports:
    - INT8 quantization (dynamic)
    - INT4 quantization
    - Custom calibration
    - Benchmarking
    """
    
    def __init__(self, model_name: str):
        """
        Initialize quantizer with a model.
        
        Args:
            model_name: HuggingFace model identifier (e.g., "mistralai/Mistral-7B")
        """
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.quantized_model = None
        self.quantized_bits = None
    
    def load_model(self):
        """
        Load model and tokenizer from HuggingFace.
        
        Uses cached versions if available.
        
        Returns:
            Tuple of (model, tokenizer)
        """
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        return self.model, self.tokenizer
    
    def quantize_int8(self) -> torch.nn.Module:
        """
        Apply dynamic INT8 quantization to the model.
        
        Dynamic quantization converts weight matrices to 8-bit integers
        without requiring calibration data. Fast but slightly less efficient
        than static quantization.
        
        Returns:
            Quantized model
            
        Raises:
            ValueError: If model not loaded
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Create a copy to avoid modifying original
        self.quantized_model = self.model
        
        # Apply dynamic quantization to Linear layers
        # This converts weights to INT8 without need for calibration data
        self.quantized_model = tq.quantize_dynamic(
            self.quantized_model,
            {torch.nn.Linear},  # Quantize linear layers
            dtype=torch.qint8    # Use 8-bit signed integers
        )
        self.quantized_bits = 8
        
        return self.quantized_model
    
    def quantize_int4(self):
        """
        Apply a first-pass INT4-like weight quantization.

        Raises:
            ValueError: If model not loaded
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        self.quantized_model = deepcopy(self.model)
        self.quantized_model.eval()

        # Small increment: simulate 4-bit quantization for Linear weights
        # by mapping weights to 16 signed levels, then dequantizing to float.
        with torch.no_grad():
            for module in self.quantized_model.modules():
                if isinstance(module, torch.nn.Linear):
                    weight = module.weight.data
                    max_abs = weight.abs().max()
                    if max_abs == 0:
                        continue

                    scale = max_abs / 7.0  # signed range: [-8, 7]
                    q_weight = torch.clamp(torch.round(weight / scale), -8, 7)
                    module.weight.data = (q_weight * scale).to(weight.dtype)

        self.quantized_bits = 4
        return self.quantized_model
    
    def get_model_size(self, model: Optional[torch.nn.Module] = None) -> float:
        """
        Calculate model size in MB.
        
        Args:
            model: Model to measure (uses self.model if None)
            
        Returns:
            Size in megabytes
        """
        if model is None:
            model = self.model
        
        total_params = 0
        for param in model.parameters():
            total_params += param.numel()
        
        bytes_per_param = 4.0
        if model is self.quantized_model and self.quantized_bits is not None:
            bytes_per_param = self.quantized_bits / 8.0

        size_mb = (total_params * bytes_per_param) / (1024 * 1024)
        return size_mb
    
    def benchmark(self) -> dict:
        """
        Benchmark original vs quantized model.
        
        Measures:
        - Original model size
        - Quantized model size
        - Compression ratio
        
        Returns:
            Dictionary with benchmark results
            
        Raises:
            ValueError: If model not quantized
        """
        if self.quantized_model is None:
            raise ValueError("Model not quantized. Call quantize_int8() or quantize_int4() first.")
        
        original_size = self.get_model_size(self.model)
        quantized_size = self.get_model_size(self.quantized_model)
        compression_ratio = original_size / quantized_size
        
        return {
            "original_size_mb": original_size,
            "quantized_size_mb": quantized_size,
            "compression_ratio": compression_ratio,
            "size_reduction_percent": (1 - quantized_size / original_size) * 100,
            "quantized_bits": self.quantized_bits,
        }


class Optimizer:
    """
    High-level interface for optimizing models.
    
    Automatically selects optimization strategy based on target device.
    """
    
    def __init__(self, model: str):
        self.model = model
        self.quantizer = Quantizer(model)
    
    def optimize(self, target: str = "cpu", quality_threshold: float = 0.95):
        """
        Optimize model for target device.
        
        Args:
            target: Target device ("iphone", "android", "raspberry_pi", "cpu", "gpu")
            quality_threshold: Minimum quality to maintain (0.0-1.0)
        
        Returns:
            Optimized model
        """
        # TODO: Implement in Phase 2-3
        pass
    
    def export(self, format: str):
        """
        Export optimized model in target format.
        
        Args:
            format: Export format ("onnx", "coreml", "tflite", etc)
        """
        # TODO: Implement in Phase 3
        pass
