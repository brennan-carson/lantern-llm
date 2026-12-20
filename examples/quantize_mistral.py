"""
Example: Quantizing Mistral-7B for different devices
"""

from lantern import Optimizer

# This is a placeholder showing how the API will work

def example_basic_quantization():
    """Basic usage: quantize a model"""
    optimizer = Optimizer(model="mistralai/Mistral-7B")
    
    # Optimize for different targets
    # optimized = optimizer.optimize(target="iphone", quality_threshold=0.95)
    # optimized.export("coreml")
    
    print("Example showing how Lantern will be used:")
    print("optimizer = Optimizer('mistralai/Mistral-7B')")
    print("optimized = optimizer.optimize(target='iphone', quality_threshold=0.95)")
    print("optimized.export('coreml')")


if __name__ == "__main__":
    example_basic_quantization()
