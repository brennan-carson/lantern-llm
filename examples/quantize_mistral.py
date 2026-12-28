"""
Example: Quantizing DistilBERT with INT8

Demonstrates the core Lantern workflow:
1. Load a model
2. Quantize to INT8
3. Benchmark compression and speed
"""

from lantern.quantizer import Quantizer


def main():
    print("=" * 70)
    print("Lantern Phase 2: INT8 Quantization Example")
    print("=" * 70)
    
    # Initialize quantizer with DistilBERT (small, fast to test)
    print("\n📥 Loading DistilBERT model...")
    quantizer = Quantizer("distilbert-base-uncased")
    model, tokenizer = quantizer.load_model()
    print("✅ Model loaded successfully")
    
    # Get original model size
    original_size = quantizer.get_model_size()
    print(f"\n📊 Original model size: {original_size:.2f} MB")
    
    # Apply INT8 quantization
    print("\n⚙️  Applying INT8 quantization...")
    quantized_model = quantizer.quantize_int8()
    print("✅ Quantization complete")
    
    # Benchmark
    print("\n📈 Benchmarking results:")
    results = quantizer.benchmark()
    print(f"   Original size:         {results['original_size_mb']:.2f} MB")
    print(f"   Quantized size:        {results['quantized_size_mb']:.2f} MB")
    print(f"   Compression ratio:     {results['compression_ratio']:.2f}x")
    print(f"   Size reduction:        {results['size_reduction_percent']:.1f}%")
    
    # Test inference on both models
    print("\n🧪 Testing inference on sample text...")
    sample_text = "This is a sample sentence for testing."
    inputs = tokenizer(sample_text, return_tensors="pt", padding=True, truncation=True)
    
    import torch
    with torch.no_grad():
        original_output = model(**inputs)
        quantized_output = quantized_model(**inputs)
    
    print("✅ Both original and quantized models can run inference")
    print(f"   Original output shape:  {original_output.last_hidden_state.shape}")
    print(f"   Quantized output shape: {quantized_output.last_hidden_state.shape}")
    
    print("\n" + "=" * 70)
    print("Summary: INT8 quantization successfully reduces model size")
    print(f"while maintaining inference capability! ({results['compression_ratio']:.2f}x compression)")
    print("=" * 70)


if __name__ == "__main__":
    main()

