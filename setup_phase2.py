"""
Setup script for Phase 2 development.

Downloads small test models (DistilBERT, BERT-base) for rapid iteration.
Run once to cache models locally: python setup_phase2.py
"""

import os
from pathlib import Path
from transformers import AutoModel, AutoTokenizer


def download_model(model_name: str, cache_dir: str = "./models"):
    """
    Download a model and tokenizer from HuggingFace.
    
    Args:
        model_name: HuggingFace model identifier
        cache_dir: Directory to cache models
    """
    Path(cache_dir).mkdir(exist_ok=True)
    
    print(f"\n📥 Downloading {model_name}...")
    try:
        # Download tokenizer
        print(f"  → Tokenizer...", end=" ", flush=True)
        AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        print("✓")
        
        # Download model
        print(f"  → Model weights...", end=" ", flush=True)
        AutoModel.from_pretrained(model_name, cache_dir=cache_dir)
        print("✓")
        
        print(f"✅ {model_name} ready for quantization!")
    except Exception as e:
        print(f"❌ Error downloading {model_name}: {e}")
        return False
    
    return True


def setup():
    """Set up development environment for Phase 2."""
    print("=" * 60)
    print("Lantern Phase 2 — Development Environment Setup")
    print("=" * 60)
    print("\nThis script downloads small test models for rapid iteration:")
    print("  1. DistilBERT (100MB) — Quick prototyping")
    print("  2. BERT-base (340MB) — Validation at scale")
    print("\nNote: Mistral-7B (28GB) will be tested separately after logic is proven.")
    print("\n" + "=" * 60)
    
    models = [
        "distilbert-base-uncased",  # ~100MB, very fast
        "bert-base-uncased",        # ~340MB, medium
    ]
    
    cache_dir = os.path.join(os.getcwd(), "models")
    
    print(f"\nCache directory: {cache_dir}\n")
    
    success_count = 0
    for model in models:
        if download_model(model, cache_dir):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"Setup complete! ({success_count}/{len(models)} models ready)")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run: pytest tests/ -v")
    print("2. Implement phase2-distilbert-int8 task")
    print("3. Test quantization on DistilBERT first")


if __name__ == "__main__":
    setup()
