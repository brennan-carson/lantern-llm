# Research Notes - Phase 1

## Quantization Research

### Key Papers to Read
- [ ] GPTQ: Optimal Quantization is All You Need
- [ ] LLM.int8(): 8-bit Optimizers via Block-wise Quantization
- [ ] QLoRA: Efficient Finetuning of Quantized LLMs
- [ ] Activation-aware Weight Quantization for LLM Compression

### Key Concepts

#### INT8 Quantization
- Reduce float32 (32-bit) → int8 (8-bit)
- 4x size reduction
- Quality loss: ~1-2% (usually negligible)
- Faster inference: 2-4x speedup

#### INT4 Quantization
- Reduce float32 (32-bit) → int4 (4-bit)
- 8x size reduction
- Quality loss: 2-5% (depends on calibration)
- Faster inference: 4-8x speedup
- Harder to implement correctly

### Existing Solutions

#### vLLM
**Strengths**:
- Fast, optimized serving
- Good batching
- Supports multiple models

**Weaknesses**:
- Single model focus
- Quantization is afterthought
- Not designed for edge devices

#### llama.cpp
**Strengths**:
- CPU inference optimized
- Good quantization support
- Lightweight

**Weaknesses**:
- Limited to llama models initially
- Not multi-device
- Less automated

#### GPTQ
**Strengths**:
- State-of-art quantization quality
- Preserves performance
- Well-researched

**Weaknesses**:
- Complex implementation
- Not user-friendly
- Limited to research

### Gaps Lantern Can Fill
1. Easy-to-use quantization (not just research)
2. Multi-device support
3. Automatic optimization selection
4. Education + documentation focus

## Device Constraints

### iPhone 15
- RAM: 8GB
- GPU: Apple Neural Engine
- Requirement: <500ms latency typical
- Target model size: <2GB

### Raspberry Pi 4
- RAM: 4-8GB (depending on version)
- GPU: None (CPU only)
- Requirement: <1-2s latency acceptable
- Target model size: <2GB

### Windows Laptop
- RAM: 8-32GB
- GPU: Optional (NVIDIA, AMD, Intel)
- Requirement: <100ms latency for real-time
- Target model size: <8GB (acceptable)

### Android Phone
- RAM: 6-12GB (modern phones)
- GPU: Qualcomm Adreno, etc.
- Requirement: <500ms latency typical
- Target model size: <2GB

## To-Do

- [ ] Read GPTQ paper completely
- [ ] Read LLM.int8() paper
- [ ] Study vLLM implementation
- [ ] Study llama.cpp implementation
- [ ] Profile quantization trade-offs
- [ ] Document findings
- [ ] Create architecture design
- [ ] Start coding Phase 2
