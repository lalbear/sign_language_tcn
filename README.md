# MultiBranchTCN Sign Language Recognition - Model Evaluation

This document contains the performance evaluation and hardware recommendations for the MultiBranchTCN model, based on benchmarks run on a development laptop (Apple Silicon) and estimated for edge devices like Raspberry Pi.

## 📊 Model Summary
- **Architecture:** MultiBranchTCN (Multi-Branch Temporal Convolutional Network)
- **Parameters:** 295,464 (Total & Trainable)
- **Model Size:** 1.13 MB (on disk), ~1.20 MB (in memory)
- **Input Dimension:** 149 features (21 landmarks * 3 coords * 2 hands + hand angles + cross-hand features)
- **Sequence Length:** 64 frames
- **Output Classes:** 40 signs

## 🚀 Laptop Performance (Reference)
- **Device:** Apple Silicon (M1/M2/M3)
- **Average Inference Time:** 0.39 ms
- **Laptop FPS:** ~2542.50
- **Complexity Level:** **LIGHT ✓**

## 📱 Edge Device Performance Estimates
Targeting **30 FPS** with an estimated system overhead of 25ms (camera capture + preprocessing).

| Device | Inference Time | Total Time/Frame | Estimated FPS | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Raspberry Pi Zero 2W** | 7.9 ms | 32.9 ms | **30.4** | ✅ Recommended |
| **Raspberry Pi 4 (4GB)** | 1.6 ms | 26.6 ms | **37.6** | ✅ Recommended |
| **Raspberry Pi 5 (8GB)** | 1.0 ms | 26.0 ms | **38.5** | ✅ Recommended |
| **NVIDIA Jetson Nano** | 0.3 ms | 25.3 ms | **39.5** | ✅ Recommended |

### 💰 Best Value
The **Raspberry Pi Zero 2W ($15)** is the best value recommendation, achieving the target 30 FPS at the lowest price point.

---

## 💾 Memory Analysis (Pi Zero 2W)
- **Estimated Runtime Memory Needed:** ~3.61 MB
- **Available Memory on Pi Zero 2W:** ~362 MB
- **Status:** ✓ Model fits comfortably in memory.

---

## 💡 Optimization Strategies
If deploying to more constrained environments or seeking higher frame rates:

### 1. Model Optimization
- **Quantization:** Use `torch.quantization.quantize_dynamic` to convert to INT8.
- **ONNX Runtime:** Converting to ONNX can yield 1.5-2x speedup.
- **Architecture Tuning:** Reduce TCN channels from `[128, 128]` to `[64, 64]`.

### 2. Input/Pipeline Optimization
- **Sequence Reduction:** Test 32 or 48 frame sequences instead of 64.
- **Resolution:** Process at 320x240 instead of 640x480.
- **Frame Skipping:** Process every 2nd or 3rd frame.

### 3. System Tuning
- Use **Raspberry Pi OS Lite** (headless).
- Overclock CPU (Pi 4/5 can reach 2.0-2.4 GHz).
- Use **TorchScript** (`torch.jit.script`) for optimized inference.

---
*Benchmark generated on: 2026-01-26*
