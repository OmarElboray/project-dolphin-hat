# Project Dolphin Hat v2.0 — Edge-AI Biotelemetry Compression Architecture

An open-source, ultra-low-power marine wildlife biotelemetry platform designed to compress 1D physiological time-series waveforms (ECG, PPG, respiratory, and dive-physiology sensors) directly on an **ESP32-S3** microcontroller into a compact latent space representation for ultra-low-bandwidth satellite (e.g., Iridium SBD) and LPWAN (e.g., LoRaWAN) transmission, paired with a server-side deep decoder that reconstructs the full morphological waveform.

---

## 1. System Architecture Overview

```
                      +---------------------------------------------------------------+
                      |                    ESP32-S3 DUAL-CORE MCU                     |
                      |                                                               |
+-----------------+   |  [Core 0: Acquisition & Framing]                              |
| Analog Sensors  |-->|  - DMA-driven ADC (ECG/PPG @ 128-512 Hz)                      |
| (ECG / PPG /    |   |  - Double-buffered Windowing (L=256 or 512 samples)           |
| Dive Pressure)  |   |  - Inter-Core RingBuffer / FreeRTOS Queue                     |
+-----------------+   |                              |                                |
                      |                              v                                |
                      |  [Core 1: Deterministic Edge-ML Inference]                     |
                      |  - Three-Bucket SRAM Budget:                                  |
                      |      Bucket 1: Weights & Biases in Flash / rodata             |
                      |      Bucket 2: 16-byte Aligned Static Tensor Arena            |
                      |      Bucket 3: Pre-allocated SIMD Scratchpad (esp-nn)         |
                      |  - Deterministic 1D-CNN Encoder (Evaluates Mean Vector μ)     |
                      |  - Quantized Latent Representation (INT8 / INT16)             |
                      |                              |                                |
                      |                              v                                |
                      |  [Core 0: Satellite / LPWAN Uplink]                           |
                      |  - Framing (CRC-16, Timestamp, Sequence ID, Latent Bytes)     |
                      |  - Low-bandwidth dispatch (e.g., 16-32 bytes payload/window)  |
                      +------------------------------+--------------------------------+
                                                     |
                                                     | LPWAN / Iridium SBD
                                                     v
                      +---------------------------------------------------------------+
                      |                  SERVER-SIDE RECONSTRUCTION                   |
                      |                                                               |
                      |  - Latent-Shift Fine-Tuned 1D Transposed-Conv Decoder         |
                      |  - Fixed-point Dequantization & Drift Compensation            |
                      |  - Full Morphological Waveform Reconstruction (L samples)     |
                      |  - Clinical / Biological Feature Extraction                   |
                      |    (R-peak timing, heart rate variability, dive bradycardia)  |
                      +---------------------------------------------------------------+
```

---

## 2. Core Architectural Pillars (Harvard Edge-ML Guidelines)

### Pillar 1: Three-Bucket SRAM Budgeting
Embedded systems must adhere to strict zero-heap allocations (`malloc`/`new` forbidden in runtime loops) to eliminate memory fragmentation and OOM crashes during multi-month ocean deployments. We explicitly separate and profile peak memory into three distinct buckets:

| Bucket | Purpose | Memory Location | Typical Footprint | Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Bucket 1: Weights & Biases** | Model parameters | Flash / `.rodata` | ~15 - 45 KB | 16-byte aligned `constexpr` or static constant arrays mapped to Flash address space. **0 KB SRAM consumed**. |
| **Bucket 2: Intermediate Activations** | Feature maps between convolution layers | Internal SRAM (DRAM) | ~8 - 18 KB | Statically allocated, 16-byte aligned `tensor_arena` (or ping-pong double buffer). |
| **Bucket 3: Temporary Scratch Buffers** | SIMD vector acceleration workspace | Internal SRAM (DRAM) | ~1 - 4 KB | Pre-allocated scratchpad reserved for Xtensa LX7 Vector / PIE instructions via `esp-nn`. |

### Pillar 2: Deterministic Edge Encoding (No On-Device Sampling)
- **Training Phase:** A 1D Variational Autoencoder (VAE) is trained with strided 1D convolutions (strictly avoiding destructive global pooling) to learn a continuous, smooth, regularized latent manifold $\mathcal{Z}$.
- **MCU Deployment:** The stochastic reparameterization trick $z = \mu + \sigma \odot \epsilon$ ($\epsilon \sim \mathcal{N}(0, I)$) is **completely removed** from device firmware. The edge encoder deterministically computes and outputs only the quantized mean vector $\mu_q \in \mathbb{Z}^D$ (INT8 or INT16). This eliminates pseudo-random number generator overhead, floating-point math, and non-deterministic telemetry outputs.

### Pillar 3: Quantization-Aware Training (QAT) & Latent-Shift Compensation
- **Edge Encoder Quantization:** INT8 weights and activations with INT32 accumulators, with an option for high-resolution INT16 on the final latent bottleneck projection layer to preserve critical dynamic range.
- **Latent-Shift Fine-Tuning:** Fixed-point integer quantization introduces non-linear rounding errors ("latent drift"). Project Dolphin Hat utilizes a two-stage training loop:
  1. Train full floating-point 1D-VAE with QAT simulated quantization.
  2. Freeze the integer-quantized encoder (or its exact integer arithmetic simulation).
  3. Fine-tune the floating-point server-side decoder exclusively on the discrete quantized outputs $\mu_q$, allowing the decoder's weights to adapt directly to the discrete quantization grid.

### Pillar 4: Morphological Evaluation Suite
Signal compression in biomedical contexts cannot rely solely on mathematical distance metrics (MSE, PRD). The evaluation suite benchmarks:
- **PRD & PRDN:** Percent Root-Mean-Square Difference (normalized and unnormalized).
- **SNR / PSNR:** Reconstruction signal-to-noise ratio in decibels.
- **R-Peak / Systolic Peak Temporal Jitter:** Maximum and average temporal displacement ($\Delta t$) of detected physiological peaks.
- **Peak Amplitude Fidelity:** Relative error on peak heights ($|A - \hat{A}| / A$).
- **QRS / Peak Duration Fidelity:** Full Width at Half Maximum (FWHM) preservation.
- **Clinical Morphological Score:** Weighted physiological composite index.

### Pillar 5: ESP32-S3 Dual-Core Firmware Architecture
- **Core 0 (System Core):** Handles DMA-driven ADC sampling (e.g., 256 Hz ECG), circular window buffering, FreeRTOS queue dispatch, and satellite/LPWAN packet serialization.
- **Core 1 (Neural Compute Core):** Dedicated entirely to executing the 1D-CNN encoder with `MicroMutableOpResolver` (registering only `Conv2D`/`DepthwiseConv2D`, `Reshape`, `FullyConnected`, and `LeakyRelu`), instrumented with cycle-accurate timing and SRAM high-water mark logging.

---

## 3. Monorepo Layout

```
project-dolphin-hat/
├── README.md                      # Architectural documentation and specification
├── ml_pipeline/                   # Machine Learning and Quantization Pipeline (Python)
│   ├── __init__.py
│   ├── model.py                   # 1D-VAE, Deterministic Encoder, and Server Decoder
│   ├── quantization.py            # Integer quantization (INT8/INT16) & QAT helpers
│   ├── evaluate_morphology.py     # Morphological & physiological evaluation suite
│   ├── dataset.py                 # Physiological waveform generator & loaders
│   └── export_c_header.py         # Exporter for C++ Flash-aligned weights (.h)
├── firmware/                      # ESP-IDF C++ Firmware for ESP32-S3
│   ├── CMakeLists.txt
│   ├── sdkconfig.defaults
│   └── main/
│       ├── CMakeLists.txt
│       ├── memory_profiler.hpp    # 3-Bucket SRAM profiler & static arena manager
│       ├── encoder_engine.hpp     # TFLite Micro / esp-nn deterministic runner
│       ├── telemetry_packet.hpp   # LPWAN/Satellite packet structure and CRC-16
│       ├── dual_core_tasks.hpp    # Core 0 / Core 1 task pinout and IPC
│       └── main.cpp               # Firmware entry point
└── tests/                         # Hardware-In-The-Loop & Bit-Exact Verification
    ├── test_model.py              # Unit tests for VAE and deterministic encoder
    ├── test_morphology.py         # Unit tests for morphological evaluation metrics
    └── hil_verification.py        # Host-to-device bit-exact verification script
```

---

## 4. Quick Start

### 4.1 ML Pipeline (Python)
```bash
# Install dependencies
pip install torch numpy scipy

# Test model architecture and deterministic encoder
python -m unittest tests/test_model.py

# Evaluate morphological preservation metrics on physiological waveforms
python ml_pipeline/evaluate_morphology.py --demo
```

### 4.2 Firmware (ESP-IDF v5.x)
```bash
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py flash monitor
```
