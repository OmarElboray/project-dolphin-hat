# Project Dolphin Hat v2.0 -- Agent Guidelines

## Tech Stack
- **Edge ML & Signal Pipeline**: Python 3.11, PyTorch (CPU), NumPy, SciPy, Matplotlib
- **Firmware**: C++17, ESP-IDF (Target: ESP32-S3, dual-core Xtensa LX7 @ 240 MHz, FreeRTOS)
- **CAD & Mechanical**: OpenSCAD, Wavefront OBJ/MTL, WebGL / HTML5 Canvas

## Directory Layout
- `firmware/`: ESP-IDF firmware project
  - `main/`: FreeRTOS dual-core tasks, integer Conv1D engine, telemetry packet structs, memory profiler
- `ml_pipeline/`: 1D-VAE training, INT8/INT16 quantization, focal loss, C-header export, benchmarks
- `tests/`: Unit tests (`test_model.py`, `test_morphology.py`) and HIL bit-exact verification
- `cad/`: Parametric OpenSCAD enclosure model, 3D mesh generator, and OBJ assembly
- `docs/figures/`: Publication-ready evaluation and architecture figures

## Exact Commands

### Build & Code Generation
```bash
# Export trained INT8 weights and quantization scales to C header
python ml_pipeline/export_c_header.py

# Generate 3D CAD mesh files (OBJ and MTL)
python cad/generate_cad_mesh.py

# Compile ESP-IDF firmware (requires ESP-IDF environment)
cd firmware && idf.py build
```

### Syntax, Lint & Typecheck
```bash
# Syntax verification across all Python modules
python -m py_compile ml_pipeline/*.py tests/*.py cad/*.py

# If mypy / ruff are installed in environment:
# mypy ml_pipeline tests
# ruff check .
```

### Tests & Benchmarks
```bash
# Run unit test suite (17/17 tests: morphology, triage buffer, FiLM decoder)
python -m unittest discover -s tests -p "test_*.py"

# Bit-exact integer Conv1D parity verification (Python vs C++ fixed-point)
python tests/hil_verification.py

# MAC count, latency & SRAM energy profiler
python ml_pipeline/energy_budget.py

# Synthetic multi-regime morphology benchmark (Normal, Bradycardia, PVC, Hypoxia)
python ml_pipeline/run_anomaly_benchmark.py --epochs-base 25 --epochs-finetune 12

# Real-world clinical ECG benchmark (MIT-BIH Record 208)
python ml_pipeline/real_waveform_benchmark.py --epochs-base 20 --epochs-finetune 12
```

## Hard Architectural Boundaries

1. **Zero Dynamic Allocation on MCU**:
   - Never use `malloc`, `calloc`, `realloc`, or `new` in firmware runtime paths (`encoder_engine.hpp`, `dual_core_tasks.hpp`). All buffers must be static or stack-allocated.

2. **Three-Bucket SRAM Partitioning**:
   - **Bucket 1 (Weights/Biases)**: Flash DROM via `DOLPHIN_FLASH_RODATA` (`const alignas(16)`). Must consume **0 bytes** of internal SRAM. Assert with `esp_ptr_in_drom()`.
   - **Bucket 2 (Activations)**: Static ping-pong arena strictly $\le 4\text{ KB}$ internal SRAM.
   - **Bucket 3 (SIMD Scratchpad)**: Pre-allocated scratchpad strictly $\le 4\text{ KB}$ for `esp-nn`.

3. **Deterministic Edge Encoding**:
   - Strip stochastic Gaussian sampling ($\epsilon \sim \mathcal{N}(0, I)$) from MCU firmware. The encoder must deterministically output quantized INT8 $\mu_q$ (16 bytes).

4. **Telemetry Frame Limits**:
   - Single-window frame: exactly 28 bytes.
   - Batched SuperFrame: exactly 196 bytes (`[15:12]` StatusFlags + `[11:0]` dive offset in seconds). Must stay within the 340-byte Iridium 9603 SBD limit.

5. **Secrets & Hygiene**:
   - Never commit or log `.env`, API credentials, or private keys.
