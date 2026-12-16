# SONAPSE-SUPERMIX-PRINCIPIA Model Card

## Model Summary
- **Flagship Model:** `PRINCIPIA-EDGE` (`models/principia_edge_nav_fp32.prnc`, `models/principia_edge_nav_int8.prnc`)
- **Compact Distilled Tiers:** `PRINCIPIA-MICRO` (`70,544 B`), `PRINCIPIA-PICO` (`17,612 B`), `PRINCIPIA-NANO` (`4,108 B`)
- **Task:** 13×13 Partially Observable GridWorld Navigation (`55`-dim egocentric sensor, `4` discrete actions, `60` steps, `5` resources)
- **Training Data:** `96` procedural episodes from disjoint `TRAIN0` (`[0, 1M)`) + 1 batched `DAgger` round labeled by non-privileged `MapperExpert` (zero oracle leakage).

## Size, Four-Category Memory, and Latency Measurements
*(Measured via `tools/benchmark_runtime.py` on Windows 11 ARM64, Python 3.12.10, NumPy runtime):*

| Model Artifact | File Bytes | Resident Weight RAM | State + Kernel RAM | Peak Traced Load RAM | Step Latency | Locked TEST0 Success |
|---|---:|---:|---:|---:|---:|---:|
| `principia_edge_nav_fp32.prnc` (`EDGE`) | **1,148,852 B** (1.10 MB) | 1,146,268 B | 335,232 B | 3,815,491 B | 0.906 ms | 14.2% ± 3.4% (5 seeds) |
| `principia_edge_nav_int8.prnc` (`EDGE`) | **547,008 B** (534 KB) | 1,146,268 B (dequantized FP32) | 335,232 B | 3,817,187 B | 1.106 ms | C99 Parity 100% |
| `principia_micro_nav.prnc` (`MICRO`) | **70,544 B** | 148,636 B | 38,016 B | 459,668 B | 0.947 ms | 18.8% (distilled seed 11) |
| `principia_pico_nav.prnc` (`PICO` INT4) | **17,612 B** | 43,416 B | 9,600 B | 142,864 B | 0.523 ms | **27.1%** (distilled seed 11) |
| `principia_nano_nav.prnc` (`NANO` INT4) | **4,108 B** | 6,224 B | 1,152 B | 29,370 B | 0.143 ms | 0.0% (collapse boundary) |

## C99 Runtime Parity (`runtime/c99/principia_cli.exe`)
Verified across 12 test steps per model:
- `edge_int8`: `12/12` action parity (`100%`), max $|\Delta\text{logit}| = 8.94 \times 10^{-8}$
- `edge_fp32`: `12/12` action parity (`100%`), max $|\Delta\text{logit}| = 1.19 \times 10^{-7}$
- `pico_int4`: `12/12` action parity (`100%`), max $|\Delta\text{logit}| = 1.34 \times 10^{-7}$

## Intended Use & Limitations
Research artifact for CPU-local dynamical systems and edge quantization experiments. Not suitable for safety-critical robotics or autonomous navigation; `96`-episode training underfits the 13×13 POMDP relative to `MapperExpert` (`47.9%`) and `matched_mlp` (`19.2%`).
