# Independent Reproduction Guide

## Prerequisites
- Python 3.10–3.12 (`numpy`, `scipy`, `torch` CPU, `pytest`)
- Optional for native runtime parity: `gcc` (MinGW-w64 / MSYS2 UCRT64 on Windows, or GCC/Clang on Linux)

## 1. Install & Verify Environment
```powershell
git clone https://github.com/kai9987kai/SONAPSE-SUPERMIX-PRINCIPIA.git
cd SONAPSE-SUPERMIX-PRINCIPIA
python -m pip install -e ".[dev]"
```

## 2. Build Portable C99 Runtime
```powershell
# Windows (MSYS2 UCRT64 GCC)
powershell -ExecutionPolicy Bypass -File scripts/build_c99.ps1

# Linux / macOS
gcc -std=c99 -O2 -Wall -Wextra -Werror runtime/c99/principia_rt.c runtime/c99/principia_cli.c -lm -o runtime/c99/principia_cli
```

## 3. Run Regression Tests & Smoke Parity
```powershell
python -m pytest -q
python -m principia.cli smoke
```

## 4. Reproduce Multi-Seed Benchmark Campaign (H1–H10)
```powershell
python -m experiments.run_campaign --seeds 5 --only ALL
python -m principia.cli evidence
```

## 5. Profile Model Size, 4-Category RAM & Latency
```powershell
python tools/benchmark_runtime.py models/principia_edge_nav_int8.prnc
```

## 6. Open Offline Workbench
Open `index.html` directly in any modern browser (Chrome, Edge, Firefox) with zero backend server required.
