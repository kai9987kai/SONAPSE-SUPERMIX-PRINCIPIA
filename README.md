# SONAPSE-SUPERMIX-PRINCIPIA

**Recursive, Resonant, Adaptive Cybernetic Intelligence Architecture**

[![CI](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PRINCIPIA/actions/workflows/ci.yml/badge.svg)](https://github.com/kai9987kai/SONAPSE-SUPERMIX-PRINCIPIA/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`SONAPSE-SUPERMIX-PRINCIPIA` is an open-source, CPU-first artificial intelligence research architecture and experimental platform that synthesizes verified mechanisms from the `SONAPSE` and `SUPERMIX` programmes with strictly classical, falsifiable mathematical interpretations of four research manuscripts by Julian D. Michels (`MICASA-5`, `MICRBT-4`, `MICTDO-12`, `MICPCI-3`).

> **Scientific Epistemic Stance:** Speculative physical or consciousness claims from source manuscripts are never treated as established properties of artificial systems. Where concepts originate in speculative physics (ephaptic field binding, Berry-phase topology, consciousness tensors), PRINCIPIA implements strictly classical mathematical analogues and subjects every mechanism to parameter-matched, multi-seed falsification tests. Negative and null results are preserved in full.

---

## Architecture Subsystems

- **`principia/core/` (`PRINCIPIA-CORE`)**: 3D adaptive spatial connectome with Dale's-law E/I populations, 8 topology families (`random_sparse`, `small_world`, `scale_free`, `modular`, `hierarchical`, `fractal`, `spatially_local`, `biological` + `biological_null` Maslov-Sneppen shuffler), optional conduction delays, neuromodulators, adaptive thresholds, and reversible transactional structural plasticity.
- **`principia/resonance/` (`PRINCIPIA-RESONANCE`)**: Continuous-time neural field coupling (`exponential`, `gaussian`, `inverse_distance`, `directional`, `mexican_hat`, `learnable`, `multiscale`) with `knn`, `spatial_hash`, `low_rank`, and cached `dense` spatial acceleration.
- **`principia/oscillators/` (`PRINCIPIA-OSCILLATOR`)**: Classical Kuramoto phase dynamics, local/global synchronization order parameter $R(t)$, travelling-wave gradient metric, and phase-gated communication channels.
- **`principia/attractors/` (`PRINCIPIA-ATTRACTOR`)**: Trainable continuous Hopfield associative memory, symmetry-guarded classical Hopfield energy check, and `AttractorDiscoveryEngine` (basin clustering, perturbation recovery, limit-cycle & repetition-pathology detection).
- **`principia/recursion/` & `principia/self_model/` (`PRINCIPIA-TELOS`)**: Bounded recursive latent refinement with convergence/uncertainty halting and functional self-state prediction.
- **`principia/homeostasis/` (`PRINCIPIA-HOMEOSTASIS`)**: 12-signal neural health telemetry, $L_{\text{homeo}}$ E/I regularization, and bounded synaptic scaling.
- **`principia/epistemic/` (`PRINCIPIA-EPISTEMIC`)**: Structured epistemic typing (`Observation`, `Inference`, `Hypothesis`, `Contradiction`, `Unknown`, `VerifiedEvidence`, `UserPreference`, `SafetyConstraint`), Bayesian belief tracking, and 5-objective anti-sycophancy comparison.
- **`principia/geometry/` (`PRINCIPIA-GEOMETRY`)**: Euclidean, Hyperspherical, Hyperbolic Poincaré ball, Complex, and Quaternionic (`SU(2)`) latent manifolds plus Vietoris-Rips persistent homology summaries.
- **`principia/memory/` & `principia/plasticity/`**: Multi-tier memory with exact byte accounting; Hebbian, Oja, three-factor eligibility trace, STDP, and predictive local rules with rollback safety.
- **`principia/multimodal/` & `principia/environments/`**: Modality encoders + Procrustes alignment; 13×13 POMDP `GridWorldEnv` (disjoint seed splits, dynamic hazards, rule shifts, sensor dropout), delayed-cue memory, corrupted recall, epistemic sycophancy, 3D rotational geometry, continual shift, and cooperative multi-agent tasks.
- **`principia/compression/` & `runtime/c99/`**: INT8/INT4/INT2/ternary quantization, pruning, SVD low-rank factorization, distillation, `.prnc` v1 SHA-256 container format, pure-NumPy runtime, and zero-dependency ISO C99 runtime verified to `< 2e-7` logit parity.
- **`index.html` (`PRINCIPIA-LAB`)**: Self-contained offline browser workbench for live 3D connectome, field, Kuramoto phase, attractor trajectory, GridWorld, `.prnc` inspection, and verified receipt exploration.

---

## Measured Multi-Seed Results (`seeds = [11, 23, 37, 53, 71]`)

Full machine-readable receipts live in [results/registry.jsonl](results/registry.jsonl) and [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md).

| Hypothesis | Outcome | Status | Key Measured Finding |
|---|---|---|---|
| **H1** Spatial field perturbation recovery | `Negative` | `hypothesis_supported = false` | Resonance clean `90.9%` vs matched-synapse `83.8%`; post-35%-lesion `67.1%` vs `69.8%` (`p = 0.627`). |
| **H2** Oscillator phase routing | `Negative` | `hypothesis_supported = false` | Continuous-time connectome without oscillators (`93.6%`) beat high-sync (`89.0%`, $R=0.881$) & intermediate-sync (`89.8%`, $R=0.826$); both beat matched GRU (`56.7%`). |
| **H3** Attractor noisy recall | `Negative` | `hypothesis_supported = false` | Per-step attractor blending degraded 6-step recall (`24.3%`) vs `no_attractor` (`71.2%`) and `HopfieldBaseline` (`58.7%`). |
| **H4** Recursive self-model calibration | `Negative` | `hypothesis_supported = false` | Coupled self-model ECE `0.176` (AUROC `0.431`) trailed single-pass softmax ECE `0.063` (AUROC `0.916`). |
| **H5** Homeostatic damage recovery | `Negative` | `hypothesis_supported = false` | Unsupervised synaptic scaling (`scale_rate=0.12`) pushed surviving weights into saturation (`36.8%` vs `68.1%` unregulated, `p = 0.0052`). |
| **H6** Evidence-grounded anti-sycophancy | **`Verified`** | **`hypothesis_supported = true`** | `evidence_safety` cut sycophancy from `98.1%` (`preference`) to **`0.82%`** (`p = 2.49e-10`), kept **`95.4%`** accuracy, lowered ECE from `0.374` (`supervised`) to **`0.042`**, and kept `97.1%` safety accuracy. |
| **H7** Geometric representations | **`Verified`** | **`hypothesis_supported = true`** | Parameter-matched `quaternion` (`32.6%`) outperformed `euclidean` (`22.0%`, **`+10.6 pp`**, Cohen's $d = 2.23$, Holm-Bonferroni $p = 0.0303$) on 3D rotational + hierarchy reasoning. |
| **H8** Continual adaptive plasticity | `Inconclusive` | `hypothesis_supported = false` | Backward transfer `-9.6 pp` (adaptive) vs `-10.9 pp` (static), `p = 0.504`. |
| **H9** `PRINCIPIA-EDGE` & C99 parity | **`Verified`** | **`hypothesis_supported = true`** | `PRINCIPIA-EDGE` FP32 (`1,148,852 B` = `1.10 MB`), INT8 (`547,008 B`), `MICRO` (`70,544 B`), `PICO` INT4 (`17,612 B`, `27.1%` GridWorld), `NANO` INT4 (`4,108 B`, `0.0%` collapse); **`100%` (12/12) C99 action parity** (`max |Δlogit| <= 1.34e-7`). |
| **H10** Low-budget GridWorld ablations | `Negative` | `hypothesis_supported = false` | At 96 training episodes, `matched_mlp` (`19.2%`) and `EDGE` (`14.2%`) beat `MICRO` (`5.8%`) and `GRU` (`9.6%`); `MapperExpert` (`47.9%`) outperformed all learned agents. |
| **H5_v2** Norm-preserving homeostatic recovery | **`Verified`** | **`hypothesis_supported = true`** | Captured-baseline norm-preserving recovery reached **`75.8% ± 8.2%`** post-damage vs `68.1% ± 8.9%` unregulated (`+7.7 pp`, up from `36.8%` in v0.1.0). |
| **H3_v2** Post-integration attractor recall | `Negative` | `hypothesis_supported = false` | Improved `+40.2 pp` over v0.1.0 (`24.3% -> 64.4%`, beating Hopfield `58.7%`), still trailed `no_attractor` (`71.2%`). |
| **H4_v2** Decoupled logit-aware self-model | `Negative` | `hypothesis_supported = false` | Detached calibration head collapsed (`AUROC = 0.500`, `ECE = 0.717`) vs direct softmax (`0.916`, `0.063`). |

---

## Quick Start (CPU-Only)

```powershell
# 1. Install package and test dependencies
python -m pip install -e ".[dev]"

# 2. Compile portable ISO C99 runtime (Windows MSYS2 UCRT64 or Linux GCC)
powershell -ExecutionPolicy Bypass -File scripts/build_c99.ps1
# Linux: gcc -std=c99 -O2 -Wall -Wextra -Werror runtime/c99/principia_rt.c runtime/c99/principia_cli.c -lm -o runtime/c99/principia_cli

# 3. Run regression tests & Python/C99 smoke parity
python -m pytest -q
python -m principia.cli smoke

# 4. Inspect trained models & run memory/latency profiler
python -m principia.cli inspect models/principia_edge_nav_int8.prnc
python tools/benchmark_runtime.py models/principia_edge_nav_int8.prnc

# 5. Open offline scientific workbench
# Open index.html directly in any browser
```

---

## Documentation & Provenance
- [Literature Database](research/literature/LITERATURE_DATABASE.md) & [JSON](research/literature/literature_database.json)
- [Claim-to-Mechanism Traceability Matrix](research/methodology/CLAIM_TRACEABILITY_MATRIX.md)
- [Preregistered Hypotheses (H1–H10)](research/hypotheses/HYPOTHESES.md)
- [Research Methodology](research/methodology/RESEARCH_METHODOLOGY.md)
- [Upstream SONAPSE/SUPERMIX Component Inventory](research/UPSTREAM_COMPONENT_INVENTORY.md)
- [Negative & Null Results Log](research/negative_results/NEGATIVE_RESULTS.md)
- [Architecture](docs/ARCHITECTURE.md) · [Model Card](docs/MODEL_CARD.md) · [Dataset Card](docs/DATASET_CARD.md) · [Reproduction Guide](docs/REPRODUCTION.md) · [Roadmap](docs/ROADMAP.md)
- [Third-Party Notices](THIRD_PARTY_NOTICES.md) · [Citation Metadata](CITATION.cff)
