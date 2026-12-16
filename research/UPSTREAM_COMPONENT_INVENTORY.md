# Upstream SONAPSE & SUPERMIX Reusable-Component Inventory

Inspected read-only from `https://github.com/kai9987kai` on `2026-12-16` (43 repositories inventoried; upstream projects remain completely unmodified). Full machine-readable inventory: [upstream_inventory.json](upstream_inventory.json).

| Repository | Commit SHA | License | Verified Capabilities & Negative Lessons | PRINCIPIA Reuse Decision |
|---|---|---|---|---|
| `SONAPSE-central` | `b7f519ed` | MIT | Longitudinal research index, `canonical_truth.json`, mechanism selection matrix | Reuse schema & evidence discipline |
| `SUPERMIX-central` | `7e037f97` | MIT | Longitudinal ML/MoE evaluation index, CPU-bounded disclaimers | Reuse reporting conventions |
| `SONAPSE-PICO` | `fce93a2b` | MIT | 13x13 POMDP GridWorld (disjoint seed ranges), GRU-256 INT4 QAT (`129,896 B`, 80.7% test), `.pico` v1 spec, clean-process evaluator | **Integrate** clean-room GridWorld task & `.pico` v1 interoperability |
| `sonapse-pico-c99` | `33b678ed` | MIT / Other | Pure ISO C99 runtime, FIPS 180-4 SHA-256, `FP32`/`PACKED`/`MMAP_STREAM` modes, 100% action parity | **Integrate** C99 parity-testing methodology & `.prnc` C99 runtime |
| `SONAPSE-PICO-ASCENT` | `81e0e516` | MIT / Other | Sub-5KB `core28_5k` (67.7% clean), `c548` EgoConsensus filter (+59-65 pp noisy recovery), paired McNemar stats | **Integrate** sensory consensus filter & paired-seed bootstrap tooling |
| `SONAPSE-MORPHOGENESIS` | `51e2a9f8` | Apache-2.0 | Vectorized `CompiledConnectomeEngine`, transactional reversible mutations, Maslov-Sneppen null controls (`R-CNS-006`) | **Integrate** vectorized connectome ops, reversible mutation log, Maslov-Sneppen null |
| `SONAPSE-SUPERMIX-GEOMETRIA` | `8121afe9` | Other | Row-wise INT8/4/3/2/ternary bit-packing; **Negative lessons N1-N7**: post-hoc sub-1-bit PTQ collapses without QAT; Grassmann readout didn't beat GRU on simple GridWorld | **Integrate** bit-packing & QAT; target geometry strictly at relational/3D tasks |
| `SONAPSE-SUPERMIX-AION` | `597c9dae` | MIT | Cost-aware intervention utility `V(i,s)`, 4-category memory accounting, zero oracle leakage | **Integrate** 4-category memory audit & budgeted recursive halting |
| `SONAPSE-SUPERMIX-APEX` | `9c710e9f` | MIT | Courier terrain-edit & sensor-shift perturbation assays | **Integrate** dynamic obstacle/terrain-edit & sensor-corruption benchmarks |
| `SONAPSE-SUPERMIX-PROMETHEUS-PRIME` | `42f830d1` | Apache-2.0 / MIT | `EvidenceGuidedArchitectureController`, Procrustes cross-modal alignment | **Integrate** evidence-guided component gating & cross-modal alignment |
| `SONAPSE-ONEIRIS` | `c56db8fe` | MIT | **Negative lesson**: unconstrained long internal rollouts drift (`52-62/96` vs `96/96` reactive) | **Constrain** rollout horizon in `self_model` and test bounded depth |
| `SONAPSE-AXIOM` | `55ba38ae` | MIT | **Negative lesson**: threshold neuron interpreter was 7.7x slower than software interpreter; matched-compute controls | Enforce matched-compute baselines & honest runtime latency reporting |
| `supermix-dataproject` | `950ad8ee` | MIT / CC0-1.0 | Deterministic synthetic multimodal generators (text, image, audio, table, motion, contrast) | **Integrate** deterministic multimodal benchmark generator |
| `Supermix-Aether` | `d0c8411d` | MIT | 7-control communication stress suite, delayed-cue 3D navigation; **Negative lesson**: pilot wave protocol did not beat scalar (`16.7%` vs `20.8%`) | Use delayed-cue routing & 7-control ablation rigor on `resonance`/`oscillators` |
| `SONAPSE-SCX` | `2c836e2b` | MIT | Versioned connectome state/RNG/mutation checkpoint schema | **Integrate** full dynamic state + topology + RNG checkpoint serialization |
| `SUPERMIX-ANTIPODE` | `6199ad9f` | Apache-2.0 | Failure-driven negative memory & calibration training | **Integrate** failure replay & counterexample calibration into `epistemic` |
| `SONAPSE-FRACTAL` | `34350b38` | MIT | Single-file offline interactive HTML connectome simulator | **Inspire** `index.html` offline PRINCIPIA-LAB workbench |
