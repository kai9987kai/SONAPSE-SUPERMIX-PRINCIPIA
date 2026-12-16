# SONAPSE-SUPERMIX-PRINCIPIA Research Roadmap

## Completed in v0.1.0
- Structured literature database covering all 4 Julian Michels manuscripts + 19 independent peer-reviewed references.
- Upstream inventory across 43 `kai9987kai` repositories with commit SHAs and preserved negative baselines.
- Full modular architecture (`core`, `resonance`, `oscillators`, `attractors`, `recursion`, `self_model`, `homeostasis`, `epistemic`, `geometry`, `memory`, `plasticity`, `multimodal`, `compression`, `runtime`, `environments`).
- `.prnc` v1 container format (SHA-256 checksummed, `f32`/`i8`/`i4`) with Python NumPy and strict ISO C99 parity-verified runtimes.
- Offline single-file `index.html` scientific workbench.
- 5-seed experimental evaluation across hypotheses H1–H10.

## Next Milestones
1. **External Replication & Larger Seeds:** Expand inconclusive arms to 15+ seeds using Twin-Lab style local multi-laptop workers.
2. **Real Biological Connectome Ingestion:** Validate `biological` vs `biological_null` (Maslov-Sneppen) on licensed FlyWire / C. elegans adjacency exports beyond coarsened proxies.
3. **WebAssembly Compilation:** Ship precompiled `principia_rt.wasm` alongside `index.html` once `wasi-sysroot` is bundled.
4. **Cross-Modal Language & Audio Scaling:** Evaluate `MultimodalEncoderHub` on larger `supermix-dataproject` multimodal shards (`paired_digits`, `tone_legend`, `mesh_passage`).
5. **PRINCIPIA-CORE (5–25 MB) Tier:** Scale validated subsystems after addressing any negative/null findings from v0.1.0.
