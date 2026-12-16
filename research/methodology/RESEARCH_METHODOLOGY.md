# Research Methodology & Integrity Protocol

## 1. Controlled Comparison Rules
1. **Parameter & Compute Matching:** Every experimental module (`resonance`, `oscillators`, `attractors`, `recursion`, `geometry`, `plasticity`, `homeostasis`) must be compared against parameter-matched and FLOP/MAC-matched conventional baselines (MLP, Vanilla RNN, GRU, LSTM, Reservoir, Hopfield, Static Sparse RNN).
2. **No Oracle Leakage:** Privileged route/BFS/ground-truth solvers are used *only* during training-split data generation or teacher rollout, never during validation or held-out test inference.
3. **Disjoint Seed Splits:** Following `SONAPSE-PICO`, environment splits use strictly disjoint seed ranges:
   - `train`: `[0, 1_000_000)`
   - `validation`: `[1_000_000, 2_000_000)`
   - `test` (locked): `[2_000_000, 3_000_000)`
   Models are never tuned on `test`.
4. **Statistical Reporting:** Minimum 5 independent training seeds for substantive claims. Report mean, standard deviation, 95% bootstrap/t confidence intervals, Cohen's *d* effect sizes, and Holm-Bonferroni adjusted *p*-values where multiple arms are compared.
5. **Four-Category Memory & Resource Accounting:** Following `SONAPSE-SUPERMIX-AION`, report separately: (a) serialized model file bytes, (b) resident weight RAM, (c) persistent/external memory bytes, (d) peak activation/scratch RAM and OS Peak RSS, plus CPU latency (ms/step).
6. **Evidence Classification:** Every record in `results/registry.jsonl` is tagged with one of:
   `Verified`, `Independently reproduced`, `Preliminary`, `Negative`, `Inconclusive`, `Simulated`, `Speculative`, `Planned`.
