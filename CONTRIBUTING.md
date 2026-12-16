# Contributing to SONAPSE-SUPERMIX-PRINCIPIA

1. **Preserve Research Integrity:** Never fabricate metrics, cherry-pick seeds, or hide negative/null results. Every benchmark claim must link to a machine-readable receipt under `results/` with dataset SHA-256 and reproduction commands.
2. **Controlled Ablations:** New mechanisms must pass matched-parameter / matched-compute ablations across >= 5 independent random seeds before becoming part of a default configuration.
3. **Run Tests Before Committing:**
   ```bash
   python -m pytest -q
   ```
4. **C99 Runtime Parity:** Any change to the `.prnc` container format or inference math must preserve numerical parity (`max |delta| < 1e-4` for FP32, exact greedy action parity) between Python and `runtime/c99/`.
