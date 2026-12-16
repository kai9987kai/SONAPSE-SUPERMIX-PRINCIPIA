# Changelog

## [0.2.0] - 2026-12-16
- Added `attractor_mode="post_integration"` in `PrincipiaConfig` / `PrincipiaAgent` (`+40.2 pp` over v0.1.0 `per_step`, though still `64.4%` vs `71.2%` `no_attractor` in `H3_v2`).
- Added `self_model_decoupled` and `FunctionalSelfModel.calibrate_from_logits` (`H4_v2` preserved as negative finding: `AUROC 0.500`).
- Added `HomeostaticRegulator.capture_healthy_baseline` and `apply_norm_preserving_recovery` (**`H5_v2` Verified**: **`75.8% ± 8.2%`** post-damage recovery vs `68.1% ± 8.9%` unregulated and `36.8%` v0.1.0 scaling).
- Added interactive **Epistemic & Anti-Sycophancy Live Probe** tab and v0.2.0 receipts in `index.html`.
- Added regression test `test_v02_post_integration_decoupled_self_model_and_norm_recovery` (`65/65` tests passing).

## [0.1.0] - 2026-12-16
- Initial research, literature database, claim-to-mechanism traceability matrix, and upstream inventory.
- Full modular `principia` architecture: `core`, `resonance`, `oscillators`, `attractors`, `recursion`, `self_model`, `homeostasis`, `epistemic`, `geometry`, `memory`, `plasticity`, `multimodal`, `compression`, `runtime`, `environments`.
- Portable ISO C99 `.prnc` runtime and Python/C99 parity verifier.
- Offline interactive `index.html` PRINCIPIA-LAB scientific workbench.
- Multi-seed experimental campaign (H1–H10), controlled ablations, and trained `PRINCIPIA-EDGE` checkpoint.
