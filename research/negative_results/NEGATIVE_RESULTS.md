# Negative, Null, and Boundary Results Log

Every negative, null, or inconclusive finding from upstream integration audits and PRINCIPIA's own multi-seed CPU campaigns is preserved here permanently.

## Upstream Inherited Boundary Findings (Verified Before PRINCIPIA Training)

1. **U1 — Sub-1-bit Post-Training Quantization Collapse (`SONAPSE-SUPERMIX-GEOMETRIA` N1):** Post-training binary/INT2 replacement without QAT collapses GridWorld success from 83.2% to 0.0–4.7%.
2. **U2 — Coarsened Connectome Topology Equivalence (`SONAPSE-MORPHOGENESIS` / `PROMETHEUS-PRIME` R-CNS-006):** Coarsened biological adjacency matrices can perform identically to Maslov-Sneppen degree-preserving random shuffles.
3. **U3 — Unconstrained Rollout Drift (`SONAPSE-ONEIRIS`):** Long internal world-model rollouts drifted on inertial navigation (52–62/96 vs 96/96 reactive).
4. **U4 — Pilot Wave Protocol Null (`Supermix-Aether`):** Wave protocols averaged 16.7% vs 20.8% for scalar/phase controls.
5. **U5 — Surface Lexical Shortcut Collapse (`SONAPSE-AEGIS` / `PROMETHEUS-PRIME`):** Character n-grams score 80.4% on unscreened `lexical` vs 26.1% on spelling-controlled `lexical_hard`.

## PRINCIPIA v0.1.0 Experimental Negative, Null & Inconclusive Findings (5 Seeds)

1. **H1 (`Negative`): Spatial Field Coupling vs Compute-Matched Extra Synapses (`seeds=[11,23,37,53,71]`):**
   - Clean delayed-cue accuracy: Resonance `90.9% ± 6.5%` vs 2x-dense matched synapses `83.8% ± 15.3%`.
   - Post-35%-edge-lesion accuracy: Resonance `67.1% ± 6.3%` vs Matched Synapses `69.8% ± 12.7%` (mean diff `-2.70 pp`, 95% CI `[-16.95, +11.55] pp`, $p = 0.627$). Dense redundant synapses survived random edge removal slightly better than sparse + static field coupling.
2. **H2 (`Negative`): Kuramoto Oscillators on Delayed-Cue Working Memory:**
   - Continuous-time connectome *without* oscillators: `93.6% ± 0.6%`.
   - High-synchronization oscillators ($K=0.55$, $R=0.881$): `89.0% ± 6.9%` (`-4.58 pp`, $p=0.229$).
   - Intermediate-synchronization oscillators ($K=0.15$, $R=0.826$): `89.8% ± 8.3%` (`-3.83 pp`, $p=0.372$).
   - Note: Both continuous-time PRINCIPIA arms outperformed parameter-matched `GRU` (`56.7% ± 15.8%`), showing the continuous-time connectome—not Kuramoto phase coupling—drove the working-memory gain.
3. **H3 (`Negative`): Attractor Memory Injection Inside Short-Horizon Recurrence:**
   - On 6-step corrupted pattern recall (30% occlusion/noise): `no_attractor` scored `71.2% ± 3.6%` and `HopfieldBaseline` scored `58.7% ± 4.8%`, while `attractor` scored `24.3% ± 2.3%` (`-46.9 pp`, $p = 2.26 \times 10^{-5}$). Applying multi-step `AssociativeAttractorMemory` blending at every recurrent timestep washed out early sensory integration before weights could settle.
4. **H4 (`Negative`): Coupled Recursive Self-Model Confidence vs Single-Pass Softmax:**
   - Single-pass `baseline` achieved lower ECE (`0.063 ± 0.019`) and higher error-detection AUROC (`0.916 ± 0.038`) than `telos` (`ECE = 0.176 ± 0.085`, `AUROC = 0.431 ± 0.259`, $p=0.012$). Feeding the auxiliary `self_embedding` back into the GRU recursion destabilized optimization on short sequences compared to calibrated logit confidence.
5. **H5 (`Negative`): Unsupervised Post-Damage Synaptic Scaling:**
   - After 35% edge + 15% neuron ablation, 12 unsupervised iterations of `apply_synaptic_scaling` (`scale_rate=0.12`) degraded accuracy from `68.1% ± 8.9%` (unregulated) to `36.8% ± 6.6%` (`-31.3 pp`, $p = 0.0052$) by over-amplifying surviving recurrent weights into saturation.
6. **H8 (`Inconclusive`): Continual Learning Without Replay:**
   - Sequential Task A -> Task B backward transfer: Adaptive (`-9.6 ± 5.6 pp`) vs Static (`-10.9 ± 4.4 pp`), mean diff `+1.30 pp`, 95% CI `[-3.62, +6.22] pp`, $p = 0.504$.
7. **H9 (`Boundary`): `PRINCIPIA-NANO` (`4,108 B`, 16 neurons, INT4) GridWorld Collapse:**
   - `PRINCIPIA-NANO` achieved `0.0%` completion on 13×13 5-resource GridWorld (vs `27.1%` for `PRINCIPIA-PICO` at `17,612 B`).
8. **H10 (`Negative`): Low-Budget GridWorld Navigation (`96` episodes, `8` epochs):**
   - On 48 locked `TEST0` episodes: `matched_mlp` (`19.2% ± 7.4%`) and `PRINCIPIA-EDGE` (`14.2% ± 3.4%`) beat `PRINCIPIA-MICRO` (`5.8% ± 4.0%`), `matched_gru` (`9.6% ± 4.8%`), and all `MICRO` ablations (`4.2%–6.7%`). At 96 training episodes, recurrent/field inductive biases underfit relative to a reactive MLP, and `MapperExpert` (`47.9%`) outperformed all learned models.

## PRINCIPIA v0.2.0 Evolution Negative Findings (5 Seeds)

1. **H3_v2 (`Negative`): Post-Integration Attractor Recall (`64.4%` vs `71.2%`):**
   - Switching `AssociativeAttractorMemory` from `per_step` (`24.3%`) to `post_integration` (`64.4% ± 5.3%`) recovered `+40.2 pp` and beat `HopfieldBaseline` (`58.7%`), but still trailed `no_attractor` (`71.2% ± 3.6%`).
2. **H4_v2 (`Negative`): Decoupled Logit-Aware Self-Model (`ECE 0.717`, `AUROC 0.500`):**
   - Detached `logit_cal_net` collapsed to uninformative constant confidence (`AUROC = 0.500`, `ECE = 0.717`) compared to direct softmax confidence (`ECE = 0.063`, `AUROC = 0.916`).
