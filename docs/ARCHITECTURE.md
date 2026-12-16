# SONAPSE-SUPERMIX-PRINCIPIA Architecture

## Overview

`SONAPSE-SUPERMIX-PRINCIPIA` is a modular, CPU-first cybernetic neural architecture designed to turn hypotheses from the four Julian D. Michels manuscripts and prior `SONAPSE`/`SUPERMIX` programmes into falsifiable engineering tests.

```text
Multimodal Input -> MultimodalEncoderHub (principia.multimodal)
                         |
                         v
           AdaptiveSpatialConnectome (principia.core)
             +--- Synaptic W_rec * adj_mask (Dale's law, 8 topologies, delays)
             +--- SpatialNeuralField (principia.resonance: knn/hash/low_rank)
             +--- KuramotoOscillatorLayer (principia.oscillators: phase & R(t))
             +--- AssociativeAttractorMemory (principia.attractors: Hopfield slots)
                         |
                         v
        BoundedRecursiveProcessor + FunctionalSelfModel (principia.recursion / self_model)
                         |
                         v
       HomeostaticRegulator + EpistemicReasoningModule (principia.homeostasis / epistemic)
                         |
                         v
        Policy / World-Prediction / Value Heads -> .prnc v1 -> Python & ISO C99 Runtime
```

## Subsystems & Ablation Control

Every subsystem is independently toggled via `PrincipiaConfig` (`principia/config.py`):
- `use_resonance` (`SpatialNeuralField`): classical continuous spatial neural field with 7 kernels (`exponential`, `gaussian`, `inverse_distance`, `directional`, `mexican_hat`, `learnable`, `multiscale`) and O(N*k) k-NN / spatial-hash / low-rank acceleration.
- `use_oscillators` (`KuramotoOscillatorLayer`): classical Kuramoto phase synchronization and phase-gated synaptic routing.
- `use_attractors` (`AssociativeAttractorMemory` + `AttractorDiscoveryEngine`): trainable associative slots, novelty tracking, trajectory clustering, and repetition-pathology discrimination.
- `use_recursion` & `use_self_model`: bounded iterative refinement $z_t^{(k+1)}$ with convergence and confidence-based halting.
- `use_homeostasis`: $L_{\text{homeo}}$, E/I ratio monitoring, and unsupervised post-damage synaptic scaling.
- `use_epistemic`: separation of evidential propositions from user social pressure and safety constraints, with Bayesian belief tracking and 5-objective comparison.
- `use_geometry`: parameter-matched Euclidean, Hyperspherical, Hyperbolic Poincaré, Complex, and Quaternionic latent maps + Vietoris-Rips topological summaries.
- `use_local_plasticity` & `use_structural_plasticity`: Hebbian, Oja, three-factor eligibility, STDP, predictive local rules, and transactional reversible pruning/growth/lesioning.
