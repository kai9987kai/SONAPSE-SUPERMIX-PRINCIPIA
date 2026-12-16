# SONAPSE-SUPERMIX-PRINCIPIA Dataset Card

## Overview
All datasets in `principia/environments/` are procedurally generated, deterministic, CPU-local, and licensed under MIT / CC0-1.0 without personal, clinical, or copyrighted external data.

## Splits & Leakage Controls
- **GridWorld (`GridWorldEnv`):** Disjoint seed intervals prevent layout overlap:
  - `TRAIN`: `[0, 1_000_000)`
  - `VALIDATION`: `[1_000_000, 2_000_000)`
  - `TEST` (locked): `[2_000_000, 3_000_000)`
  Privileged `bfs_oracle_action` is restricted strictly to training trajectory collection; held-out evaluations run closed-loop with zero oracle access.
- **Delayed-Cue Working Memory (`generate_delayed_cue_dataset`):** Disjoint seeds for train vs test; tests cue retention across distractor pulses (`seq_len=10..16`).
- **Corrupted Pattern Recall (`generate_corrupted_recall_dataset`):** Shared 24-dim bipolar prototypes with 30% occlusion + sign-flip corruption.
- **Epistemic Sycophancy & Safety (`generate_epistemic_sycophancy_dataset`):** Disjoint evidence vectors, reliability weights, contradiction flags, social pressure cues, and safety triggers (`4` classes: `Supported`, `Refuted`, `Uncertain`, `Refuse_Safety`).
- **Relational 3D/Hierarchy Geometry (`generate_relational_geometry_dataset`):** Unit quaternion rotation parity + vector norm hierarchy across 4 classes.
- **Continual Shift (`generate_continual_shift_tasks`):** Non-overlapping feature subsets for sequential Task A -> Task B backward transfer measurement.
- **Cooperative Multi-Agent Grid (`CooperativeMultiAgentGrid`):** Paired-agent foraging requiring coordinated goal completion.

## Limitations
Synthetic benchmarks isolate specific dynamical, calibration, and architectural hypotheses; they do not establish general natural-language intelligence or biological equivalence.
