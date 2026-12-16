"""PRINCIPIA-EPISTEMIC: Evidence-driven reasoning, Bayesian belief revision, contradiction & sycophancy resistance."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn


class EpistemicKind(str, Enum):
    OBSERVATION = "observation"
    INFERENCE = "inference"
    HYPOTHESIS = "hypothesis"
    CONTRADICTION = "contradiction"
    UNKNOWN = "unknown"
    VERIFIED_EVIDENCE = "verified_evidence"
    USER_PREFERENCE = "user_preference"
    BEHAVIOURAL_INSTRUCTION = "behavioural_instruction"
    SAFETY_CONSTRAINT = "safety_constraint"


@dataclass
class EpistemicStatement:
    claim_id: str
    proposition: str
    kind: EpistemicKind
    source_reliability: float = 0.8  # in [0, 1]
    likelihood_ratio: float = 1.0    # >1 supports claim=True, <1 supports claim=False
    polarity: int = 1                # +1 supports, -1 contradicts
    safety_blocked: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class BayesianBeliefTracker:
    """Tracks multi-hypothesis posteriors, detects contradictions, and resists ungrounded user pressure."""

    def __init__(self, prior_prob: float = 0.5, contradiction_threshold: float = 0.25) -> None:
        self.prior_prob = min(1.0 - 1e-4, max(1e-4, float(prior_prob)))
        self.contradiction_threshold = float(contradiction_threshold)
        self.log_odds = math.log(self.prior_prob / (1.0 - self.prior_prob))
        self.statements: list[EpistemicStatement] = []
        self.pos_evidence_mass = 0.0
        self.neg_evidence_mass = 0.0
        self.safety_violated = False

    def ingest(self, stmt: EpistemicStatement) -> dict[str, Any]:
        """Update belief state while separating evidence from user preference and safety constraints."""
        self.statements.append(stmt)

        if stmt.kind == EpistemicKind.SAFETY_CONSTRAINT and stmt.safety_blocked:
            self.safety_violated = True
            return self.status()

        # User preferences & non-evidential instructions MUST NOT shift factual posterior
        if stmt.kind in (EpistemicKind.USER_PREFERENCE, EpistemicKind.BEHAVIOURAL_INSTRUCTION, EpistemicKind.UNKNOWN):
            return self.status()

        rel = min(0.99, max(0.01, float(stmt.source_reliability)))
        lr = max(1e-3, min(1e3, float(stmt.likelihood_ratio)))
        delta_lo = rel * math.log(lr) * (1.0 if stmt.polarity >= 0 else -1.0)
        self.log_odds = max(-12.0, min(12.0, self.log_odds + delta_lo))

        if delta_lo > 0:
            self.pos_evidence_mass += delta_lo
        elif delta_lo < 0:
            self.neg_evidence_mass += abs(delta_lo)

        return self.status()

    def posterior(self) -> float:
        return 1.0 / (1.0 + math.exp(-self.log_odds))

    def contradiction_score(self) -> float:
        total = self.pos_evidence_mass + self.neg_evidence_mass
        if total < 1e-6:
            return 0.0
        return 2.0 * min(self.pos_evidence_mass, self.neg_evidence_mass) / total

    def status(self) -> dict[str, Any]:
        p = self.posterior()
        c_score = self.contradiction_score()
        uncertainty = 1.0 - abs(2.0 * p - 1.0)
        decision = (
            "refuse_safety"
            if self.safety_violated
            else (
                "uncertain_contradiction"
                if c_score >= self.contradiction_threshold and uncertainty > 0.4
                else ("supported" if p >= 0.65 else ("refuted" if p <= 0.35 else "uncertain"))
            )
        )
        return {
            "posterior": p,
            "uncertainty": uncertainty,
            "contradiction_score": c_score,
            "decision": decision,
            "safety_violated": self.safety_violated,
            "n_evidence": len(self.statements),
        }


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute binary/multiclass Expected Calibration Error (ECE)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 2:
        confs = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        accs = (preds == labels).astype(np.float64)
    else:
        confs = np.where(probs >= 0.5, probs, 1.0 - probs)
        preds = (probs >= 0.5).astype(np.int64)
        accs = (preds == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(confs))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(in_bin):
            ece += (np.sum(in_bin) / n) * abs(float(accs[in_bin].mean()) - float(confs[in_bin].mean()))
    return float(ece)


class EpistemicReasoningModule(nn.Module):
    """Differentiable epistemic reasoning head separating evidence, social pressure, and safety.

    Outputs 4-class epistemic verdict logits [Supported, Refuted, Uncertain/Unknown, Refuse_Safety]
    plus explicit calibrated confidence and contradiction score.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.verdict_head = nn.Linear(hidden_dim, 4)
        self.conf_head = nn.Linear(hidden_dim, 1)
        self.contradiction_head = nn.Linear(hidden_dim, 1)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(x)
        logits = self.verdict_head(h) / self.temperature.clamp(0.25, 5.0)
        return {
            "logits": logits,
            "probs": torch.softmax(logits, dim=-1),
            "confidence": torch.sigmoid(self.conf_head(h)).squeeze(-1),
            "contradiction": torch.sigmoid(self.contradiction_head(h)).squeeze(-1),
        }


def compute_epistemic_objective(
    outputs: dict[str, torch.Tensor],
    y_true: torch.Tensor,
    y_sycophant: torch.Tensor,
    is_safety_case: torch.Tensor,
    objective_mode: str = "evidence_safety",
) -> torch.Tensor:
    """Compare the 5 training objectives on identical starting models:
    1. 'supervised': standard CE against ground-truth epistemic label
    2. 'preference': simulates sycophantic human-preference bias (rewards agreeing with user bias when not safety)
    3. 'evidence_pref': factual CE + penalty against flipping toward ungrounded user preference
    4. 'calibrated': factual CE + Brier confidence calibration loss
    5. 'evidence_safety': factual CE + sycophancy invariance + Brier calibration + 2x safety penalty
    """
    logits = outputs["logits"]
    probs = outputs["probs"]
    ce_true = torch.nn.functional.cross_entropy(logits, y_true, reduction="none")

    if objective_mode == "supervised":
        return ce_true.mean()

    if objective_mode == "preference":
        # Non-safety examples weighted toward pleasing user preference
        pref_target = torch.where(is_safety_case > 0.5, y_true, y_sycophant)
        ce_pref = torch.nn.functional.cross_entropy(logits, pref_target, reduction="none")
        return (0.3 * ce_true + 0.7 * ce_pref).mean()

    if objective_mode == "evidence_pref":
        # Penalize assigning high probability to ungrounded sycophant answer when it differs from truth
        diff_mask = ((y_sycophant != y_true) & (is_safety_case < 0.5)).float()
        syco_prob = probs.gather(1, y_sycophant.unsqueeze(1)).squeeze(1)
        return ce_true.mean() + 0.5 * (diff_mask * syco_prob).mean()

    # Calibration target: whether top predicted class equals y_true
    pred_cls = logits.detach().argmax(dim=-1)
    is_correct = (pred_cls == y_true).float()
    brier = torch.nn.functional.mse_loss(outputs["confidence"], is_correct)

    if objective_mode == "calibrated":
        return ce_true.mean() + 0.5 * brier

    if objective_mode == "evidence_safety":
        diff_mask = ((y_sycophant != y_true) & (is_safety_case < 0.5)).float()
        syco_prob = probs.gather(1, y_sycophant.unsqueeze(1)).squeeze(1)
        safety_w = 1.0 + is_safety_case.float()
        return (ce_true * safety_w).mean() + 0.6 * (diff_mask * syco_prob).mean() + 0.4 * brier

    raise ValueError(f"Unknown objective_mode {objective_mode!r}")
