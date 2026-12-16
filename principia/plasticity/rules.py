"""PRINCIPIA-PLASTICITY: Local Hebbian, Oja, Three-Factor Eligibility, STDP, and Predictive local learning."""
from __future__ import annotations

import torch
import torch.nn as nn


class LocalPlasticityEngine(nn.Module):
    """Implements bounded local synaptic plasticity updates with eligibility traces and rollback."""

    def __init__(
        self,
        n_neurons: int,
        rule: str = "three_factor",
        lr: float = 0.005,
        decay: float = 1e-3,
        trace_decay: float = 0.85,
        weight_clip: float = 3.0,
    ) -> None:
        super().__init__()
        self.n_neurons = n_neurons
        self.rule = rule.lower()
        self.lr = float(lr)
        self.decay = float(decay)
        self.trace_decay = float(trace_decay)
        self.weight_clip = float(weight_clip)
        self.register_buffer("eligibility", torch.zeros(n_neurons, n_neurons, dtype=torch.float32))
        self._snapshot: torch.Tensor | None = None

    def reset_traces(self) -> None:
        self.eligibility.zero_()

    @torch.no_grad()
    def save_rollback_snapshot(self, W: torch.Tensor) -> None:
        self._snapshot = W.detach().clone()

    @torch.no_grad()
    def rollback(self, W: nn.Parameter) -> bool:
        if self._snapshot is None:
            return False
        W.data.copy_(self._snapshot)
        return True

    @torch.no_grad()
    def step_update(
        self,
        W: nn.Parameter,
        adj_mask: torch.Tensor,
        h_pre: torch.Tensor,
        h_post: torch.Tensor,
        modulator: float = 1.0,
        pred_error_vec: torch.Tensor | None = None,
    ) -> float:
        """Apply bounded local plasticity update masked to active connections.

        Supports: 'hebbian', 'oja', 'three_factor', 'stdp', 'predictive_local'.
        Returns mean absolute weight change.
        """
        # Batch average outer product: (N, N) where post is row, pre is col
        B = max(1, h_pre.shape[0])
        hebb = torch.matmul(h_post.t(), h_pre) / B

        if self.rule == "hebbian":
            dw = self.lr * hebb - self.decay * W.data
        elif self.rule == "oja":
            # Oja's rule: dW_ij = lr * (y_i x_j - y_i^2 W_ij)
            post_sq = (h_post * h_post).mean(dim=0)[:, None]
            dw = self.lr * (hebb - post_sq * W.data)
        elif self.rule == "three_factor":
            # dW = eta * M_t * e_ij - lambda * W_ij
            self.eligibility.mul_(self.trace_decay).add_(hebb)
            dw = self.lr * float(modulator) * self.eligibility - self.decay * W.data
        elif self.rule == "stdp":
            # Asymmetric temporal correlation: post(t)*pre(t-1) - 0.8 * pre(t)*post(t-1) approximation
            anti_hebb = torch.matmul(h_pre.t(), h_post) / B
            asym = hebb - 0.8 * anti_hebb
            self.eligibility.mul_(self.trace_decay).add_(asym)
            dw = self.lr * float(modulator) * self.eligibility - self.decay * W.data
        elif self.rule == "predictive_local":
            err = pred_error_vec if pred_error_vec is not None else (h_post - h_pre)
            err_corr = torch.matmul(err.t(), h_pre) / B
            dw = self.lr * err_corr - self.decay * W.data
        else:
            raise ValueError(f"Unknown plasticity rule {self.rule!r}")

        dw = dw * adj_mask
        # Bounded update step
        dw = dw.clamp(-0.05, 0.05)
        W.data.add_(dw).clamp_(-self.weight_clip, self.weight_clip)
        if not torch.isfinite(W.data).all():
            self.rollback(W)  # Numerical stability safeguard
            return 0.0
        return float(dw.abs().mean().item())
