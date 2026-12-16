"""PRINCIPIA-TELOS (Self-Model): Functional internal state, uncertainty, damage, and outcome prediction.

Does NOT claim subjective consciousness or sentience; models strictly measurable
computational properties of the network's own hidden dynamics.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class FunctionalSelfModel(nn.Module):
    """Predicts internal network diagnostics and expected value of extra computation."""

    def __init__(self, hidden_dim: int, context_dim: int = 8) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim

        # Input: [h (D), h_prev (D), step_telemetry (4: mean_act, var_act, mem_novelty, osc_R)]
        in_dim = 2 * hidden_dim + 4
        bottleneck = max(16, min(64, hidden_dim // 2))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, bottleneck),
            nn.Tanh(),
            nn.Linear(bottleneck, bottleneck),
            nn.Tanh(),
        )
        # Multi-head functional self-predictions
        self.next_latent_head = nn.Linear(bottleneck, hidden_dim)
        self.activity_stats_head = nn.Linear(bottleneck, 2)  # [pred_mean_abs, pred_var]
        self.error_pred_head = nn.Linear(bottleneck, 1)      # predicted prediction-error
        self.confidence_head = nn.Linear(bottleneck, 1)      # decision confidence logit
        self.damage_head = nn.Linear(bottleneck, 1)          # internal damage/malfunction logit
        self.compute_gain_head = nn.Linear(bottleneck, 1)    # expected gain of another recursive step
        self.mem_rel_head = nn.Linear(bottleneck, 1)         # memory reliability logit
        self.context_head = nn.Linear(bottleneck, context_dim)
        # Logit-aware epistemic calibration head: [max_prob, entropy_norm, margin, latent_delta] -> calibrated confidence
        self.logit_cal_net = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

    def calibrate_from_logits(
        self,
        logits: torch.Tensor,
        h: torch.Tensor,
        h_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Non-intrusive confidence estimator combining output distribution geometry and state stability."""
        probs = torch.softmax(logits.detach(), dim=-1)
        max_p = probs.max(dim=-1).values
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1) / max(1.0, float(torch.log(torch.tensor(float(probs.shape[-1])))))
        if probs.shape[-1] >= 2:
            top2 = torch.topk(probs, k=2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
        else:
            margin = max_p
        delta = (h.detach() - h_prev.detach()).abs().mean(dim=-1) if h_prev is not None else torch.zeros_like(max_p)
        feats = torch.stack([max_p, ent, margin, delta], dim=-1)
        return torch.sigmoid(self.logit_cal_net(feats)).squeeze(-1)

    def forward(
        self,
        h: torch.Tensor,
        h_prev: torch.Tensor,
        mem_novelty: torch.Tensor | None = None,
        osc_R: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B = h.shape[0]
        mean_act = h.abs().mean(dim=-1, keepdim=True)
        var_act = h.var(dim=-1, unbiased=False, keepdim=True)
        nov = mem_novelty.unsqueeze(-1) if mem_novelty is not None else torch.zeros(B, 1, device=h.device)
        coh = osc_R.unsqueeze(-1) if osc_R is not None else torch.zeros(B, 1, device=h.device)
        feats = torch.cat([h, h_prev, mean_act, var_act, nov, coh], dim=-1)
        s = self.encoder(feats)
        return {
            "self_embedding": s,
            "pred_next_latent": self.next_latent_head(s),
            "pred_activity_stats": torch.sigmoid(self.activity_stats_head(s)),
            "pred_error": torch.nn.functional.softplus(self.error_pred_head(s)).squeeze(-1),
            "confidence": torch.sigmoid(self.confidence_head(s)).squeeze(-1),
            "damage_prob": torch.sigmoid(self.damage_head(s)).squeeze(-1),
            "extra_compute_gain": torch.tanh(self.compute_gain_head(s)).squeeze(-1),
            "memory_reliability": torch.sigmoid(self.mem_rel_head(s)).squeeze(-1),
            "task_context": self.context_head(s),
        }

    def self_model_loss(
        self,
        preds: dict[str, torch.Tensor],
        actual_next_h: torch.Tensor,
        actual_correct: torch.Tensor | None = None,
        actual_damaged: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Train self-model to predict future latent states, activity, error, confidence, and damage."""
        loss_latent = torch.nn.functional.mse_loss(preds["pred_next_latent"], actual_next_h.detach())
        target_stats = torch.stack(
            [actual_next_h.detach().abs().mean(dim=-1), actual_next_h.detach().var(dim=-1, unbiased=False)],
            dim=-1,
        ).clamp(0.0, 1.0)
        loss_stats = torch.nn.functional.mse_loss(preds["pred_activity_stats"], target_stats)
        actual_err = (preds["pred_next_latent"].detach() - actual_next_h.detach()).pow(2).mean(dim=-1)
        loss_err = torch.nn.functional.mse_loss(preds["pred_error"], actual_err)
        total = loss_latent + 0.5 * loss_stats + 0.5 * loss_err
        if actual_correct is not None:
            total = total + torch.nn.functional.binary_cross_entropy(
                preds["confidence"].clamp(1e-4, 1.0 - 1e-4), actual_correct.float()
            )
        if actual_damaged is not None:
            total = total + torch.nn.functional.binary_cross_entropy(
                preds["damage_prob"].clamp(1e-4, 1.0 - 1e-4), actual_damaged.float()
            )
        return total
