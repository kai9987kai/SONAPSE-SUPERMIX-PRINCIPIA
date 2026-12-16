"""PRINCIPIA-TELOS (Recursion): Bounded recursive latent refinement with convergence & uncertainty halting."""
from __future__ import annotations

from typing import Any, Callable
import torch
import torch.nn as nn


class BoundedRecursiveProcessor(nn.Module):
    """Refines latent state z_t^(k+1) = f_theta(z_t^(k), x_proj, m_t, s_t) with termination guards."""

    def __init__(
        self,
        hidden_dim: int,
        self_dim: int = 32,
        max_depth: int = 3,
        halt_tol: float = 1e-3,
        uncertainty_threshold: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.self_dim = self_dim
        self.max_depth = max(1, int(max_depth))
        self.halt_tol = float(halt_tol)
        self.uncertainty_threshold = float(uncertainty_threshold)

        # Gated residual refinement block
        self.refine_cell = nn.GRUCell(hidden_dim + hidden_dim + self_dim, hidden_dim)
        self.residual_gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(
        self,
        z0: torch.Tensor,
        x_proj: torch.Tensor,
        m_fn: Callable[[torch.Tensor], tuple[torch.Tensor, dict[str, Any]]] | None = None,
        self_model: nn.Module | None = None,
        budget_steps: int | None = None,
        adaptive_halt: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run up to `max_depth` (or `budget_steps`) recursive steps with termination safeguards."""
        limit = self.max_depth if budget_steps is None else max(1, min(self.max_depth, int(budget_steps)))
        z = z0
        z_prev = z0
        deltas: list[float] = []
        confidences: list[float] = []
        last_self_preds: dict[str, torch.Tensor] | None = None
        last_mem_info: dict[str, Any] = {}
        steps_taken = 0

        for k in range(limit):
            steps_taken = k + 1
            if m_fn is not None:
                m, last_mem_info = m_fn(z)
            else:
                m = torch.zeros_like(z)

            if self_model is not None:
                nov = last_mem_info.get("novelty")
                last_self_preds = self_model(z, z_prev, mem_novelty=nov)
                s_vec = last_self_preds["self_embedding"]
                if s_vec.shape[-1] != self.self_dim:
                    if s_vec.shape[-1] > self.self_dim:
                        s_vec = s_vec[:, : self.self_dim]
                    else:
                        pad = torch.zeros(z.shape[0], self.self_dim - s_vec.shape[-1], device=z.device)
                        s_vec = torch.cat([s_vec, pad], dim=-1)
            else:
                s_vec = torch.zeros(z.shape[0], self.self_dim, device=z.device, dtype=z.dtype)

            inp = torch.cat([x_proj, m, s_vec], dim=-1)
            cand = self.refine_cell(inp, z)
            gate = torch.sigmoid(self.residual_gate(torch.cat([z, cand], dim=-1)))
            z_next = (1.0 - gate) * z + gate * cand

            delta = float((z_next - z).abs().mean().item())
            deltas.append(delta)
            z_prev = z
            z = z_next

            if last_self_preds is not None:
                conf = float(last_self_preds["confidence"].mean().item())
                confidences.append(conf)
            else:
                conf = 0.0

            # Adaptive termination safeguard during inference
            if adaptive_halt and not self.training and k >= 0:
                if delta < self.halt_tol:
                    break
                if last_self_preds is not None and (1.0 - conf) <= self.uncertainty_threshold and float(
                    last_self_preds["extra_compute_gain"].mean().item()
                ) < 0.0:
                    break

        return z, {
            "steps_taken": steps_taken,
            "deltas": deltas,
            "confidences": confidences,
            "self_preds": last_self_preds,
            "memory_info": last_mem_info,
        }
