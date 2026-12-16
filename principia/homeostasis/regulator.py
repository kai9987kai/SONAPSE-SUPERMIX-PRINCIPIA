"""PRINCIPIA-HOMEOSTASIS: Self-maintaining neural regulation, telemetry, and synaptic scaling."""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn


class HomeostaticRegulator(nn.Module):
    """Monitors neural health telemetry and applies bounded corrective regulation.

    Implements homeostatic objective:
        L_homeo = sum_i (h_bar_i - rho_i)^2 + lambda_w ||W||_2^2
    plus E/I balance penalty, adaptive target tracking, synaptic scaling, and dead-neuron repair.
    """

    def __init__(
        self,
        n_neurons: int,
        target_activity: float = 0.25,
        adaptive_target: bool = True,
        weight_decay: float = 1e-4,
        ei_balance_strength: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_neurons = n_neurons
        self.adaptive_target = adaptive_target
        self.weight_decay = float(weight_decay)
        self.ei_balance_strength = float(ei_balance_strength)

        self.register_buffer("rho_fixed", torch.full((n_neurons,), float(target_activity), dtype=torch.float32))
        if adaptive_target:
            self.rho_param = nn.Parameter(torch.full((n_neurons,), float(target_activity), dtype=torch.float32))
        else:
            self.rho_param = None
        self.register_buffer("ema_activity", torch.full((n_neurons,), float(target_activity), dtype=torch.float32))
        self.register_buffer("ema_var", torch.ones(n_neurons, dtype=torch.float32) * 0.1)
        self.register_buffer("healthy_row_norm", torch.ones(n_neurons, dtype=torch.float32))
        self.register_buffer("healthy_captured", torch.tensor(0, dtype=torch.int64))

    @torch.no_grad()
    def capture_healthy_baseline(self, h: torch.Tensor, connectome: Any) -> None:
        """Record pre-damage per-neuron activity and effective row norms for bounded recovery."""
        self.ema_activity.copy_(h.abs().mean(dim=0).clamp_min(1e-3))
        w_eff = connectome.effective_weights()
        self.healthy_row_norm.copy_(torch.linalg.norm(w_eff, dim=1).clamp_min(1e-3))
        self.healthy_captured.fill_(1)

    @torch.no_grad()
    def apply_norm_preserving_recovery(
        self,
        h: torch.Tensor,
        connectome: Any,
        rate: float = 0.25,
    ) -> dict[str, float]:
        """Recover post-lesion drive toward captured healthy row norms without runaway saturation."""
        w_eff = connectome.effective_weights()
        cur_norm = torch.linalg.norm(w_eff, dim=1).clamp_min(1e-4)
        target_norm = self.healthy_row_norm if int(self.healthy_captured.item()) == 1 else torch.ones_like(cur_norm)
        ratio = (target_norm / cur_norm).clamp(0.85, 1.35)
        scale = 1.0 + rate * (ratio - 1.0)
        scale = torch.where(connectome.active_mask > 0.5, scale, torch.ones_like(scale))
        connectome.W_rec.data.mul_(scale[:, None]).clamp_(-2.5, 2.5)
        return {"mean_recovery_scale": float(scale.mean().item()), "max_scale": float(scale.max().item())}

    def target_rho(self) -> torch.Tensor:
        if self.rho_param is not None:
            return self.rho_param.clamp(0.05, 0.8)
        return self.rho_fixed

    def compute_telemetry(
        self,
        h: torch.Tensor,
        W: torch.Tensor,
        dale_signs: torch.Tensor | None = None,
        osc_R: torch.Tensor | None = None,
        mem_interference: float = 0.0,
        pred_error: float = 0.0,
        uncertainty: float = 0.0,
        adj_mask: torch.Tensor | None = None,
        grad_norm: float = 0.0,
    ) -> dict[str, float]:
        """Collect all 12 monitored homeostatic telemetry quantities."""
        abs_h = h.abs()
        mean_act = float(abs_h.mean().item())
        act_var = float(h.var(unbiased=False).item())
        sat_frac = float((abs_h > 0.92).float().mean().item())
        dead_frac = float((abs_h.mean(dim=0) < 0.01).float().mean().item())

        if dale_signs is not None:
            exc_drive = float((W[:, dale_signs > 0].abs().sum()).item())
            inh_drive = float((W[:, dale_signs < 0].abs().sum()).item())
            ei_ratio = exc_drive / max(1e-6, inh_drive)
        else:
            ei_ratio = 1.0

        conn_density = float((adj_mask > 0).float().mean().item()) if adj_mask is not None else 1.0
        osc_coh = float(osc_R.mean().item()) if osc_R is not None else 0.0

        return {
            "mean_activity": mean_act,
            "activation_variance": act_var,
            "ei_ratio": ei_ratio,
            "saturation_fraction": sat_frac,
            "dead_neuron_fraction": dead_frac,
            "gradient_norm": float(grad_norm),
            "oscillatory_coherence": osc_coh,
            "memory_interference": float(mem_interference),
            "prediction_error": float(pred_error),
            "connectivity_density": conn_density,
            "computational_cost_proxy": float(W.numel() * conn_density),
            "internal_uncertainty": float(uncertainty),
        }

    def homeostatic_loss(
        self,
        h: torch.Tensor,
        W: torch.Tensor,
        dale_signs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute L_homeo = mean_i (h_bar_i - rho_i)^2 + lambda_w ||W||_2^2 + E/I penalty."""
        h_bar = h.abs().mean(dim=0)
        rho = self.target_rho()
        act_loss = torch.mean((h_bar - rho) ** 2)
        w_loss = self.weight_decay * torch.sum(W * W)
        loss = act_loss + w_loss
        if dale_signs is not None and self.ei_balance_strength > 0:
            exc = W[:, dale_signs > 0].abs().mean() if (dale_signs > 0).any() else torch.tensor(0.0, device=W.device)
            inh = W[:, dale_signs < 0].abs().mean() if (dale_signs < 0).any() else torch.tensor(0.0, device=W.device)
            loss = loss + self.ei_balance_strength * ((exc - inh) ** 2)
        return loss

    @torch.no_grad()
    def apply_synaptic_scaling(
        self,
        h: torch.Tensor,
        connectome: Any,
        scale_rate: float = 0.05,
        min_scale: float = 0.85,
        max_scale: float = 1.15,
    ) -> dict[str, float]:
        """Bounded multiplicative synaptic scaling & silent-neuron rescue following damage."""
        mean_i = h.abs().mean(dim=0)
        var_i = h.var(dim=0, unbiased=False)
        self.ema_activity.mul_(0.9).add_(0.1 * mean_i)
        self.ema_var.mul_(0.9).add_(0.1 * var_i)

        rho = self.target_rho()
        ratio = (rho / self.ema_activity.clamp_min(1e-3)).clamp(min_scale, max_scale)
        scale = 1.0 + scale_rate * (ratio - 1.0)
        active = connectome.active_mask
        scale = torch.where(active > 0.5, scale, torch.ones_like(scale))

        connectome.W_rec.data.mul_(scale[:, None])
        connectome.W_rec.data.clamp_(-3.0, 3.0)
        connectome.update_adaptive_thresholds(h, target_rate=float(rho.mean().item()), rate=scale_rate)

        return {
            "mean_scale": float(scale.mean().item()),
            "min_ema_act": float(self.ema_activity.min().item()),
            "max_ema_act": float(self.ema_activity.max().item()),
        }
