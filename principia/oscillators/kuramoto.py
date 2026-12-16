"""PRINCIPIA-OSCILLATOR: Classical Kuramoto phase-coupled oscillator dynamics."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class KuramotoOscillatorLayer(nn.Module):
    """Classical Kuramoto phase synchronization and phase-gated communication channels.

    Dynamics:
        d(theta_i)/dt = omega_i + (K / N_eff_i) * sum_j A_ij sin(theta_j - theta_i) + beta * h_i
    """

    def __init__(
        self,
        n_neurons: int,
        adj_mask: torch.Tensor,
        coupling: float = 0.45,
        freq_mean: float = 1.0,
        freq_std: float = 0.25,
        dt: float = 0.2,
        phase_steps: int = 2,
        cross_freq_ratio: float = 2.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.n_neurons = n_neurons
        self.dt = float(dt)
        self.phase_steps = max(1, int(phase_steps))
        self.cross_freq_ratio = float(cross_freq_ratio)

        gen = torch.Generator().manual_seed(seed)
        omega = freq_mean + freq_std * torch.randn(n_neurons, generator=gen)
        self.omega = nn.Parameter(omega)
        self.coupling = nn.Parameter(torch.tensor(float(coupling), dtype=torch.float32))
        self.activity_to_freq = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.gate_sharpness = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        self.register_buffer("adj_mask", adj_mask.clone())

    def init_phase(self, batch_size: int, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_neurons, device=device)

    def step(
        self,
        theta: torch.Tensor,
        h: torch.Tensor | None = None,
        adj_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance Kuramoto phase states over `phase_steps` Euler substeps."""
        A = adj_override if adj_override is not None else self.adj_mask
        deg = A.sum(dim=-1).clamp_min(1.0)
        K_eff = self.coupling.clamp(0.0, 5.0)
        sub_dt = self.dt / self.phase_steps
        cur = theta
        drive = self.activity_to_freq * h if h is not None else 0.0

        for _ in range(self.phase_steps):
            # sin(theta_j - theta_i) = cos(theta_i)*sin(theta_j) - sin(theta_i)*cos(theta_j)
            c = torch.cos(cur)
            s = torch.sin(cur)
            sum_s = torch.matmul(s, A.t())
            sum_c = torch.matmul(c, A.t())
            coupling_term = (c * sum_s - s * sum_c) / deg.unsqueeze(0)
            # Optional weak cross-frequency 2:1 harmonic term
            c2 = torch.cos(self.cross_freq_ratio * cur)
            s2 = torch.sin(self.cross_freq_ratio * cur)
            harmonic = 0.1 * (c2 * torch.matmul(s2, A.t()) - s2 * torch.matmul(c2, A.t())) / deg.unsqueeze(0)
            dtheta = self.omega.unsqueeze(0) + drive + K_eff * (coupling_term + harmonic)
            cur = torch.remainder(cur + sub_dt * dtheta + math.pi, 2.0 * math.pi) - math.pi
        return cur

    def phase_routing_gate(self, theta: torch.Tensor) -> torch.Tensor:
        """Compute batch-averaged phase alignment gate in [0, 1] for synaptic routing."""
        # For batch mean phase coherence: 0.5 * (1 + cos(theta_i - theta_j))
        th_mean = torch.atan2(torch.sin(theta).mean(dim=0), torch.cos(theta).mean(dim=0))
        diff = th_mean[:, None] - th_mean[None, :]
        g = 0.5 * (1.0 + torch.cos(diff))
        return torch.pow(g.clamp_min(1e-4), self.gate_sharpness.clamp(0.25, 3.0))

    @staticmethod
    def order_parameter(theta: torch.Tensor) -> torch.Tensor:
        """Kuramoto global synchronization order parameter R(t) in [0, 1]."""
        re = torch.cos(theta).mean(dim=-1)
        im = torch.sin(theta).mean(dim=-1)
        return torch.sqrt(re * re + im * im + 1e-12)

    @staticmethod
    def local_order_parameter(theta: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        """Local neighborhood order parameter averaged across neurons."""
        deg = adj_mask.sum(dim=-1).clamp_min(1.0)
        re = torch.matmul(torch.cos(theta), adj_mask.t()) / deg.unsqueeze(0)
        im = torch.matmul(torch.sin(theta), adj_mask.t()) / deg.unsqueeze(0)
        return torch.sqrt(re * re + im * im + 1e-12).mean(dim=-1)

    @staticmethod
    def travelling_wave_metric(theta: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Measure spatial phase gradient correlation (0 = incoherent/global sync, >0 = wave)."""
        # Project sin/cos onto coordinates to estimate spatial phase wave amplitude
        re = torch.cos(theta)
        im = torch.sin(theta)
        proj_re = torch.matmul(re, coords) / theta.shape[-1]
        proj_im = torch.matmul(im, coords) / theta.shape[-1]
        return torch.sqrt((proj_re ** 2 + proj_im ** 2).sum(dim=-1) + 1e-12)
