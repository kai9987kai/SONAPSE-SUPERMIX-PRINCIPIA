"""PRINCIPIA-RESONANCE: Classical spatial neural field analogues with spatial acceleration."""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class SpatialNeuralField(nn.Module):
    """Distance- and phase-dependent classical neural field coupling.

    Computes:
        F_i = sum_{j in N(i)} K(d_ij) h_j cos(theta_j - theta_i) / (eps + sum_{j in N(i)} |K(d_ij)|)

    Supports 7 kernel families and 4 spatial acceleration strategies:
    - 'dense': exact all-pairs (suitable for N <= 256)
    - 'knn': k-nearest spatial neighbors O(N * k)
    - 'spatial_hash': 3D grid-voxel cell neighbors O(N * cell_occ)
    - 'low_rank': Nystrom landmark RBF approximation O(N * r)
    """

    def __init__(
        self,
        coords: torch.Tensor,
        kernel: str = "gaussian",
        field_range: float = 0.65,
        alpha: float = 0.35,
        accel: str = "knn",
        knn: int = 16,
        n_landmarks: int = 16,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.n_neurons = int(coords.shape[0])
        self.kernel_name = kernel
        self.field_range = max(1e-3, float(field_range))
        self.accel = accel
        self.knn = min(max(1, int(knn)), max(1, self.n_neurons - 1))
        self.n_landmarks = min(max(2, int(n_landmarks)), self.n_neurons)
        self.eps = eps

        self.alpha = nn.Parameter(torch.tensor(float(alpha), dtype=torch.float32))
        # Parameters for learnable / multiscale / directional kernels
        self.kernel_scales = nn.Parameter(torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32))
        self.dir_pref = nn.Parameter(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32))
        self.learnable_mlp = nn.Sequential(
            nn.Linear(1, 8),
            nn.Tanh(),
            nn.Linear(8, 1),
        )

        self.register_buffer("coords", coords.clone())
        self._build_spatial_index(coords)
        self.static_kernel = kernel not in ("directional", "learnable", "multiscale")
        if self.static_kernel:
            with torch.no_grad():
                if self.accel == "knn":
                    k_cached = self.eval_kernel(self.knn_dist, self.knn_diff)
                    self.register_buffer("k_cached", k_cached)
                    self.register_buffer("den_cached", (self.eps + k_cached.abs().sum(dim=-1)).unsqueeze(0))
                elif self.accel in ("dense", "spatial_hash"):
                    k_cached = self.eval_kernel(self.dist_full, self.diff_full)
                    if self.accel == "spatial_hash":
                        k_cached = k_cached * self.hash_mask
                    else:
                        k_cached = k_cached * (1.0 - torch.eye(self.n_neurons, device=coords.device))
                    self.register_buffer("k_cached", k_cached)
                    self.register_buffer("den_cached", (self.eps + k_cached.abs().sum(dim=-1)).unsqueeze(0))

    def _build_spatial_index(self, coords: torch.Tensor) -> None:
        N = coords.shape[0]
        diff = coords[:, None, :] - coords[None, :, :]  # (N, N, 3)
        dist = torch.linalg.norm(diff, dim=-1)
        self.register_buffer("dist_full", dist)
        self.register_buffer("diff_full", diff)

        # k-NN indices excluding self
        eye_inf = torch.eye(N, device=coords.device) * 1e9
        _, knn_idx = torch.topk(dist + eye_inf, k=self.knn, dim=-1, largest=False)
        self.register_buffer("knn_idx", knn_idx)  # (N, k)
        knn_dist = torch.gather(dist, 1, knn_idx)
        self.register_buffer("knn_dist", knn_dist)
        knn_diff = torch.gather(diff, 1, knn_idx.unsqueeze(-1).expand(-1, -1, 3))
        self.register_buffer("knn_diff", knn_diff)

        # Spatial hash: 3D voxel cell neighborhood adjacency mask (same or adjacent voxel)
        cell_size = max(0.15, self.field_range)
        voxel = torch.floor((coords + 1.0) / cell_size).to(torch.int64)
        v_diff = (voxel[:, None, :] - voxel[None, :, :]).abs().max(dim=-1).values
        hash_mask = (v_diff <= 1) & (torch.arange(N, device=coords.device)[:, None] != torch.arange(N, device=coords.device)[None, :])
        self.register_buffer("hash_mask", hash_mask.to(torch.float32))

        # Landmarks for low-rank Nystrom approximation
        idx_lm = torch.linspace(0, N - 1, steps=self.n_landmarks, dtype=torch.int64, device=coords.device)
        lm_coords = coords[idx_lm]
        lm_dist = torch.linalg.norm(coords[:, None, :] - lm_coords[None, :, :], dim=-1)
        self.register_buffer("lm_dist", lm_dist)

    def eval_kernel(self, d: torch.Tensor, diff_vec: torch.Tensor | None = None) -> torch.Tensor:
        r = self.field_range
        k = self.kernel_name
        if k == "exponential":
            return torch.exp(-d / r)
        if k == "gaussian":
            return torch.exp(-(d * d) / (2.0 * r * r))
        if k == "inverse_distance":
            return 1.0 / (1.0 + (d / r) ** 2)
        if k == "directional":
            base = torch.exp(-(d * d) / (2.0 * r * r))
            if diff_vec is None:
                return base
            u = diff_vec / (torch.linalg.norm(diff_vec, dim=-1, keepdim=True) + 1e-6)
            pref = self.dir_pref / (torch.linalg.norm(self.dir_pref) + 1e-6)
            align = 0.5 * (1.0 + torch.sum(u * pref, dim=-1))
            return base * align
        if k == "mexican_hat":
            s1 = torch.exp(-(d * d) / (2.0 * (0.6 * r) ** 2))
            s2 = 0.65 * torch.exp(-(d * d) / (2.0 * (1.4 * r) ** 2))
            return s1 - s2
        if k == "multiscale":
            w = torch.softmax(self.kernel_scales, dim=0)
            k1 = torch.exp(-(d * d) / (2.0 * (0.4 * r) ** 2))
            k2 = torch.exp(-(d * d) / (2.0 * r ** 2))
            k3 = torch.exp(-(d * d) / (2.0 * (2.0 * r) ** 2))
            return w[0] * k1 + w[1] * k2 + w[2] * k3
        if k == "learnable":
            d_norm = (d / r).unsqueeze(-1)
            return torch.sigmoid(self.learnable_mlp(d_norm).squeeze(-1)) * torch.exp(-0.5 * (d / r))
        raise ValueError(f"Unknown field kernel {k!r}")

    def forward(
        self,
        h: torch.Tensor,
        theta: torch.Tensor | None = None,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute spatial field drive alpha * F for batch (B, N)."""
        B, N = h.shape
        h_eff = h if active_mask is None else h * active_mask

        if self.accel == "knn":
            K = self.k_cached if self.static_kernel else self.eval_kernel(self.knn_dist, self.knn_diff)
            h_nbr = h_eff[:, self.knn_idx]  # (B, N, k)
            if theta is not None:
                th_nbr = theta[:, self.knn_idx]  # (B, N, k)
                phase_cos = torch.cos(th_nbr - theta.unsqueeze(-1))
                num = torch.sum(K.unsqueeze(0) * h_nbr * phase_cos, dim=-1)
            else:
                num = torch.sum(K.unsqueeze(0) * h_nbr, dim=-1)
            den = self.den_cached if self.static_kernel else (self.eps + torch.sum(K.abs(), dim=-1).unsqueeze(0))
            field = num / den
            return self.alpha * field

        if self.accel == "low_rank":
            # Low-rank Nystrom approximation using landmarks (real + cos/sin phase expansion)
            Phi = torch.exp(-(self.lm_dist ** 2) / (2.0 * self.field_range ** 2))  # (N, L)
            Phi = Phi / (Phi.sum(dim=-1, keepdim=True) + self.eps)
            if theta is not None:
                hc = h_eff * torch.cos(theta)
                hs = h_eff * torch.sin(theta)
                proj_c = torch.matmul(hc, Phi)  # (B, L)
                proj_s = torch.matmul(hs, Phi)  # (B, L)
                rec_c = torch.matmul(proj_c, Phi.t())
                rec_s = torch.matmul(proj_s, Phi.t())
                field = rec_c * torch.cos(theta) + rec_s * torch.sin(theta)
            else:
                proj = torch.matmul(h_eff, Phi)
                field = torch.matmul(proj, Phi.t())
            return self.alpha * field

        # Dense or spatial_hash masked computation
        if self.static_kernel:
            K = self.k_cached
            den = self.den_cached
        else:
            K = self.eval_kernel(self.dist_full, self.diff_full)  # (N, N)
            if self.accel == "spatial_hash":
                K = K * self.hash_mask
            else:
                eye = 1.0 - torch.eye(N, device=h.device, dtype=h.dtype)
                K = K * eye
            den = self.eps + torch.sum(K.abs(), dim=-1).unsqueeze(0)

        if theta is not None:
            # cos(th_j - th_i) = cos(th_i)cos(th_j) + sin(th_i)sin(th_j) avoids O(BN^2) outer tensor!
            c = torch.cos(theta)
            s = torch.sin(theta)
            num_c = torch.matmul(h_eff * c, K.t())
            num_s = torch.matmul(h_eff * s, K.t())
            num = c * num_c + s * num_s
        else:
            num = torch.matmul(h_eff, K.t())
        return self.alpha * (num / den)

    def compute_macs_estimate(self) -> int:
        if self.accel == "knn":
            return self.n_neurons * self.knn * 4
        if self.accel == "low_rank":
            return self.n_neurons * self.n_landmarks * 4
        if self.accel == "spatial_hash":
            return int(self.hash_mask.sum().item()) * 2
        return self.n_neurons * (self.n_neurons - 1) * 2
