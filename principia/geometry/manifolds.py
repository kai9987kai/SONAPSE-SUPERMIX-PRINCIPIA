"""PRINCIPIA-GEOMETRY: Euclidean, Hyperspherical, Hyperbolic (Poincare), Complex, Quaternionic, and Topological modules.

All representations are classical mathematical manifolds and geometric phase analogues,
not quantum memory or physical field claims.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def poincare_exp_map(v: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Exponential map from tangent space at origin to the Poincare ball of curvature -c."""
    sqrt_c = c ** 0.5
    norm_v = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-7)
    scale = torch.tanh(sqrt_c * norm_v) / (sqrt_c * norm_v)
    y = v * scale
    # Keep strictly inside open ball
    max_norm = (1.0 - 1e-4) / sqrt_c
    yn = torch.linalg.norm(y, dim=-1, keepdim=True)
    return torch.where(yn > max_norm, y * (max_norm / yn.clamp_min(1e-7)), y)


def poincare_distance(x: torch.Tensor, y: torch.Tensor, c: float = 1.0) -> torch.Tensor:
    """Geodesic distance in the Poincare ball model."""
    sq_x = torch.sum(x * x, dim=-1, keepdim=True)
    sq_y = torch.sum(y * y, dim=-1, keepdim=True)
    sq_diff = torch.sum((x - y) ** 2, dim=-1, keepdim=True)
    denom = ((1.0 - c * sq_x).clamp_min(1e-5)) * ((1.0 - c * sq_y).clamp_min(1e-5))
    arg = (1.0 + 2.0 * c * sq_diff / denom).clamp_min(1.0 + 1e-6)
    return (1.0 / (c ** 0.5)) * torch.acosh(arg).squeeze(-1)


def hamilton_product(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Quaternion Hamilton product over last dimension (..., 4) = (r, i, j, k)."""
    r1, x1, y1, z1 = q1.unbind(dim=-1)
    r2, x2, y2, z2 = q2.unbind(dim=-1)
    r = r1 * r2 - x1 * x2 - y1 * y2 - z1 * z2
    x = r1 * x2 + x1 * r2 + y1 * z2 - z1 * y2
    y = r1 * y2 - x1 * z2 + y1 * r2 + z1 * x2
    z = r1 * z2 + x1 * y2 - y1 * x2 + z1 * r2
    return torch.stack([r, x, y, z], dim=-1)


class QuaternionLinear(nn.Module):
    """Parameter-matched quaternion linear layer operating on (B, 4*M) -> (B, 4*N)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        assert in_features % 4 == 0 and out_features % 4 == 0
        self.in_q = in_features // 4
        self.out_q = out_features // 4
        scale = 1.0 / np.sqrt(max(1, in_features))
        self.weight = nn.Parameter(torch.randn(self.out_q, self.in_q, 4) * scale)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        xq = x.view(B, 1, self.in_q, 4)
        wq = self.weight.unsqueeze(0)  # (1, out_q, in_q, 4)
        prod = hamilton_product(wq, xq).sum(dim=2)  # (B, out_q, 4)
        return prod.reshape(B, self.out_q * 4) + self.bias


class ComplexLinear(nn.Module):
    """Complex-valued linear layer on interleaved real/imag (B, 2*M) -> (B, 2*N)."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        assert in_features % 2 == 0 and out_features % 2 == 0
        in_c, out_c = in_features // 2, out_features // 2
        self.wr = nn.Linear(in_c, out_c, bias=False)
        self.wi = nn.Linear(in_c, out_c, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr, xi = torch.chunk(x, 2, dim=-1)
        yr = self.wr(xr) - self.wi(xi)
        yi = self.wr(xi) + self.wi(xr)
        return torch.cat([yr, yi], dim=-1) + self.bias


class GeometricLatentLayer(nn.Module):
    """Unified geometric latent transform supporting Euclidean, Hyperspherical, Hyperbolic, Complex, and Quaternion."""

    def __init__(self, dim: int, geometry_type: str = "euclidean", c: float = 1.0) -> None:
        super().__init__()
        self.geometry_type = geometry_type.lower()
        self.c = float(c)
        self.dim = dim
        if self.geometry_type == "quaternion":
            assert dim % 4 == 0, "Quaternion geometry requires dim divisible by 4"
            self.map_layer: nn.Module = QuaternionLinear(dim, dim)
        elif self.geometry_type == "complex":
            assert dim % 2 == 0, "Complex geometry requires dim divisible by 2"
            self.map_layer = ComplexLinear(dim, dim)
        else:
            self.map_layer = nn.Linear(dim, dim)
        # Path-dependent geometric phase accumulator state (classical analogue)
        self.phase_proj = nn.Linear(dim, dim // 2 if dim >= 2 else 1)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        if self.geometry_type == "hyperspherical":
            return torch.nn.functional.normalize(z, dim=-1)
        if self.geometry_type == "hyperbolic":
            return poincare_exp_map(z, c=self.c)
        if self.geometry_type == "quaternion":
            B = z.shape[0]
            q = z.view(B, -1, 4)
            q = torch.nn.functional.normalize(q, dim=-1)
            return q.view(B, -1)
        if self.geometry_type == "complex":
            return torch.tanh(z)
        return torch.tanh(z)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.map_layer(z)
        return self.project(out)

    def similarity(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if self.geometry_type == "hyperbolic":
            return -poincare_distance(self.project(a), self.project(b), c=self.c)
        if self.geometry_type == "hyperspherical":
            return torch.sum(
                torch.nn.functional.normalize(a, dim=-1) * torch.nn.functional.normalize(b, dim=-1),
                dim=-1,
            )
        return -torch.sum((a - b) ** 2, dim=-1)


def persistent_homology_summary(points: np.ndarray, thresholds: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)) -> dict[str, Any]:
    """Compute lightweight Vietoris-Rips Betti-0 (connected components) & Betti-1 proxy curve over point cloud."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n == 0:
        return {"betti0": [], "cycle_excess": [], "persistence_score": 0.0}
    dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    scale = float(np.max(dmat)) + 1e-8
    dnorm = dmat / scale

    b0_curve = []
    b1_proxy = []
    for r in thresholds:
        adj = (dnorm <= r) & (~np.eye(n, dtype=bool))
        # Connected components via BFS
        visited = np.zeros(n, dtype=bool)
        comps = 0
        for s in range(n):
            if not visited[s]:
                comps += 1
                stack = [s]
                visited[s] = True
                while stack:
                    u = stack.pop()
                    for v in np.where(adj[u])[0]:
                        if not visited[v]:
                            visited[v] = True
                            stack.append(int(v))
        edges = int(adj.sum() // 2)
        # Graph Euler characteristic proxy: b1 >= edges - n + comps (upper bound before filling 2-simplices)
        b0_curve.append(int(comps))
        b1_proxy.append(max(0, edges - n + comps))
    return {
        "thresholds": list(thresholds),
        "betti0": b0_curve,
        "cycle_excess": b1_proxy,
        "persistence_score": float(np.mean(b0_curve) / max(1, n)),
    }
