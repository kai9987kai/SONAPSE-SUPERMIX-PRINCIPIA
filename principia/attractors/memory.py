"""PRINCIPIA-ATTRACTOR: Modern continuous associative memory, classical Hopfield energy checks, and attractor discovery."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn


class AssociativeAttractorMemory(nn.Module):
    """Trainable modern continuous Hopfield associative memory with adaptive slots and novelty score.

    Uses softmax attention over learned attractor keys K and values V:
        m = softmax(beta * normalize(h) @ normalize(K)^T) @ V
    plus optional Hebbian slot updates and novelty estimation.
    """

    def __init__(
        self,
        dim: int,
        n_slots: int = 32,
        beta: float = 4.0,
        n_steps: int = 2,
        blend: float = 0.25,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.n_slots = max(1, int(n_slots))
        self.n_steps = max(1, int(n_steps))
        self.blend = float(blend)

        self.log_beta = nn.Parameter(torch.tensor(float(np.log(max(0.1, beta))), dtype=torch.float32))
        self.keys = nn.Parameter(torch.randn(self.n_slots, dim) * (1.0 / np.sqrt(dim)))
        self.values = nn.Parameter(torch.randn(self.n_slots, dim) * (1.0 / np.sqrt(dim)))
        self.proj = nn.Linear(dim, dim)
        self.register_buffer("slot_usage", torch.zeros(self.n_slots, dtype=torch.float32))

    def beta(self) -> torch.Tensor:
        return torch.exp(self.log_beta).clamp(0.25, 25.0)

    def retrieve(self, h: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Iteratively refine query state h toward stored associative attractors."""
        q = h
        k_norm = torch.nn.functional.normalize(self.keys, dim=-1)
        b = self.beta()
        last_weights = None
        last_sim = None
        for _ in range(self.n_steps):
            q_norm = torch.nn.functional.normalize(q, dim=-1)
            sim = torch.matmul(q_norm, k_norm.t())  # (B, S)
            weights = torch.softmax(b * sim, dim=-1)
            recalled = torch.matmul(weights, self.values)
            q = (1.0 - self.blend) * q + self.blend * torch.tanh(self.proj(recalled))
            last_weights = weights
            last_sim = sim

        max_sim = last_sim.max(dim=-1).values
        novelty = (1.0 - max_sim).clamp(0.0, 2.0) / 2.0
        entropy = -(last_weights * torch.log(last_weights.clamp_min(1e-8))).sum(dim=-1)
        if self.training:
            with torch.no_grad():
                self.slot_usage.mul_(0.98).add_(0.02 * last_weights.mean(dim=0))
        return q, {"weights": last_weights, "novelty": novelty, "entropy": entropy}

    @torch.no_grad()
    def consolidate_pattern(self, pattern: torch.Tensor, strength: float = 0.25) -> int:
        """Write or strengthen a prototype pattern into the least-used attractor slot."""
        p = pattern.detach().mean(dim=0) if pattern.ndim == 2 else pattern.detach()
        slot_idx = int(torch.argmin(self.slot_usage).item())
        self.keys.data[slot_idx].mul_(1.0 - strength).add_(strength * p)
        self.values.data[slot_idx].mul_(1.0 - strength).add_(strength * p)
        self.slot_usage[slot_idx] = float(self.slot_usage.max().item() + 0.1)
        return slot_idx

    @torch.no_grad()
    def weaken_slot(self, slot_idx: int, factor: float = 0.5) -> None:
        self.keys.data[slot_idx].mul_(factor)
        self.values.data[slot_idx].mul_(factor)
        self.slot_usage[slot_idx].mul_(factor)


def symmetric_hopfield_energy(h: np.ndarray, W: np.ndarray, b: np.ndarray | None = None) -> tuple[float, bool]:
    """Compute classical Hopfield energy E(h) = -0.5 h^T W h - b^T h with symmetry guard.

    Returns (energy, is_symmetric_valid). Explicitly flags False if W is asymmetric,
    since no global Lyapunov energy function is guaranteed for asymmetric/plastic networks.
    """
    asym = float(np.max(np.abs(W - W.T))) if W.size else 0.0
    is_sym = asym < 1e-4
    e = -0.5 * float(h @ W @ h)
    if b is not None:
        e -= float(b @ h)
    return e, is_sym


@dataclass
class AttractorReport:
    fixed_points: np.ndarray
    cluster_counts: list[int]
    mean_convergence_step: float
    perturbation_recovery_rate: float
    limit_cycle_fraction: float
    repetition_pathology_score: float
    attractor_diversity: float
    transition_matrix: np.ndarray


class AttractorDiscoveryEngine:
    """Empirical dynamical systems analyzer for nonconservative & conservative recurrent networks."""

    def __init__(self, fixed_tol: float = 1e-2, cluster_cos_tol: float = 0.92) -> None:
        self.fixed_tol = fixed_tol
        self.cluster_cos_tol = cluster_cos_tol

    def analyze_trajectories(
        self,
        step_fn: Callable[[np.ndarray], np.ndarray],
        initial_states: np.ndarray,
        max_steps: int = 40,
        perturb_scale: float = 0.25,
        seed: int = 42,
    ) -> AttractorReport:
        """Roll out autonomous trajectories, cluster terminal states, detect cycles, and test perturbation recovery."""
        rng = np.random.default_rng(seed)
        N_init, D = initial_states.shape
        trajectories = np.zeros((N_init, max_steps + 1, D), dtype=np.float32)
        trajectories[:, 0, :] = initial_states

        conv_steps = []
        limit_cycles = 0
        repeat_scores = []

        for t in range(max_steps):
            trajectories[:, t + 1, :] = step_fn(trajectories[:, t, :])

        for i in range(N_init):
            traj = trajectories[i]
            diffs = np.linalg.norm(traj[1:] - traj[:-1], axis=-1)
            hit = np.where(diffs < self.fixed_tol)[0]
            conv_steps.append(int(hit[0] + 1) if len(hit) > 0 else max_steps)

            # Detect period-p limit cycles (p in 2..8) when not fixed-point converged
            is_cycle = False
            if len(hit) == 0:
                tail = traj[-1]
                for p in range(2, min(9, max_steps)):
                    if np.linalg.norm(tail - traj[-1 - p]) < self.fixed_tol * 2.5:
                        is_cycle = True
                        break
            if is_cycle:
                limit_cycles += 1

            # Repetition pathology score: high cosine similarity over consecutive tail steps with low entropy/variance
            tail_seg = traj[-8:]
            var_norm = float(np.var(tail_seg))
            if len(hit) > 0 or is_cycle:
                # Distinguish collapsed zero/saturated states from distinct structured attractors later
                repeat_scores.append(1.0 / (1.0 + 10.0 * var_norm))
            else:
                repeat_scores.append(0.0)

        # Cluster terminal states using cosine similarity
        finals = trajectories[:, -1, :]
        centers: list[np.ndarray] = []
        labels = np.zeros(N_init, dtype=np.int64)
        counts: list[int] = []

        for i, vec in enumerate(finals):
            v_norm = np.linalg.norm(vec)
            assigned = -1
            if v_norm > 1e-6:
                for cid, c in enumerate(centers):
                    cn = np.linalg.norm(c)
                    if cn > 1e-6 and float(np.dot(vec, c) / (v_norm * cn)) >= self.cluster_cos_tol:
                        assigned = cid
                        break
            else:
                for cid, c in enumerate(centers):
                    if np.linalg.norm(c) <= 1e-6:
                        assigned = cid
                        break
            if assigned == -1:
                assigned = len(centers)
                centers.append(vec.copy())
                counts.append(0)
            labels[i] = assigned
            counts[assigned] += 1

        centers_arr = np.stack(centers, axis=0) if centers else np.zeros((0, D), dtype=np.float32)

        # Perturbation recovery test from discovered attractors
        recovered = 0
        total_pert = 0
        transition_mat = np.zeros((len(centers), len(centers)), dtype=np.float32)
        if len(centers) > 0:
            pert_init = finals + rng.normal(0.0, perturb_scale, size=finals.shape).astype(np.float32)
            cur = pert_init
            for _ in range(max_steps // 2):
                cur = step_fn(cur)
            for i, vec in enumerate(cur):
                orig = labels[i]
                best_c = orig
                best_sim = -2.0
                vn = np.linalg.norm(vec)
                for cid, c in enumerate(centers):
                    cn = np.linalg.norm(c)
                    sim = float(np.dot(vec, c) / (vn * cn)) if (vn > 1e-6 and cn > 1e-6) else (-1.0 if (vn > 1e-6 or cn > 1e-6) else 1.0)
                    if sim > best_sim:
                        best_sim = sim
                        best_c = cid
                if best_c == orig and best_sim >= self.cluster_cos_tol:
                    recovered += 1
                transition_mat[orig, best_c] += 1.0
                total_pert += 1

        row_sums = transition_mat.sum(axis=1, keepdims=True)
        transition_mat = np.divide(transition_mat, np.maximum(1.0, row_sums))

        # Diversity: normalized Shannon entropy over cluster counts
        probs = np.array(counts, dtype=np.float64) / max(1, N_init)
        ent = -float(np.sum(probs * np.log(np.maximum(1e-12, probs))))
        max_ent = float(np.log(max(2, len(counts))))
        diversity = float(ent / max_ent) if len(counts) > 1 else 0.0

        # Repetition pathology: high when all trajectories collapse into 1 trivial basin
        collapse_ratio = float(max(counts) / max(1, N_init)) if counts else 1.0
        pathology = float(0.5 * collapse_ratio + 0.5 * (1.0 - diversity)) if len(counts) <= 1 else float(0.3 * (1.0 - diversity))

        return AttractorReport(
            fixed_points=centers_arr,
            cluster_counts=counts,
            mean_convergence_step=float(np.mean(conv_steps)),
            perturbation_recovery_rate=float(recovered / max(1, total_pert)),
            limit_cycle_fraction=float(limit_cycles / max(1, N_init)),
            repetition_pathology_score=pathology,
            attractor_diversity=diversity,
            transition_matrix=transition_mat,
        )
