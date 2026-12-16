"""PRINCIPIA-CORE: Adaptive spatial connectome with Dale's law, delays, neuromodulators, and reversible structural plasticity."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from principia.core.topologies import build_topology_mask, generate_3d_coordinates


ACTIVATIONS = {
    "tanh": torch.tanh,
    "relu": torch.relu,
    "gelu": torch.nn.functional.gelu,
    "silu": torch.nn.functional.silu,
}


@dataclass
class StructuralMutationRecord:
    """Reversible structural plasticity audit entry."""

    tx_id: int
    op: str
    details: dict[str, Any]
    prev_mask_indices: tuple[np.ndarray, np.ndarray] | None = None
    prev_mask_vals: np.ndarray | None = None
    prev_weights: np.ndarray | None = None


class AdaptiveSpatialConnectome(nn.Module):
    """3D spatial recurrent neural substrate with E/I populations, adaptive thresholds,
    optional conduction delays, neuromodulation, and logged structural plasticity.
    """

    def __init__(
        self,
        input_dim: int,
        n_neurons: int,
        topology_family: str = "small_world",
        density: float = 0.25,
        excitatory_fraction: float = 0.8,
        dt: float = 0.25,
        tau_min: float = 0.8,
        tau_max: float = 2.5,
        max_delay: int = 3,
        use_delays: bool = False,
        activation: str = "tanh",
        seed: int = 42,
        biological_csv: str | None = None,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation {activation!r}")
        self.input_dim = input_dim
        self.n_neurons = n_neurons
        self.topology_family = topology_family
        self.dt = dt
        self.max_delay = max(1, int(max_delay))
        self.use_delays = use_delays
        self.activation_name = activation
        self.act_fn = ACTIVATIONS[activation]

        rng = np.random.default_rng(seed)
        layout = "modular" if topology_family == "modular" else "sphere"
        coords = generate_3d_coordinates(n_neurons, seed=seed, layout=layout)
        mask, topo_meta = build_topology_mask(
            family=topology_family,
            n_neurons=n_neurons,
            density=density,
            coords=coords,
            seed=seed,
            biological_csv=biological_csv,
        )
        self.topology_meta = topo_meta

        # Dale's law signs (+1 excitatory, -1 inhibitory) on presynaptic column j
        n_exc = max(1, min(n_neurons, int(round(n_neurons * excitatory_fraction))))
        signs = np.ones(n_neurons, dtype=np.float32)
        signs[n_exc:] = -1.0
        rng.shuffle(signs)

        # Conduction delays proportional to 3D Euclidean distance
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1).astype(np.float32)
        delays = np.clip(np.round(dist / 2.0 * (self.max_delay - 1)), 0, self.max_delay - 1).astype(np.int64)

        self.register_buffer("coords", torch.from_numpy(coords))
        self.register_buffer("dist_matrix", torch.from_numpy(dist))
        self.register_buffer("adj_mask", torch.from_numpy(mask))
        self.register_buffer("dale_signs", torch.from_numpy(signs))
        self.register_buffer("delay_steps", torch.from_numpy(delays))

        # Trainable synaptic weights (magnitude regularized via softplus or signed raw * mask)
        self.W_in = nn.Linear(input_dim, n_neurons)
        w_init = rng.normal(0.0, 1.0 / np.sqrt(max(1.0, density * n_neurons)), size=(n_neurons, n_neurons)).astype(
            np.float32
        )
        # Keep signs aligned initially while allowing gradient updates
        w_init = np.abs(w_init) * signs[None, :]
        self.W_rec = nn.Parameter(torch.from_numpy(w_init))
        self.bias = nn.Parameter(torch.zeros(n_neurons, dtype=torch.float32))

        # Adaptive thresholds and per-neuron time constants
        self.register_buffer("adaptive_threshold", torch.zeros(n_neurons, dtype=torch.float32))
        tau_init = rng.uniform(tau_min, tau_max, size=(n_neurons,)).astype(np.float32)
        self.log_tau = nn.Parameter(torch.log(torch.from_numpy(tau_init)))

        # Neuromodulators: [dopamine/reward, acetylcholine/gain, norepinephrine/noise]
        self.register_buffer("neuromodulators", torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32))
        self.register_buffer("active_mask", torch.ones(n_neurons, dtype=torch.float32))

        self.mutation_log: list[StructuralMutationRecord] = []
        self._tx_counter = 0

    def effective_weights(self) -> torch.Tensor:
        """Masked recurrent synaptic weight matrix respecting active neurons."""
        node_gate = self.active_mask[:, None] * self.active_mask[None, :]
        return self.W_rec * self.adj_mask * node_gate

    def tau(self) -> torch.Tensor:
        return torch.exp(self.log_tau).clamp(0.2, 10.0)

    def set_neuromodulators(self, reward: float = 0.0, gain: float = 1.0, arousal: float = 0.0) -> None:
        self.neuromodulators.copy_(torch.tensor([reward, gain, arousal], device=self.neuromodulators.device))

    def step(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        field_input: torch.Tensor | None = None,
        phase_gate: torch.Tensor | None = None,
        delay_buffer: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Advance continuous-time neural state by one step dt.

        tau_i * dh_i/dt = -h_i + sigma(W_eff h_delayed + field_input + W_in x + bias - threshold)
        """
        w_eff = self.effective_weights()
        if phase_gate is not None:
            w_eff = w_eff * phase_gate

        if self.use_delays and delay_buffer is not None:
            # delay_buffer shape: (B, max_delay, N)
            B = h.shape[0]
            syn_drive = torch.zeros(B, self.n_neurons, device=h.device, dtype=h.dtype)
            for d in range(self.max_delay):
                d_mask = (self.delay_steps == d).to(h.dtype)
                if d_mask.any():
                    syn_drive = syn_drive + torch.matmul(delay_buffer[:, d, :], (w_eff * d_mask).t())
        else:
            syn_drive = torch.matmul(h, w_eff.t())

        drive = syn_drive + self.W_in(x) + self.bias - self.adaptive_threshold
        if field_input is not None:
            drive = drive + field_input

        gain = self.neuromodulators[1].clamp(0.25, 3.0)
        target = self.act_fn(drive * gain)
        alpha_dt = (self.dt / self.tau()).clamp(0.05, 1.0)
        h_next = (1.0 - alpha_dt) * h + alpha_dt * target
        h_next = h_next * self.active_mask

        next_buf = None
        if self.use_delays and delay_buffer is not None:
            next_buf = torch.cat([h_next.unsqueeze(1), delay_buffer[:, :-1, :]], dim=1)
        return h_next, next_buf

    @torch.no_grad()
    def update_adaptive_thresholds(self, h: torch.Tensor, target_rate: float = 0.25, rate: float = 0.01) -> None:
        mean_act = h.abs().mean(dim=0)
        self.adaptive_threshold.add_(rate * (mean_act - target_rate)).clamp_(-1.5, 1.5)

    @torch.no_grad()
    def prune_weakest(self, fraction: float = 0.05) -> int:
        """Prune weakest active edges reversibly and return transaction id."""
        self._tx_counter += 1
        tx = self._tx_counter
        w_abs = (self.W_rec.abs() * self.adj_mask).cpu().numpy()
        nz = np.argwhere(self.adj_mask.cpu().numpy() > 0)
        if len(nz) == 0:
            self.mutation_log.append(StructuralMutationRecord(tx, "prune_noop", {"reason": "no_edges"}))
            return tx
        k = max(1, int(round(len(nz) * fraction)))
        scores = w_abs[nz[:, 0], nz[:, 1]]
        order = np.argsort(scores)[:k]
        drop_idx = nz[order]
        rows, cols = drop_idx[:, 0], drop_idx[:, 1]
        prev_vals = self.adj_mask[rows, cols].cpu().numpy().copy()
        self.adj_mask[rows, cols] = 0.0
        self.mutation_log.append(
            StructuralMutationRecord(
                tx_id=tx,
                op="prune",
                details={"count": int(k), "fraction": float(fraction)},
                prev_mask_indices=(rows, cols),
                prev_mask_vals=prev_vals,
            )
        )
        return tx

    @torch.no_grad()
    def grow_connections(self, count: int = 8, seed: int = 0) -> int:
        """Form new spatial/activity-guided connections reversibly."""
        self._tx_counter += 1
        tx = self._tx_counter
        rng = np.random.default_rng(seed + tx)
        cur = self.adj_mask.cpu().numpy()
        active = self.active_mask.cpu().numpy() > 0.5
        avail = np.argwhere((cur == 0) & (~np.eye(self.n_neurons, dtype=bool)) & (active[:, None] & active[None, :]))
        if len(avail) == 0:
            self.mutation_log.append(StructuralMutationRecord(tx, "grow_noop", {"reason": "saturated"}))
            return tx
        k = min(count, len(avail))
        # Prefer spatially proximate pairs
        dists = self.dist_matrix.cpu().numpy()[avail[:, 0], avail[:, 1]]
        probs = np.exp(-2.0 * dists)
        probs = probs / probs.sum()
        sel = rng.choice(len(avail), size=k, replace=False, p=probs)
        chosen = avail[sel]
        rows, cols = chosen[:, 0], chosen[:, 1]
        prev_vals = self.adj_mask[rows, cols].cpu().numpy().copy()
        prev_w = self.W_rec[rows, cols].cpu().numpy().copy()
        self.adj_mask[rows, cols] = 1.0
        init_mag = rng.normal(0.05, 0.02, size=k).astype(np.float32)
        new_w = np.abs(init_mag) * self.dale_signs[cols].cpu().numpy()
        self.W_rec.data[rows, cols] = torch.from_numpy(new_w).to(self.W_rec.device)
        self.mutation_log.append(
            StructuralMutationRecord(
                tx_id=tx,
                op="grow",
                details={"count": int(k)},
                prev_mask_indices=(rows, cols),
                prev_mask_vals=prev_vals,
                prev_weights=prev_w,
            )
        )
        return tx

    @torch.no_grad()
    def lesion_neurons(self, neuron_indices: list[int] | np.ndarray) -> int:
        """Deactivate neurons reversibly (for damage/recovery experiments)."""
        self._tx_counter += 1
        tx = self._tx_counter
        idx = np.asarray(neuron_indices, dtype=np.int64)
        prev = self.active_mask[idx].cpu().numpy().copy()
        self.active_mask[idx] = 0.0
        self.mutation_log.append(
            StructuralMutationRecord(
                tx_id=tx,
                op="lesion_neurons",
                details={"indices": idx.tolist()},
                prev_mask_indices=(idx, idx),
                prev_mask_vals=prev,
            )
        )
        return tx

    @torch.no_grad()
    def lesion_edges(self, fraction: float = 0.25, seed: int = 0) -> int:
        """Randomly sever a fraction of active connections reversibly."""
        self._tx_counter += 1
        tx = self._tx_counter
        rng = np.random.default_rng(seed + tx)
        nz = np.argwhere(self.adj_mask.cpu().numpy() > 0)
        if len(nz) == 0:
            self.mutation_log.append(StructuralMutationRecord(tx, "lesion_edges_noop", {}))
            return tx
        k = max(1, int(round(len(nz) * fraction)))
        sel = rng.choice(len(nz), size=k, replace=False)
        chosen = nz[sel]
        rows, cols = chosen[:, 0], chosen[:, 1]
        prev_vals = self.adj_mask[rows, cols].cpu().numpy().copy()
        self.adj_mask[rows, cols] = 0.0
        self.mutation_log.append(
            StructuralMutationRecord(
                tx_id=tx,
                op="lesion_edges",
                details={"count": int(k), "fraction": float(fraction)},
                prev_mask_indices=(rows, cols),
                prev_mask_vals=prev_vals,
            )
        )
        return tx

    @torch.no_grad()
    def rollback_last(self) -> bool:
        """Revert the most recent structural mutation."""
        if not self.mutation_log:
            return False
        rec = self.mutation_log.pop()
        if rec.op in ("prune", "grow", "lesion_edges") and rec.prev_mask_indices is not None and rec.prev_mask_vals is not None:
            rows, cols = rec.prev_mask_indices
            self.adj_mask[rows, cols] = torch.from_numpy(rec.prev_mask_vals).to(self.adj_mask.device)
            if rec.prev_weights is not None:
                self.W_rec.data[rows, cols] = torch.from_numpy(rec.prev_weights).to(self.W_rec.device)
        elif rec.op == "lesion_neurons" and rec.prev_mask_indices is not None and rec.prev_mask_vals is not None:
            idx = rec.prev_mask_indices[0]
            self.active_mask[idx] = torch.from_numpy(rec.prev_mask_vals).to(self.active_mask.device)
        return True

    def edge_density(self) -> float:
        denom = max(1, self.n_neurons * (self.n_neurons - 1))
        return float(self.adj_mask.sum().item() / denom)
