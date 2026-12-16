"""Controlled baseline architectures (MLP, Vanilla RNN, GRU, LSTM, Reservoir, Hopfield, Static Sparse RNN)."""
from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward_sequence(self, xs: torch.Tensor, return_all_steps: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T, D = xs.shape
        h = self.net(xs.reshape(B * T, D))
        logits = self.head(h).reshape(B, T, -1)
        out = logits if return_all_steps else logits[:, -1, :]
        return out, {"homeo_loss": torch.tensor(0.0, device=xs.device), "self_model_loss": torch.tensor(0.0, device=xs.device)}

    def step(self, x: torch.Tensor, state: Any = None) -> tuple[torch.Tensor, Any]:
        return self.head(self.net(x)), state

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RecurrentBaseline(nn.Module):
    """Parameter-configurable RNN / GRU / LSTM baseline with identical sequence interface."""

    def __init__(self, kind: str, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.kind = kind.lower()
        if self.kind == "rnn":
            self.rnn: nn.Module = nn.RNN(input_dim, hidden_dim, batch_first=True)
        elif self.kind == "gru":
            self.rnn = nn.GRU(input_dim, hidden_dim, batch_first=True)
        elif self.kind == "lstm":
            self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        else:
            raise ValueError(f"Unknown recurrent kind {kind!r}")
        self.head = nn.Linear(hidden_dim, output_dim)
        self.conf_head = nn.Linear(hidden_dim, 1)

    def forward_sequence(self, xs: torch.Tensor, return_all_steps: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        out_seq, _ = self.rnn(xs)
        logits = self.head(out_seq)
        confs = torch.sigmoid(self.conf_head(out_seq[:, -1, :])).squeeze(-1)
        out = logits if return_all_steps else logits[:, -1, :]
        return out, {
            "confidence": confs,
            "last_h": out_seq[:, -1, :],
            "homeo_loss": torch.tensor(0.0, device=xs.device),
            "self_model_loss": torch.tensor(0.0, device=xs.device),
        }

    def step(self, x: torch.Tensor, state: Any = None) -> tuple[torch.Tensor, Any]:
        out, nxt = self.rnn(x.unsqueeze(1), state)
        return self.head(out[:, 0, :]), nxt

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ReservoirBaseline(nn.Module):
    """Echo-State Reservoir network with fixed spectral-radius recurrent matrix and trained readout."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, spectral_radius: float = 0.9, seed: int = 42) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        w_in = rng.normal(0.0, 0.5, size=(hidden_dim, input_dim)).astype(np.float32)
        w_res = rng.normal(0.0, 1.0, size=(hidden_dim, hidden_dim)).astype(np.float32)
        mask = (rng.random((hidden_dim, hidden_dim)) < 0.25).astype(np.float32)
        w_res *= mask
        eig = max(1e-6, float(np.max(np.abs(np.linalg.eigvals(w_res)))))
        w_res = w_res * (spectral_radius / eig)
        self.register_buffer("W_in", torch.from_numpy(w_in))
        self.register_buffer("W_res", torch.from_numpy(w_res))
        self.head = nn.Linear(hidden_dim, output_dim)

    def forward_sequence(self, xs: torch.Tensor, return_all_steps: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T, _ = xs.shape
        H = self.W_res.shape[0]
        h = torch.zeros(B, H, device=xs.device)
        outs = []
        for t in range(T):
            h = torch.tanh(torch.matmul(xs[:, t, :], self.W_in.t()) + torch.matmul(h, self.W_res.t()))
            outs.append(self.head(h))
        seq = torch.stack(outs, dim=1)
        return (seq if return_all_steps else seq[:, -1, :]), {"last_h": h}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class HopfieldBaseline(nn.Module):
    """Conventional symmetric Hebbian Hopfield network + linear readout."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, n_steps: int = 4) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, hidden_dim)
        self.W_raw = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.05)
        self.b = nn.Parameter(torch.zeros(hidden_dim))
        self.head = nn.Linear(hidden_dim, output_dim)
        self.n_steps = n_steps

    def symmetric_W(self) -> torch.Tensor:
        w = 0.5 * (self.W_raw + self.W_raw.t())
        return w * (1.0 - torch.eye(w.shape[0], device=w.device))

    def forward_sequence(self, xs: torch.Tensor, return_all_steps: bool = False) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T, _ = xs.shape
        W = self.symmetric_W()
        h = torch.zeros(B, W.shape[0], device=xs.device)
        outs = []
        for t in range(T):
            ext = self.proj_in(xs[:, t, :])
            for _ in range(self.n_steps):
                h = torch.tanh(torch.matmul(h, W) + ext + self.b)
            outs.append(self.head(h))
        seq = torch.stack(outs, dim=1)
        return (seq if return_all_steps else seq[:, -1, :]), {"last_h": h}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_matched_baseline(
    kind: str,
    input_dim: int,
    output_dim: int,
    target_params: int,
    seed: int = 42,
) -> nn.Module:
    """Construct a baseline whose hidden_dim is tuned to closely match `target_params`."""
    kind = kind.lower()
    best_model = None
    best_diff = 10 ** 12
    for h in range(8, 769, 16):
        if kind == "mlp":
            m: nn.Module = MLPBaseline(input_dim, h, output_dim)
        elif kind in ("rnn", "gru", "lstm"):
            m = RecurrentBaseline(kind, input_dim, h, output_dim)
        elif kind == "hopfield":
            m = HopfieldBaseline(input_dim, h, output_dim)
        elif kind == "reservoir":
            m = ReservoirBaseline(input_dim, h, output_dim, seed=seed)
        else:
            raise ValueError(f"Unknown baseline kind {kind!r}")
        p = sum(param.numel() for param in m.parameters())
        diff = abs(p - target_params)
        if diff < best_diff:
            best_diff = diff
            best_model = m
        if p > target_params * 1.25 and best_model is not None:
            break
    assert best_model is not None
    return best_model
