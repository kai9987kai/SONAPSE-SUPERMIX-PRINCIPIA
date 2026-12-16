"""PRINCIPIA-MULTIMODAL: Modality-specific encoders projecting into a shared latent representation."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
import torch.nn as nn


def encode_text_ngrams(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic character-trigram + word-hash bag projection for lightweight CPU text encoding."""
    vec = np.zeros(dim, dtype=np.float32)
    s = f"^{text.lower().strip()}$"
    for i in range(max(1, len(s) - 2)):
        gram = s[i : i + 3]
        h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec


def encode_audio_spectrum(wave_samples: np.ndarray, n_bins: int = 32) -> np.ndarray:
    """Compute log-magnitude FFT spectral summary binned into `n_bins` features."""
    x = np.asarray(wave_samples, dtype=np.float32).ravel()
    if len(x) == 0:
        return np.zeros(n_bins, dtype=np.float32)
    spec = np.abs(np.fft.rfft(x))
    edges = np.linspace(0, len(spec), n_bins + 1, dtype=np.int64)
    out = np.zeros(n_bins, dtype=np.float32)
    for b in range(n_bins):
        seg = spec[edges[b] : max(edges[b] + 1, edges[b + 1])]
        out[b] = float(np.log1p(np.mean(seg)))
    norm = float(np.linalg.norm(out))
    return (out / norm).astype(np.float32) if norm > 1e-8 else out


class MultimodalEncoderHub(nn.Module):
    """Projects heterogeneous modalities into a unified latent space and supports Procrustes alignment."""

    def __init__(self, latent_dim: int = 64, modality_dims: dict[str, int] | None = None) -> None:
        super().__init__()
        dims = modality_dims or {
            "text": 64,
            "numeric": 16,
            "grid": 55,
            "image": 64,
            "audio": 32,
            "sensor_seq": 24,
            "spatial": 12,
        }
        self.latent_dim = latent_dim
        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(in_d, latent_dim),
                    nn.LayerNorm(latent_dim),
                    nn.Tanh(),
                )
                for name, in_d in dims.items()
            }
        )

    def encode(self, modality: str, x: torch.Tensor) -> torch.Tensor:
        if modality not in self.encoders:
            raise KeyError(f"Unsupported modality {modality!r}; implemented: {sorted(self.encoders)}")
        return self.encoders[modality](x)

    def fuse(self, modal_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean-pool projected embeddings across available modalities."""
        zs = [self.encode(k, v) for k, v in modal_inputs.items()]
        return torch.stack(zs, dim=0).mean(dim=0)


def fit_orthogonal_procrustes(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit orthogonal map R minimizing ||source @ R - target||_F with scale ratio (Plato's Key style)."""
    src_c = source - source.mean(axis=0, keepdims=True)
    tgt_c = target - target.mean(axis=0, keepdims=True)
    src_norm = float(np.linalg.norm(src_c)) + 1e-8
    tgt_norm = float(np.linalg.norm(tgt_c)) + 1e-8
    M = src_c.T @ tgt_c
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = (U @ Vt).astype(np.float32)
    scale = tgt_norm / src_norm
    return R, scale
