"""PRINCIPIA-COMPRESSION: Pruning, low-rank factorization, INT8/INT4/INT2/ternary quantization, and KD."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def quantize_rows(w: np.ndarray, bits: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Per-row symmetric quantization to INT8, INT4, INT2, or ternary {-1,0,1} with FP16 scales."""
    w = np.asarray(w, dtype=np.float32)
    if w.ndim == 1:
        w2 = w[None, :]
    else:
        w2 = w
    if bits == 8:
        qmax = 127
    elif bits == 4:
        qmax = 7
    elif bits in (2, 1):
        qmax = 1
    else:
        raise ValueError(f"Unsupported quantization bits={bits}; use 8, 4, 2, or 1 (ternary)")

    scales = np.max(np.abs(w2), axis=1) / qmax
    scales = np.where(scales < 1e-8, 1.0, scales).astype(np.float16)
    q = np.clip(np.round(w2 / scales.astype(np.float32)[:, None]), -qmax, qmax).astype(np.int8)
    return (q[0] if w.ndim == 1 else q), scales


def dequantize_rows(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    qf = q.astype(np.float32)
    sf = scales.astype(np.float32)
    if qf.ndim == 1:
        return qf * sf[0]
    return qf * sf[:, None]


def pack_i4(q: np.ndarray) -> bytes:
    """Pack signed int4 [-7..7] into 4-bit nibbles (low nibble first, two per byte)."""
    flat = (q.ravel().astype(np.int16) & 0x0F).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).tobytes()


def unpack_i4(raw: bytes, count: int) -> np.ndarray:
    buf = np.frombuffer(raw, dtype=np.uint8)
    lo = (buf & 0x0F).astype(np.int8)
    hi = ((buf >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi).astype(np.int8)
    out = np.empty(buf.size * 2, dtype=np.int8)
    out[0::2] = lo
    out[1::2] = hi
    return out[:count]


def fake_quant_ste(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Straight-through estimator fake quantization for QAT."""
    qmax = 127 if bits == 8 else (7 if bits == 4 else 1)
    dim = -1 if w.ndim >= 2 else 0
    s = (w.detach().abs().amax(dim=dim, keepdim=True) / qmax).clamp_min(1e-8)
    s = s.half().float()
    q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (q - w).detach()


def unstructured_magnitude_prune(w: np.ndarray, sparsity: float) -> np.ndarray:
    if sparsity <= 0.0:
        return w.copy()
    flat = np.abs(w.ravel())
    k = int(round(sparsity * flat.size))
    if k <= 0:
        return w.copy()
    thresh = np.partition(flat, min(k, flat.size - 1))[min(k, flat.size - 1)]
    return np.where(np.abs(w) >= thresh, w, 0.0).astype(np.float32)


def structured_neuron_prune(w: np.ndarray, keep_fraction: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Keep top-k output rows by L2 norm, returning (pruned_w, kept_row_indices)."""
    norms = np.linalg.norm(w, axis=1)
    k = max(1, int(round(w.shape[0] * keep_fraction)))
    idx = np.sort(np.argsort(norms)[-k:])
    return w[idx].copy(), idx


def low_rank_factorize(w: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Truncated SVD low-rank factorization W ~ U_r @ V_r."""
    u, s, vt = np.linalg.svd(w.astype(np.float32), full_matrices=False)
    r = max(1, min(rank, len(s)))
    sr = np.sqrt(s[:r])
    return (u[:, :r] * sr[None, :]).astype(np.float32), (sr[:, None] * vt[:r, :]).astype(np.float32)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_hidden: torch.Tensor | None = None,
    teacher_hidden: torch.Tensor | None = None,
    temperature: float = 2.0,
    hidden_weight: float = 0.25,
) -> torch.Tensor:
    """Combined KL output distillation and optional hidden-state representation matching."""
    T = float(temperature)
    p_s = torch.log_softmax(student_logits / T, dim=-1)
    p_t = torch.softmax(teacher_logits.detach() / T, dim=-1)
    kd = torch.nn.functional.kl_div(p_s, p_t, reduction="batchmean") * (T * T)
    if student_hidden is not None and teacher_hidden is not None and student_hidden.shape == teacher_hidden.shape:
        kd = kd + hidden_weight * torch.nn.functional.mse_loss(student_hidden, teacher_hidden.detach())
    return kd
