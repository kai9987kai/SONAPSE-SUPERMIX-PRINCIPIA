"""PRINCIPIA-RUNTIME: .prnc v1 binary container export, strict validation, and pure-NumPy inference runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from principia.compression.quant import dequantize_rows, pack_i4, quantize_rows, unpack_i4
from principia.config import PrincipiaConfig

PRNC_MAGIC = b"PRNC"
PRNC_VERSION = 1
MAX_HEADER_BYTES = 131072
MAX_DIM = 65536


class PrncFormatError(ValueError):
    """Raised when a .prnc model container fails validation or checksum verification."""


def extract_numpy_weights(agent: Any) -> dict[str, np.ndarray]:
    """Extract deterministic runtime tensors from a PrincipiaAgent."""
    c = agent.connectome
    tensors: dict[str, np.ndarray] = {
        "W_in_w": c.W_in.weight.detach().cpu().numpy().astype(np.float32),
        "W_in_b": c.W_in.bias.detach().cpu().numpy().astype(np.float32),
        "W_rec": c.effective_weights().detach().cpu().numpy().astype(np.float32),
        "rec_bias": (c.bias - c.adaptive_threshold).detach().cpu().numpy().astype(np.float32),
        "alpha_dt": (c.dt / c.tau()).clamp(0.05, 1.0).detach().cpu().numpy().astype(np.float32),
        "coords": c.coords.detach().cpu().numpy().astype(np.float32),
        "adj_mask": c.adj_mask.detach().cpu().numpy().astype(np.float32),
        "policy_w": agent.policy_head.weight.detach().cpu().numpy().astype(np.float32),
        "policy_b": agent.policy_head.bias.detach().cpu().numpy().astype(np.float32),
    }
    if agent.resonance is not None:
        tensors["field_alpha"] = np.array([float(agent.resonance.alpha.detach().cpu().item())], dtype=np.float32)
    if agent.oscillator is not None:
        tensors["osc_omega"] = agent.oscillator.omega.detach().cpu().numpy().astype(np.float32)
        tensors["osc_coupling"] = np.array([float(agent.oscillator.coupling.detach().cpu().item())], dtype=np.float32)
    if agent.attractor is not None:
        tensors["att_keys"] = agent.attractor.keys.detach().cpu().numpy().astype(np.float32)
        tensors["att_vals"] = agent.attractor.values.detach().cpu().numpy().astype(np.float32)
        tensors["att_proj_w"] = agent.attractor.proj.weight.detach().cpu().numpy().astype(np.float32)
        tensors["att_proj_b"] = agent.attractor.proj.bias.detach().cpu().numpy().astype(np.float32)
        tensors["att_beta"] = np.array([float(agent.attractor.beta().detach().cpu().item())], dtype=np.float32)
    return tensors


def export_prnc(
    agent: Any,
    path: str | Path,
    bits: int = 8,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a PrincipiaAgent into a validated, SHA-256 checksummed .prnc v1 file."""
    tensors = extract_numpy_weights(agent)
    payload = bytearray()
    entries = []

    def append_aligned(b: bytes) -> int:
        off = len(payload)
        payload.extend(b)
        while len(payload) % 4:
            payload.append(0)
        return off

    # Keep small vectors/coords in f32 for precision; quantize 2D matrices when bits in (4, 8)
    quantizable = {"W_in_w", "W_rec", "policy_w", "att_keys", "att_vals", "att_proj_w"}
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise PrncFormatError(f"Non-finite values in tensor {name}")
        if name in quantizable and arr.ndim == 2 and bits in (4, 8):
            q, scales = quantize_rows(arr, bits=bits)
            if bits == 8:
                dtype = "i8"
                raw_q = q.astype(np.int8).tobytes()
            else:
                dtype = "i4"
                raw_q = pack_i4(q)
            raw_s = scales.astype("<f2").tobytes()
            q_off = append_aligned(raw_q)
            s_off = append_aligned(raw_s)
            entries.append(
                {
                    "name": name,
                    "dtype": dtype,
                    "shape": list(arr.shape),
                    "offset": q_off,
                    "nbytes": len(raw_q),
                    "scale_offset": s_off,
                    "scale_nbytes": len(raw_s),
                }
            )
        else:
            raw = arr.astype("<f4").tobytes()
            off = append_aligned(raw)
            entries.append(
                {
                    "name": name,
                    "dtype": "f32",
                    "shape": list(arr.shape),
                    "offset": off,
                    "nbytes": len(raw),
                }
            )

    cfg: PrincipiaConfig = agent.cfg
    header_obj = {
        "format": "prnc-v1",
        "config": cfg.to_dict(),
        "bits": int(bits),
        "payload_bytes": len(payload),
        "tensors": entries,
        "meta": extra_meta or {},
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad_len = (4 - (len(header_bytes) % 4)) % 4
    prefix = (
        PRNC_MAGIC
        + struct.pack("<II", PRNC_VERSION, len(header_bytes))
        + header_bytes
        + (b"\x00" * pad_len)
        + bytes(payload)
    )
    digest = hashlib.sha256(prefix).digest()
    full_blob = prefix + digest

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(full_blob)
    return {
        "path": str(out_path),
        "total_bytes": len(full_blob),
        "header_bytes": len(header_bytes),
        "payload_bytes": len(payload),
        "sha256": hashlib.sha256(full_blob).hexdigest(),
        "body_sha256": digest.hex(),
    }


def load_prnc(path: str | Path) -> tuple[PrincipiaConfig, dict[str, np.ndarray], dict[str, Any]]:
    """Load and strictly validate a .prnc v1 container (bounds, shapes, SHA-256 checksum)."""
    data = Path(path).read_bytes()
    if len(data) < 12 + 32:
        raise PrncFormatError("File too small to be a valid .prnc v1 container")
    if data[:4] != PRNC_MAGIC:
        raise PrncFormatError(f"Invalid magic {data[:4]!r}; expected {PRNC_MAGIC!r}")
    version, hlen = struct.unpack("<II", data[4:12])
    if version != PRNC_VERSION:
        raise PrncFormatError(f"Unsupported .prnc version {version}")
    if hlen == 0 or hlen > MAX_HEADER_BYTES:
        raise PrncFormatError(f"Invalid header length {hlen}")

    pad_len = (4 - (hlen % 4)) % 4
    payload_start = 12 + hlen + pad_len
    if payload_start + 32 > len(data):
        raise PrncFormatError("Truncated .prnc header or missing checksum")

    # Verify trailing SHA-256
    expected_digest = data[-32:]
    actual_digest = hashlib.sha256(data[:-32]).digest()
    if actual_digest != expected_digest:
        raise PrncFormatError("SHA-256 integrity checksum mismatch")

    try:
        header = json.loads(data[12 : 12 + hlen].decode("utf-8"))
    except Exception as exc:
        raise PrncFormatError(f"Corrupt JSON header: {exc}") from exc

    payload_end = len(data) - 32
    payload = memoryview(data)[payload_start:payload_end]
    declared_pb = int(header.get("payload_bytes", -1))
    if declared_pb != len(payload):
        raise PrncFormatError(f"Payload byte mismatch: declared {declared_pb}, actual {len(payload)}")

    cfg = PrincipiaConfig.from_dict(header.get("config", {}))
    tensors: dict[str, np.ndarray] = {}
    for entry in header.get("tensors", []):
        name = entry["name"]
        dtype = entry["dtype"]
        shape = [int(x) for x in entry["shape"]]
        if any(d <= 0 or d > MAX_DIM for d in shape):
            raise PrncFormatError(f"Invalid tensor shape {shape} for {name}")
        count = 1
        for d in shape:
            count *= d
        off = int(entry["offset"])
        nb = int(entry["nbytes"])
        if off < 0 or nb < 0 or off + nb > len(payload):
            raise PrncFormatError(f"Out-of-bounds offset for tensor {name}")
        raw = bytes(payload[off : off + nb])
        if dtype == "f32":
            if nb != count * 4:
                raise PrncFormatError(f"Byte count mismatch for f32 tensor {name}")
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32)
        elif dtype in ("i8", "i4"):
            s_off = int(entry["scale_offset"])
            s_nb = int(entry["scale_nbytes"])
            if s_off < 0 or s_nb < 0 or s_off + s_nb > len(payload):
                raise PrncFormatError(f"Out-of-bounds scale offset for {name}")
            rows = shape[0]
            if s_nb != rows * 2:
                raise PrncFormatError(f"Scale byte count mismatch for {name}")
            scales = np.frombuffer(bytes(payload[s_off : s_off + s_nb]), dtype="<f2")
            if dtype == "i8":
                if nb != count:
                    raise PrncFormatError(f"Byte count mismatch for i8 tensor {name}")
                q = np.frombuffer(raw, dtype=np.int8).reshape(shape)
            else:
                expected_nb = (count + 1) // 2
                if nb != expected_nb:
                    raise PrncFormatError(f"Byte count mismatch for i4 tensor {name}")
                q = unpack_i4(raw, count).reshape(shape)
            arr = dequantize_rows(q, scales)
        else:
            raise PrncFormatError(f"Unsupported dtype {dtype!r} for {name}")
        if not np.isfinite(arr).all():
            raise PrncFormatError(f"Non-finite values decoded in {name}")
        tensors[name] = arr.copy()

    return cfg, tensors, header


class NumpyPrincipiaRuntime:
    """Deterministic pure-NumPy inference runtime matching C99 kernel semantics."""

    def __init__(self, cfg: PrincipiaConfig, tensors: dict[str, np.ndarray]) -> None:
        self.cfg = cfg
        self.t = tensors
        self.N = int(tensors["W_rec"].shape[0])
        # Precompute spatial Gaussian kernel if resonance enabled in exported core
        coords = tensors["coords"]
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        r = max(1e-3, float(cfg.field_range))
        K = np.exp(-(dist * dist) / (2.0 * r * r)).astype(np.float32)
        np.fill_diagonal(K, 0.0)
        self.K = K
        self.K_den = (1e-4 + np.sum(np.abs(K), axis=-1)).astype(np.float32)

    @classmethod
    def from_file(cls, path: str | Path) -> "NumpyPrincipiaRuntime":
        cfg, tensors, _ = load_prnc(path)
        return cls(cfg, tensors)

    def init_state(self) -> tuple[np.ndarray, np.ndarray | None]:
        h = np.zeros(self.N, dtype=np.float32)
        theta = np.zeros(self.N, dtype=np.float32) if "osc_omega" in self.t else None
        return h, theta

    def step(self, x: np.ndarray, h: np.ndarray, theta: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        x = np.asarray(x, dtype=np.float32).ravel()
        # Core field + synaptic integration (matches C99 core runtime path)
        field = np.zeros(self.N, dtype=np.float32)
        if "field_alpha" in self.t:
            fa = float(self.t["field_alpha"][0])
            num = self.K @ h
            field = fa * (num / self.K_den)

        drive = (self.t["W_rec"] @ h) + (self.t["W_in_w"] @ x) + self.t["W_in_b"] + self.t["rec_bias"] + field
        target = np.tanh(drive).astype(np.float32)
        a_dt = self.t["alpha_dt"]
        h_next = ((1.0 - a_dt) * h + a_dt * target).astype(np.float32)

        # Optional associative attractor step
        if "att_keys" in self.t:
            keys = self.t["att_keys"]
            vals = self.t["att_vals"]
            beta = float(self.t["att_beta"][0])
            kn = keys / (np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-8)
            q = h_next
            for _ in range(self.cfg.attractor_steps):
                qn = q / (np.linalg.norm(q) + 1e-8)
                sim = kn @ qn
                ex = np.exp(beta * (sim - np.max(sim)))
                w = ex / np.sum(ex)
                recalled = w @ vals
                proj = np.tanh(self.t["att_proj_w"] @ recalled + self.t["att_proj_b"])
                q = ((1.0 - self.cfg.attractor_blend) * q + self.cfg.attractor_blend * proj).astype(np.float32)
            h_next = q

        logits = (self.t["policy_w"] @ h_next + self.t["policy_b"]).astype(np.float32)
        return logits, h_next, theta
