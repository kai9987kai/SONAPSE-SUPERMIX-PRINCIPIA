"""PRINCIPIA-MEMORY: Hierarchical memory subsystems with transparent byte-level resource accounting."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class EpisodicEntry:
    key: np.ndarray
    value: np.ndarray
    priority: float
    reward: float
    step: int


class HierarchicalMemorySystem:
    """Multi-tier memory with sensory buffer, working slots, prioritized episodic replay,
    compressed semantic prototypes, and exact storage accounting.
    """

    def __init__(
        self,
        latent_dim: int,
        sensory_len: int = 8,
        working_slots: int = 16,
        episodic_capacity: int = 512,
        semantic_capacity: int = 64,
        seed: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.sensory_len = sensory_len
        self.working_slots = working_slots
        self.episodic_capacity = episodic_capacity
        self.semantic_capacity = semantic_capacity
        self.rng = np.random.default_rng(seed)

        self.sensory_buffer: deque[np.ndarray] = deque(maxlen=sensory_len)
        self.working_memory = np.zeros((working_slots, latent_dim), dtype=np.float32)
        self.working_ptr = 0
        self.episodic: list[EpisodicEntry] = []
        self.semantic_keys = np.zeros((0, latent_dim), dtype=np.float32)
        self.semantic_counts = np.zeros((0,), dtype=np.int32)
        self.procedural_cache: dict[str, np.ndarray] = {}
        self.step_counter = 0

    def push_sensory(self, obs: np.ndarray) -> None:
        self.sensory_buffer.append(np.asarray(obs, dtype=np.float32).copy())

    def write_working(self, z: np.ndarray) -> None:
        self.working_memory[self.working_ptr % self.working_slots] = np.asarray(z, dtype=np.float32).ravel()[: self.latent_dim]
        self.working_ptr += 1

    def write_episodic(self, key: np.ndarray, value: np.ndarray, priority: float = 1.0, reward: float = 0.0) -> None:
        self.step_counter += 1
        entry = EpisodicEntry(
            key=np.asarray(key, dtype=np.float32).copy(),
            value=np.asarray(value, dtype=np.float32).copy(),
            priority=max(1e-4, float(priority)),
            reward=float(reward),
            step=self.step_counter,
        )
        if len(self.episodic) < self.episodic_capacity:
            self.episodic.append(entry)
        else:
            # Selective forgetting: evict lowest-priority entry
            worst_idx = int(np.argmin([e.priority for e in self.episodic]))
            self.episodic[worst_idx] = entry

    def sample_prioritized_replay(self, batch_size: int = 16) -> list[EpisodicEntry]:
        if not self.episodic:
            return []
        prios = np.array([e.priority for e in self.episodic], dtype=np.float64)
        probs = prios / prios.sum()
        k = min(batch_size, len(self.episodic))
        idx = self.rng.choice(len(self.episodic), size=k, replace=False, p=probs)
        return [self.episodic[int(i)] for i in idx]

    def retrieve_episodic(self, query: np.ndarray, top_k: int = 3) -> tuple[np.ndarray, float, float]:
        """Context-sensitive cosine retrieval returning (blended_value, confidence, interference)."""
        if not self.episodic:
            return np.zeros(self.latent_dim, dtype=np.float32), 0.0, 0.0
        q = np.asarray(query, dtype=np.float32).ravel()
        qn = float(np.linalg.norm(q)) + 1e-8
        keys = np.stack([e.key for e in self.episodic], axis=0)
        kn = np.linalg.norm(keys, axis=1) + 1e-8
        sims = (keys @ q) / (kn * qn)
        k = min(top_k, len(sims))
        top_idx = np.argsort(sims)[-k:][::-1]
        top_sims = sims[top_idx]
        weights = np.exp(4.0 * (top_sims - top_sims.max()))
        weights /= weights.sum()
        vals = np.stack([self.episodic[int(i)].value for i in top_idx], axis=0)
        recalled = (weights[:, None] * vals).sum(axis=0).astype(np.float32)
        confidence = float(np.clip((top_sims[0] + 1.0) / 2.0, 0.0, 1.0))
        # Interference: high similarity to multiple distinct memories
        interference = float(np.mean(np.maximum(0.0, top_sims[1:]))) if len(top_sims) > 1 else 0.0
        return recalled, confidence, interference

    def consolidate_semantic(self, merge_cos_tol: float = 0.90) -> int:
        """Compress episodic traces into semantic prototypes."""
        for e in self.episodic:
            v = e.key
            vn = float(np.linalg.norm(v)) + 1e-8
            if len(self.semantic_keys) == 0:
                self.semantic_keys = v[None, :].copy()
                self.semantic_counts = np.array([1], dtype=np.int32)
                continue
            sn = np.linalg.norm(self.semantic_keys, axis=1) + 1e-8
            sims = (self.semantic_keys @ v) / (sn * vn)
            best = int(np.argmax(sims))
            if sims[best] >= merge_cos_tol:
                c = self.semantic_counts[best]
                self.semantic_keys[best] = (self.semantic_keys[best] * c + v) / (c + 1)
                self.semantic_counts[best] = c + 1
            elif len(self.semantic_keys) < self.semantic_capacity:
                self.semantic_keys = np.vstack([self.semantic_keys, v[None, :]])
                self.semantic_counts = np.append(self.semantic_counts, 1)
        return len(self.semantic_keys)

    def memory_footprint_bytes(self) -> dict[str, int]:
        """Transparent accounting of every byte across all memory stores."""
        sensory_b = sum(arr.nbytes for arr in self.sensory_buffer)
        working_b = int(self.working_memory.nbytes)
        episodic_b = sum(e.key.nbytes + e.value.nbytes + 24 for e in self.episodic)
        semantic_b = int(self.semantic_keys.nbytes + self.semantic_counts.nbytes)
        procedural_b = sum(v.nbytes + len(k) for k, v in self.procedural_cache.items())
        return {
            "sensory_bytes": sensory_b,
            "working_bytes": working_b,
            "episodic_bytes": episodic_b,
            "semantic_bytes": semantic_b,
            "procedural_bytes": procedural_b,
            "total_external_memory_bytes": sensory_b + working_b + episodic_b + semantic_b + procedural_b,
        }
